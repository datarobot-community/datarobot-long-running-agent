"""credential_required end to end through ``AgentRunner.run`` (fake Gateway + Memory Service):
pause, resume acquired / declined / cancelled, 401 retry, the one-prompt bound across replay,
parallel calls, HITL approval, subagents, and no secret anywhere it could leak."""

from __future__ import annotations

import base64
import binascii
import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from datarobot.auth.oauth import OAuthToken
from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphInterrupt
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Interrupt, interrupt

import backend.graph
from backend.extensions import hookimpl
from backend.loader import Profile
from backend.platform.credentials import (
    Credential,
    CredentialMiddleware,
    CredentialNeeded,
    CredentialRejected,
    CredentialSpec,
    PlatformOAuth,
    requires_credential,
)
from backend.platform.credentials.platform_oauth import NAMESPACE as OAUTH_NAMESPACE
from backend.platform.doc_store import MemoryDocStore
from backend.platform.threads import thread_key
from backend.server.context import RunContext
from tests.fakes.gateway import FakeGateway, ok, tool_call, tool_calls
from tests.fakes.runner_rig import CALLER, Rig, install, run

SPEC = CredentialSpec("token", "probe")
OTHER = CredentialSpec("token", "other")


def identity(provider: str) -> dict[str, Any]:
    return {"kind": "token", "provider": provider, "target": None, "scopes": [], "fields": []}


CONTRACT_KEYS = {
    "reason",
    "credential",
    "source",
    "provider",
    "acquire",
    "tool",
    "tool_call",
    "tool_call_id",
    "message",
    "response_schema",
}
SECRETS = ("s3cret-A", "s3cret-B", "s3cret-C", "stale-s3cret")


class ProbeResolver:
    """Hands out the head of ``queue``; asks the user (method "test") when it is empty."""

    name = "probe"

    def __init__(self) -> None:
        self.queue: list[str] = []
        self.other: list[str] = []  # the "other" provider's tokens (a second credential)
        self.invalidated = 0
        self.fail: Exception | None = None  # raise this from resolve (a service blip)
        self.fail_invalidate = False

    async def resolve(self, spec, ctx):
        if spec.provider == "other":
            if not self.other:
                raise CredentialNeeded(spec, acquire={"method": "test", "provider": "other"})
            return Credential({"access_token": self.other[0]}, source=self.name)
        if spec.provider != "probe":
            return None
        if self.fail is not None:
            raise self.fail
        if not self.queue:
            raise CredentialNeeded(spec, acquire={"method": "test", "provider": "probe"})
        return Credential({"access_token": self.queue[0]}, source=self.name)

    async def invalidate(self, spec, ctx, credential=None, *, repeated=False):
        self.invalidated += 1
        if self.fail_invalidate:
            raise RuntimeError("store down")
        if self.queue:
            self.queue.pop(0)


def make_tools(ran: list[str]):
    @requires_credential(SPEC)
    @tool
    async def probe_fetch(item: str, runtime: ToolRuntime[RunContext]) -> str:
        """Fetch an item from the probe service."""
        ran.append(item)
        credential = await runtime.context.credential(SPEC)
        if credential.token.startswith("stale"):
            raise CredentialRejected(SPEC)
        return f"fetched {item} ok"

    @tool
    async def probe_lazy(item: str, runtime: ToolRuntime[RunContext]) -> str:
        """Fetch without declaring the credential (resolved inside the tool)."""
        ran.append(f"lazy:{item}")
        await runtime.context.token("probe")
        return f"lazy {item} ok"

    @requires_credential(CredentialSpec("token", "nowhere"))
    @tool
    async def probe_nowhere(item: str) -> str:
        """Needs a credential nothing can provide."""
        ran.append(f"nowhere:{item}")
        return "unreachable"

    @requires_credential(SPEC)
    @tool
    async def probe_pair(item: str, runtime: ToolRuntime[RunContext]) -> str:
        """Copy an item from probe to other (declares probe, resolves other in its body)."""
        await runtime.context.credential(SPEC)
        ran.append(f"pair:{item}")
        await runtime.context.credential(OTHER)
        return f"copied {item} ok"

    @requires_credential(SPEC)
    @tool
    async def probe_confirm(item: str, runtime: ToolRuntime[RunContext]) -> str:
        """Delete an item after the user confirms (its own interrupt, after the credential)."""
        await runtime.context.credential(SPEC)
        answer = interrupt({"reason": "confirm", "tool_call_id": runtime.tool_call_id, "message": f"Delete {item}?"})
        ran.append(f"confirm:{item}:{answer}")
        return f"deleted {item}" if answer == {"yes": True} else f"kept {item}"

    return [probe_fetch, probe_lazy, probe_nowhere, probe_pair, probe_confirm]


class ProbePlugin:
    name = "credential-probe"

    def __init__(self) -> None:
        self.resolver = ProbeResolver()
        self.ran: list[str] = []
        self.tools = make_tools(self.ran)

    @hookimpl
    def agent_tools(self):
        return self.tools

    @hookimpl
    def app_credential_resolvers(self):
        return {"probe": self.resolver}


@pytest.fixture
async def rig(fake, monkeypatch, spans):
    monkeypatch.delenv("PROBE_ACCESS_TOKEN", raising=False)
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    # interrupt_on is a profile setting: a profile that gates the plugin's tool behind approval.
    monkeypatch.setitem(
        backend.graph.PROFILES, "cred-approval", lambda: Profile("You fetch things.", [], {"probe_fetch": True})
    )
    rig = Rig(gateway, fake, {"agent_profile": "bare"})
    rig.plugin = ProbePlugin()
    rig.payloads = []  # every interrupt payload and resume body the test sends or gets
    yield rig
    await rig.aclose()


def services(rig, **overrides):
    return rig.services((rig.plugin,), **overrides)


def echoed(answers: dict[str, Any], interrupt) -> dict[str, Any]:
    """The answer as the frontend sends it: a credential_required answer echoes the identity of
    the credential its interrupt asked for."""
    if interrupt.reason != "credential_required" or "credential" in answers:
        return answers
    return {**answers, "credential": raw(interrupt)["credential"]}


async def go(rig, services_, thread, text=None, *, answers=None, interrupts=(), status="resolved"):
    resume = None
    if answers is not None:
        resume = [
            {"interruptId": i.id, "status": status, **({"payload": echoed(answers, i)} if status == "resolved" else {})}
            for i in interrupts
        ]
        rig.payloads.append(resume)
    result = await run(services_, thread, text, resume=resume)
    assert result.finished, (result.types(), result.error)
    rig.payloads += [i.model_dump(mode="json", by_alias=True) for i in result.interrupts()]
    return result


def raw(interrupt) -> dict[str, Any]:
    return interrupt.metadata["langgraph"]["raw"]


def tool_results(result) -> list[str]:
    return [e.content for e in result.events if e.type.value == "TOOL_CALL_RESULT"]


async def tool_messages(services_, thread) -> list[ToolMessage]:
    graph = services_.runner.adapter.graph
    state = await graph.aget_state({"configurable": {"thread_id": thread_key(CALLER.scope, thread)}})
    return [m for m in state.values["messages"] if isinstance(m, ToolMessage)]


async def test_pause_payload_matches_the_contract(rig):
    rig.gateway.script(tool_call("probe_fetch", {"item": "a"}, "call_p1"))
    first = await go(rig, services(rig), "t1", "fetch a")
    (interrupt,) = first.interrupts()
    assert interrupt.reason == "credential_required"
    assert interrupt.tool_call_id == "call_p1"
    payload = raw(interrupt)
    assert set(payload) == CONTRACT_KEYS
    assert payload["acquire"] == {"method": "test", "provider": "probe"}
    assert (payload["tool"], payload["tool_call"], payload["source"], payload["provider"]) == (
        "probe_fetch",
        "call_p1",
        "probe",
        "probe",
    )
    assert payload["credential"] == identity("probe")
    assert payload["response_schema"]["required"] == ["acquired", "credential"]
    assert interrupt.message == payload["message"] == "Connect your probe account to continue."
    assert rig.plugin.ran == []  # paused before the tool body ran


async def test_resume_acquired_reruns_and_completes(rig):
    rig.gateway.script(tool_call("probe_fetch", {"item": "a"}, "call_p1"))
    first = await go(rig, services(rig), "t1", "fetch a")
    rig.plugin.resolver.queue.append("s3cret-A")
    rig.gateway.script(ok("Fetched."))
    # A cold replica resumes it.
    second = await go(rig, services(rig), "t1", answers={"acquired": True}, interrupts=first.interrupts())
    assert second.interrupts() == []
    assert tool_results(second) == ["fetched a ok"]
    assert rig.plugin.ran == ["a"]
    assert second.text() == "Fetched."


@pytest.mark.parametrize("status", ["resolved", "cancelled"])
async def test_declined_or_cancelled_is_an_error_without_reprompt(rig, status):
    rig.gateway.script(tool_call("probe_fetch", {"item": "a"}, "call_p1"))
    s = services(rig)
    first = await go(rig, s, "t1", "fetch a")
    rig.gateway.script(ok("Okay, I won't."))
    second = await go(rig, s, "t1", answers={"acquired": False}, interrupts=first.interrupts(), status=status)
    assert second.interrupts() == []
    (message,) = await tool_messages(s, "t1")
    assert message.status == "error" and "Don't retry" in message.content
    assert rig.plugin.ran == []
    assert second.text() == "Okay, I won't."


async def test_rejected_credential_is_invalidated_and_retried_once(rig):
    rig.plugin.resolver.queue[:] = ["stale-s3cret", "s3cret-B"]
    rig.gateway.script(tool_call("probe_fetch", {"item": "a"}, "call_p1"), ok("Fetched."))
    result = await go(rig, services(rig), "t1", "fetch a")
    assert result.interrupts() == []
    assert tool_results(result) == ["fetched a ok"]
    assert rig.plugin.ran == ["a", "a"] and rig.plugin.resolver.invalidated == 1


async def test_rejected_twice_is_an_error(rig):
    rig.plugin.resolver.queue[:] = ["stale-1", "stale-2", "s3cret-C"]
    rig.gateway.script(tool_call("probe_fetch", {"item": "a"}, "call_p1"), ok("Sorry."))
    s = services(rig)
    result = await go(rig, s, "t1", "fetch a")
    assert result.interrupts() == []
    (message,) = await tool_messages(s, "t1")
    assert message.status == "error" and "rejected" in message.content
    # The second rejection is reported too, but the probe keeps no grant to drop: no prompt.
    assert rig.plugin.ran == ["a", "a"] and rig.plugin.resolver.invalidated == 2


class SequenceOAuth:
    """The providers service: each refresh of an authorization hands out its next token."""

    def __init__(self, tokens: dict[str, list[str]]) -> None:
        self.tokens = tokens

    async def refresh_access_token(self, provider_id=None, identity_id=None, **_):
        queue = self.tokens[identity_id]
        token = queue.pop(0) if len(queue) > 1 else queue[0]
        return OAuthToken(access_token=token, expires_at=datetime.now(UTC) + timedelta(hours=1))


class OAuthProbePlugin(ProbePlugin):
    def __init__(self, store: MemoryDocStore, component: SequenceOAuth) -> None:
        super().__init__()
        self.resolver: Any = PlatformOAuth(cast(Any, component), {"probe": "prov-probe"}, store)
        # Only tools PlatformOAuth can serve, or the startup check (IDN-17) refuses the app.
        self.tools = [t for t in self.tools if t.name == "probe_fetch"]

    @hookimpl
    def app_credential_resolvers(self):
        return {"platform_oauth": self.resolver}


async def test_rejected_refresh_drops_the_authorization_and_asks_in_the_same_call(rig, memory):
    """PlatformOAuth end to end: 401 -> refresh -> 401 again -> the authorization is dropped and
    the same tool call pauses with credential_required (acquire oauth); after consent the run
    completes. A later 401 for the new token is a fresh first rejection (refresh only)."""
    store = MemoryDocStore(memory)
    component = SequenceOAuth({"auth-1": ["stale-1", "stale-2"]})
    await store.put(OAUTH_NAMESPACE, CALLER.scope, "probe", {"authorization_id": "auth-1"})
    rig.plugin = OAuthProbePlugin(store, component)
    rig.gateway.script(tool_call("probe_fetch", {"item": "a"}, "call_p1"))
    s = services(rig)
    first = await go(rig, s, "t1", "fetch a")
    (pause,) = first.interrupts()
    assert raw(pause)["reason"] == "credential_required"
    assert raw(pause)["acquire"] == {"method": "oauth", "provider": "probe"}
    assert await store.get(OAUTH_NAMESPACE, CALLER.scope, "probe") is None
    assert rig.plugin.ran == ["a", "a"]
    # The OAuth plugin's callback (2.2) records the new authorization.
    component.tokens["auth-2"] = ["s3cret-A"]
    await store.put(OAUTH_NAMESPACE, CALLER.scope, "probe", {"authorization_id": "auth-2"})
    rig.gateway.script(ok("Fetched."))
    second = await go(rig, s, "t1", answers={"acquired": True}, interrupts=first.interrupts())
    assert second.interrupts() == [] and tool_results(second) == ["fetched a ok"]
    assert rig.plugin.ran == ["a", "a", "a"]
    assert await store.get(OAUTH_NAMESPACE, CALLER.scope, "probe") == {"authorization_id": "auth-2"}


@pytest.mark.parametrize("tool_name", ["probe_fetch", "probe_lazy"])
async def test_resolver_failure_is_an_error_message_not_a_run_error(rig, tool_name, caplog):
    """The providers service blips (5xx, timeout): the model gets an error ToolMessage and the
    run finishes; it never ends in RUN_ERROR and nothing pauses."""
    rig.plugin.resolver.fail = RuntimeError("503 from https://dr/oauth s3cret-A")
    rig.gateway.script(tool_call(tool_name, {"item": "a"}, "call_p1"), ok("Probe is unavailable, try again."))
    s = services(rig)
    with caplog.at_level(logging.WARNING, logger="backend.platform.credentials"):
        result = await go(rig, s, "t1", "fetch a")
    assert result.interrupts() == []
    assert "RUN_ERROR" not in result.types()
    (message,) = await tool_messages(s, "t1")
    assert message.status == "error" and "temporary error" in message.content
    assert "503" not in message.content and "s3cret" not in message.content
    assert "RuntimeError" in caplog.text and "s3cret" not in caplog.text
    assert result.text() == "Probe is unavailable, try again."


async def test_invalidate_failure_still_retries_once(rig):
    rig.plugin.resolver.queue[:] = ["stale-s3cret"]
    rig.plugin.resolver.fail_invalidate = True
    rig.gateway.script(tool_call("probe_fetch", {"item": "a"}, "call_p1"), ok("Sorry."))
    s = services(rig)
    result = await go(rig, s, "t1", "fetch a")
    assert result.interrupts() == []
    (message,) = await tool_messages(s, "t1")
    assert message.status == "error" and "rejected" in message.content
    # Both rejections are reported; the failed second report counts as "grant not dropped".
    assert rig.plugin.ran == ["a", "a"] and rig.plugin.resolver.invalidated == 2


async def test_one_prompt_per_tool_call_across_replay(rig):
    """Rejected -> invalidated -> needed -> pause; resumed acquired, the new credential is
    rejected too: an error, never a second credential_required."""
    rig.plugin.resolver.queue[:] = ["stale-s3cret"]
    rig.gateway.script(tool_call("probe_fetch", {"item": "a"}, "call_p1"))
    s = services(rig)
    first = await go(rig, s, "t1", "fetch a")
    assert [i.reason for i in first.interrupts()] == ["credential_required"]
    rig.plugin.resolver.queue[:] = ["stale-again"]
    rig.gateway.script(ok("Sorry."))
    second = await go(rig, s, "t1", answers={"acquired": True}, interrupts=first.interrupts())
    assert second.interrupts() == []
    (message,) = await tool_messages(s, "t1")
    assert message.status == "error" and "connected probe, but the service rejected it" in message.content
    assert rig.plugin.ran == ["a", "a"]
    # The credential the user just connected is not invalidated (its grant is kept).
    assert rig.plugin.resolver.invalidated == 1 and rig.plugin.resolver.queue == ["stale-again"]


async def test_acquired_but_still_missing_is_an_error(rig):
    rig.gateway.script(tool_call("probe_fetch", {"item": "a"}, "call_p1"))
    s = services(rig)
    first = await go(rig, s, "t1", "fetch a")
    rig.gateway.script(ok("Sorry."))
    second = await go(rig, s, "t1", answers={"acquired": True}, interrupts=first.interrupts())
    assert second.interrupts() == []
    (message,) = await tool_messages(s, "t1")
    assert message.status == "error" and "still not available" in message.content
    assert rig.plugin.ran == []  # declared: the body never ran


async def test_acquired_but_not_connected_runs_nothing_twice(rig):
    """The user answers acquired without connecting. Declared: the body never runs. Undeclared:
    the body runs once per pass (it resolves inside), never twice in the resumed pass."""
    rig.gateway.script(tool_calls(("probe_fetch", {"item": "a"}, "c1"), ("probe_lazy", {"item": "b"}, "c2")))
    s = services(rig)
    first = await go(rig, s, "t1", "fetch a and b")
    assert sorted(raw(i)["tool"] for i in first.interrupts()) == ["probe_fetch", "probe_lazy"]
    assert rig.plugin.ran == ["lazy:b"]
    rig.gateway.script(ok("Sorry."))
    second = await go(rig, s, "t1", answers={"acquired": True}, interrupts=first.interrupts())
    assert second.interrupts() == []
    messages = await tool_messages(s, "t1")
    assert len(messages) == 2
    for message in messages:
        assert message.status == "error" and "still not available after the user said" in message.content
    assert rig.plugin.ran == ["lazy:b", "lazy:b"]


async def test_second_credential_is_named_then_asked_for_on_retry(rig):
    """A tool declares probe and resolves other in its body. After probe is connected, the
    resumed pass runs the body once and reports other honestly (index 0 holds probe's answer,
    so other can't be asked for in this call); the model's retry asks for other, then runs."""
    rig.gateway.script(tool_call("probe_pair", {"item": "a"}, "call_1"))
    s = services(rig)
    first = await go(rig, s, "t1", "copy a")
    (pause,) = first.interrupts()
    assert raw(pause)["credential"] == identity("probe")
    assert rig.plugin.ran == []
    rig.plugin.resolver.queue.append("s3cret-A")
    # The model reads the error and calls the tool again.
    rig.gateway.script(tool_call("probe_pair", {"item": "a"}, "call_2"))
    second = await go(rig, s, "t1", answers={"acquired": True}, interrupts=first.interrupts())
    (message,) = await tool_messages(s, "t1")
    assert message.status == "error" and message.tool_call_id == "call_1"
    assert "other credential" in message.content and "Call the tool again" in message.content
    assert "still not available" not in message.content
    # call_1 ran once (not again after the replayed answer); call_2 ran up to other and paused.
    assert rig.plugin.ran == ["pair:a", "pair:a"]
    (pause,) = second.interrupts()
    assert raw(pause)["tool_call"] == "call_2"
    assert raw(pause)["credential"] == identity("other")
    assert raw(pause)["acquire"] == {"method": "test", "provider": "other"}
    rig.plugin.resolver.other.append("s3cret-B")
    rig.gateway.script(ok("Copied."))
    third = await go(rig, s, "t1", answers={"acquired": True}, interrupts=second.interrupts())
    assert third.interrupts() == [] and tool_results(third) == ["copied a ok"]
    assert rig.plugin.ran == ["pair:a", "pair:a", "pair:a"]
    assert third.text() == "Copied."


@pytest.mark.parametrize(
    "answer",
    [{"acquired": True, "credential": None}, {"acquired": True, "credential": {"kind": "token", "provider": "other"}}],
    ids=["no-identity", "other-identity"],
)
async def test_answer_for_another_credential_is_not_acquired(rig, answer):
    rig.gateway.script(tool_call("probe_fetch", {"item": "a"}, "call_p1"))
    s = services(rig)
    first = await go(rig, s, "t1", "fetch a")
    rig.gateway.script(ok("Sorry."))
    second = await go(rig, s, "t1", answers=answer, interrupts=first.interrupts())
    assert second.interrupts() == []
    (message,) = await tool_messages(s, "t1")
    assert message.status == "error" and "has not been asked" in message.content
    assert rig.plugin.ran == []


async def test_replayed_decline_is_not_reported_for_another_credential(rig):
    """The user declined probe, but it resolves on resume anyway (granted as the popup
    closed); the body then needs other. Index 0 replays probe's decline: other was never
    asked for, so the result says so rather than "the user did not connect other"."""
    rig.gateway.script(tool_call("probe_pair", {"item": "a"}, "call_1"))
    s = services(rig)
    first = await go(rig, s, "t1", "copy a")
    rig.plugin.resolver.queue.append("s3cret-A")
    rig.gateway.script(ok("Okay."))
    await go(rig, s, "t1", answers={"acquired": False}, interrupts=first.interrupts())
    (message,) = await tool_messages(s, "t1")
    assert message.status == "error" and "has not been asked" in message.content
    assert "did not connect" not in message.content


async def test_interrupt_in_the_tool_body_gets_its_own_answer(rig):
    """The credential answer is taken at index 0 at the start of the resumed pass, so the
    body's own interrupt (index 1) pauses and gets its own answer, never the credential one."""
    rig.gateway.script(tool_call("probe_confirm", {"item": "a"}, "call_1"))
    s = services(rig)
    first = await go(rig, s, "t1", "delete a")
    assert [i.reason for i in first.interrupts()] == ["credential_required"]
    rig.plugin.resolver.queue.append("s3cret-A")
    second = await go(rig, s, "t1", answers={"acquired": True}, interrupts=first.interrupts())
    (confirm,) = second.interrupts()
    assert confirm.reason == "confirm" and rig.plugin.ran == []
    rig.gateway.script(ok("Deleted."))
    third = await go(rig, s, "t1", answers={"yes": True}, interrupts=second.interrupts())
    assert third.interrupts() == [] and tool_results(third) == ["deleted a"]
    assert rig.plugin.ran == ["confirm:a:{'yes': True}"]


async def test_undeclared_tool_pauses_from_inside(rig):
    rig.gateway.script(tool_call("probe_lazy", {"item": "a"}, "call_l1"))
    s = services(rig)
    first = await go(rig, s, "t1", "fetch a lazily")
    assert raw(first.interrupts()[0])["tool"] == "probe_lazy"
    rig.plugin.resolver.queue.append("s3cret-A")
    rig.gateway.script(ok("Done."))
    second = await go(rig, s, "t1", answers={"acquired": True}, interrupts=first.interrupts())
    assert tool_results(second) == ["lazy a ok"]
    assert rig.plugin.ran == ["lazy:a", "lazy:a"]  # undeclared: the body re-runs on resume


async def test_parallel_calls_pause_together_and_resume_together(rig):
    rig.gateway.script(tool_calls(("probe_fetch", {"item": "a"}, "c1"), ("probe_fetch", {"item": "b"}, "c2")))
    s = services(rig)
    first = await go(rig, s, "t1", "fetch a and b")
    interrupts = first.interrupts()
    assert sorted(i.tool_call_id for i in interrupts) == ["c1", "c2"]
    assert {i.reason for i in interrupts} == {"credential_required"}
    rig.plugin.resolver.queue.append("s3cret-A")
    rig.gateway.script(ok("Both."))
    second = await go(rig, s, "t1", answers={"acquired": True}, interrupts=interrupts)
    assert second.interrupts() == []
    assert sorted(tool_results(second)) == ["fetched a ok", "fetched b ok"]
    assert sorted(rig.plugin.ran) == ["a", "b"]


async def test_parallel_rejections_invalidate_only_the_rejected_credential(rig):
    """Both calls hold the stale token and get a 401: the first invalidates it and retries with
    the new one; the second must not invalidate that new one (it never used it)."""
    rig.plugin.resolver.queue[:] = ["stale-s3cret", "s3cret-B"]
    rig.gateway.script(
        tool_calls(("probe_fetch", {"item": "a"}, "c1"), ("probe_fetch", {"item": "b"}, "c2")), ok("Both.")
    )
    result = await go(rig, services(rig), "t1", "fetch a and b")
    assert result.interrupts() == []
    assert sorted(tool_results(result)) == ["fetched a ok", "fetched b ok"]
    assert rig.plugin.resolver.invalidated == 1 and rig.plugin.resolver.queue == ["s3cret-B"]


async def test_nothing_can_acquire_is_an_error_without_pause(rig):
    rig.gateway.script(tool_call("probe_nowhere", {"item": "a"}, "call_n1"), ok("Can't."))
    s = services(rig)
    result = await go(rig, s, "t1", "fetch from nowhere")
    assert result.interrupts() == []
    (message,) = await tool_messages(s, "t1")
    assert isinstance(message.content, str)
    assert message.status == "error" and "nowhere" in message.content
    # Nothing that would tell the model how to forge one.
    assert "NOWHERE_ACCESS_TOKEN" not in message.content and "x-datarobot" not in message.content.lower()
    assert "env" not in message.content and "header" not in message.content.lower()
    assert rig.plugin.ran == []


async def test_approval_then_credential_then_one_run(rig):
    rig.gateway.script(tool_call("probe_fetch", {"item": "a"}, "call_p1"))
    s = services(rig, agent_profile="cred-approval")
    first = await go(rig, s, "t1", "fetch a")
    assert [i.reason for i in first.interrupts()] == ["tool_approval"]
    second = await go(rig, s, "t1", answers={"approved": True}, interrupts=first.interrupts())
    assert [i.reason for i in second.interrupts()] == ["credential_required"]
    rig.plugin.resolver.queue.append("s3cret-A")
    rig.gateway.script(ok("Fetched."))
    third = await go(rig, s, "t1", answers={"acquired": True}, interrupts=second.interrupts())
    assert third.interrupts() == []
    assert tool_results(third) == ["fetched a ok"]
    assert rig.plugin.ran == ["a"]


async def test_subagent_tool_pauses_the_parent_run(rig):
    task = {"description": "Fetch a with probe_fetch", "subagent_type": "general-purpose"}
    rig.gateway.script(tool_call("task", task, "call_task"), tool_call("probe_fetch", {"item": "a"}, "call_sub"))
    s = services(rig)
    first = await go(rig, s, "t1", "delegate fetching a")
    (interrupt,) = first.interrupts()
    assert interrupt.reason == "credential_required" and raw(interrupt)["tool_call"] == "call_sub"
    rig.plugin.resolver.queue.append("s3cret-A")
    rig.gateway.script(ok("Sub done."), ok("Main done."))
    second = await go(rig, s, "t1", answers={"acquired": True}, interrupts=first.interrupts())
    assert second.interrupts() == []
    assert "fetched a ok" in tool_results(second)
    assert rig.plugin.ran == ["a"]
    assert second.text().endswith("Main done.")


# ── the middleware alone ──


def request(tool_=None, context=None) -> ToolCallRequest:
    class Runtime:
        pass

    runtime: Any = Runtime()
    runtime.context = context
    return ToolCallRequest(tool_call={"name": "x", "args": {}, "id": "c1"}, tool=tool_, state={}, runtime=runtime)


async def test_graph_interrupt_passes_through():
    async def handler(_request):
        raise GraphInterrupt((Interrupt(value={"reason": "other"}, id="i1"),))

    with pytest.raises(GraphInterrupt):
        await CredentialMiddleware().awrap_tool_call(request(), handler)


async def test_tool_without_spec_is_passed_straight_through():
    seen = []

    async def handler(req):
        seen.append(req)
        return ToolMessage("ok", tool_call_id="c1")

    req = request()
    assert (await CredentialMiddleware().awrap_tool_call(req, handler)).content == "ok"
    assert seen == [req]


# ── no secret anywhere ──


def _decoded(value: Any) -> list[str]:
    """``value`` as JSON plus every base64 string in it decoded (checkpoint blobs are b64)."""
    out = [json.dumps(value, default=str)]

    def walk(v: Any) -> None:
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list | tuple):
            for x in v:
                walk(x)
        elif isinstance(v, str) and len(v) >= 8:
            try:
                out.append(base64.b64decode(v, validate=True).decode("utf-8", "replace"))
            except (binascii.Error, ValueError):
                pass

    walk(value)
    return out


@pytest.mark.parametrize("capture", [False, True], ids=["content-off", "content-on"])
async def test_no_secret_in_storage_history_payloads_spans_or_logs(rig, caplog, spans, capture):
    caplog.set_level(logging.DEBUG)
    s = services(rig, otel_capture_message_content=capture)
    resolver = rig.plugin.resolver
    # Pause, then acquire.
    rig.gateway.script(tool_call("probe_fetch", {"item": "a"}, "call_p1"))
    first = await go(rig, s, "t1", "fetch a")
    resolver.queue.append("s3cret-A")
    rig.gateway.script(ok("Fetched."))
    await go(rig, s, "t1", answers={"acquired": True}, interrupts=first.interrupts())
    # Declined.
    rig.gateway.script(tool_call("probe_fetch", {"item": "b"}, "call_p2"))
    resolver.queue.clear()
    paused = await go(rig, s, "t2", "fetch b")
    await go(rig, s, "t2", answers={"acquired": False}, interrupts=paused.interrupts())
    # Rejected, then retried with a fresh credential.
    resolver.queue[:] = ["stale-s3cret", "s3cret-B"]
    rig.gateway.script(tool_call("probe_fetch", {"item": "c"}, "call_p3"), ok("Fetched c."))
    await go(rig, s, "t3", "fetch c")

    haystack: list[str] = []
    for session in rig.fake.sessions.values():
        haystack += _decoded(session.wire()) + _decoded(session.events)
    for thread in ("t1", "t2", "t3"):
        history = await s.threads.history(CALLER.scope, thread)
        assert history["messages"]
        haystack += _decoded(history)
    haystack += _decoded(rig.payloads)
    haystack += _decoded(rig.gateway.requests)
    haystack.append(repr(s.runner.context(CALLER, "t1")))
    for span in spans.get_finished_spans():
        haystack += _decoded(dict(span.attributes or {})) + [str(e.attributes) for e in span.events]
    haystack.append(caplog.text)
    text = "\n".join(haystack)
    # Positive control: the search does see tool output inside the b64 checkpoint blobs.
    assert "fetched a ok" in "\n".join(h for s_ in rig.fake.sessions.values() for h in _decoded(s_.events))
    for secret in SECRETS:
        assert secret not in text, secret
