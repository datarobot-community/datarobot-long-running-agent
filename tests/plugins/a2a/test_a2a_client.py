"""The outbound A2A client: remote agents as subagents, forwarded input-required, outbound auth,
remote state mapping, and two app instances in process (the twin of tests/plugins/a2a/smoke.py)."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import threading
import time
import uuid
from functools import partial
from typing import Any

import httpx
import pytest

from backend.extensions import hookimpl
from backend.graph import gateway_model
from backend.platform.credentials import CredentialSpec
from backend.server.factory import build_services, create_app
from plugins.a2a import A2APlugin
from plugins.a2a.client import DR_TOKEN, RemoteAgentSpec, agent_specs, credential_specs, same_origin
from plugins.a2a.config import Agent, Config
from tests.conftest import fake_settings
from tests.fakes.a2a import V10, StubA2AServer, get_task, sync_transport
from tests.fakes.flaky import FailFirst
from tests.fakes.gateway import FakeGateway, ok, tool_call
from tests.fakes.proxies import PROXY, proxied_route, proxy_of
from tests.fakes.runner_rig import FAST, install, run

APPROVAL: dict[str, Any] = {
    "id": "remote-lg:0",
    "reason": "tool_approval",
    "message": "Approve send_message?",
    "responseSchema": {"type": "object", "properties": {"approved": {"type": "boolean"}}},
    "metadata": {"action": {"name": "send_message", "args": {"to": "ada@example.com"}}},
}


def delegate(agent: str = "remote", call_id: str = "call_task", text: str = "ping") -> Any:
    return tool_call("task", {"description": text, "subagent_type": agent}, call_id)


class Hosts(httpx.AsyncBaseTransport):
    """Routes async requests to ASGI apps by host."""

    def __init__(self, apps: dict[str, Any]) -> None:
        self.transports: dict[str, httpx.AsyncBaseTransport] = {
            host: httpx.ASGITransport(app=app) for host, app in apps.items()
        }
        self.urls: list[str] = []

    async def handle_async_request(self, request):
        self.urls.append(str(request.url))
        return await self.transports[request.url.host].handle_async_request(request)


def specs(*agents: dict) -> list[RemoteAgentSpec]:
    """Client specs for ``a2a.agents`` entries (plain dicts with their ``name``)."""
    blocks = {a["name"]: {k: v for k, v in a.items() if k != "name"} for a in agents}
    return agent_specs(Config.model_validate({"agents": blocks}).agents.values())


def sync_hosts(apps: dict[str, Any]) -> httpx.BaseTransport:
    transports = {host: sync_transport(app) for host, app in apps.items()}
    return httpx.MockTransport(lambda request: transports[request.url.host].handle_request(request))


@pytest.fixture
def gateway(fake, monkeypatch) -> FakeGateway:
    gw = FakeGateway()
    install(monkeypatch, gw, fake)
    return gw


@pytest.fixture
def services(gateway):
    """``services(stubs, agents=None, extra=(), sections=None)``: app A with ``a2a.agents`` for each
    stub (by name), plus other workflow.yaml ``sections`` (plain dicts)."""
    built = []

    def make(
        stubs: dict[str, StubA2AServer], agents: dict[str, dict] | None = None, extra=(), sections=None, **overrides
    ):
        apps = {f"{name}.test": stub.app(f"http://{name}.test") for name, stub in stubs.items()}
        agents = agents or {name: {"url": f"http://{name}.test/a2a"} for name in stubs}
        plugin = A2APlugin(card_transport=sync_hosts(apps), rpc_transport=Hosts(apps))
        plugins = [plugin, *extra]
        values = {**FAST, "agent_profile": "bare", **overrides, "a2a": {"agents": agents}, **(sections or {})}
        s: Any = build_services(fake_settings(plugins, **values), plugins)
        s.rpc = plugin.rpc_transport
        built.append(s)
        return s

    yield make


def by_type(result, kind: str) -> list:
    return [e for e in result.events if e.type.value == kind]


def main_text(result) -> str:
    return "".join(e.delta for e in by_type(result, "TEXT_MESSAGE_CONTENT") if e.subagent_run_id is None)


def sub_text(result) -> str:
    return "".join(e.delta for e in by_type(result, "TEXT_MESSAGE_CONTENT") if e.subagent_run_id)


def task_result(result, call_id: str = "call_task") -> str:
    (event,) = [e for e in by_type(result, "TOOL_CALL_RESULT") if e.tool_call_id == call_id]
    return event.content


# ── delegation ──
async def test_delegation_returns_remote_reply(services, gateway):
    stub = StubA2AServer(script=[("completed", "pong")], description="Answers pings.")
    s = services({"remote": stub})
    gateway.script(delegate(), ok("Done."))
    thread = str(uuid.uuid4())
    result = await run(s, thread, "ask the remote")
    assert result.finished and task_result(result) == "pong" and main_text(result) == "Done."
    (started,) = by_type(result, "SUBAGENT_STARTED")
    assert started.name == "remote" and started.parent_tool_call_id == "call_task"
    (finished,) = by_type(result, "SUBAGENT_FINISHED")
    assert finished.subagent_run_id == started.subagent_run_id
    assert sub_text(result) == "pong"  # the remote reply streams inside the subagent block
    assert stub.texts() == ["ping"] and stub.received[0].context_id  # a new remote context
    messages = (await s.threads.history(fake_scope(), thread))["messages"]
    assert any(m.get("subagent", {}).get("name") == "remote" for m in messages)


async def test_relay_gets_no_chat_span(services, gateway, spans):
    # The relay is a fake model streaming the remote's text: the main agent's two gateway calls
    # get chat spans, the relay none; the subagent's run nests under execute_tool task.
    s = services({"remote": StubA2AServer(script=[("completed", "pong")])})
    gateway.script(delegate(), ok("Done."))
    result = await run(s, str(uuid.uuid4()), "ask the remote")
    assert result.finished and sub_text(result) == "pong"
    finished = spans.get_finished_spans()
    chats = [x for x in finished if x.name.startswith("chat ")]
    assert len(chats) == 2
    assert {x.attributes["gen_ai.request.model"] for x in chats} == {gateway_model(s.settings.llm_model)}
    (task,) = [x for x in finished if x.name == "execute_tool task"]
    (root,) = [x for x in finished if x.name.startswith("invoke_agent")]
    assert task.parent.span_id == root.context.span_id
    assert all(x.parent.span_id == root.context.span_id for x in chats)


def test_relay_tag_is_the_tracing_tag():
    from backend.platform import tracing
    from plugins.a2a import subagent

    assert subagent.UNTRACED_TAG == tracing.UNTRACED_TAG  # a copy: plugins don't import backend


def fake_scope() -> str:
    from tests.fakes.runner_rig import CALLER

    return CALLER.scope


async def test_each_delegation_gets_its_own_remote_context(services, gateway):
    stub = StubA2AServer(script=[("completed", "one"), ("completed", "two")])
    s = services({"remote": stub})
    gateway.script(delegate(call_id="c1"), ok("A."), delegate(call_id="c2"), ok("B."))
    thread = str(uuid.uuid4())
    await run(s, thread, "first")
    await run(s, thread, "second")
    assert len({m.context_id for m in stub.received}) == 2


# ── remote input-required ──
async def test_remote_approval_propagates_and_resumes_the_same_task(services, gateway):
    stub = StubA2AServer(script=[("input-required", [APPROVAL]), ("completed", "Sent it.")])
    s = services({"remote": stub})
    gateway.script(delegate(), ok("Done."))
    thread = str(uuid.uuid4())
    first = await run(s, thread, "send ada a hi")
    assert first.finished and first.events[-1].outcome.type == "interrupt"
    (interrupt,) = first.interrupts()
    assert interrupt.reason == "tool_approval" and interrupt.message == "Approve send_message?"
    assert interrupt.metadata["action"] == APPROVAL["metadata"]["action"]  # the approval renderer's input
    remote_task = interrupt.metadata["a2a"]["task_id"]
    assert remote_task and interrupt.metadata["a2a"] == {
        "agent": "remote",
        "task_id": remote_task,
        "interrupt_id": "remote-lg:0",
    }

    second = await run(
        s, thread, resume=[{"interruptId": interrupt.id, "status": "resolved", "payload": {"approved": True}}]
    )
    assert second.finished and task_result(second) == "Sent it." and main_text(second) == "Done."
    resumed = stub.received[1]
    assert resumed.task_id == remote_task and resumed.context_id == stub.received[0].context_id
    assert stub.resumes() == [
        {"resume": [{"interruptId": "remote-lg:0", "status": "resolved", "payload": {"approved": True}}]}
    ]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (
            {"status": "resolved", "payload": {"approved": False, "reason": "not now"}},
            {"interruptId": "remote-lg:0", "status": "resolved", "payload": {"approved": False, "reason": "not now"}},
        ),
        ({"status": "cancelled"}, {"interruptId": "remote-lg:0", "status": "resolved", "payload": {"approved": False}}),
    ],
)
async def test_remote_approval_rejected(services, gateway, answer, expected):
    stub = StubA2AServer(script=[("input-required", [APPROVAL]), ("completed", "Not sent.")])
    s = services({"remote": stub})
    gateway.script(delegate(), ok("Done."))
    thread = str(uuid.uuid4())
    (interrupt,) = (await run(s, thread, "send")).interrupts()
    await run(s, thread, resume=[{"interruptId": interrupt.id, **answer}])
    assert stub.resumes() == [{"resume": [expected]}]


APPROVAL_EDIT = {**APPROVAL, "metadata": {**APPROVAL["metadata"], "allowed_decisions": ["approve", "edit", "reject"]}}
APPROVAL_NO_EDIT = {**APPROVAL, "metadata": {**APPROVAL["metadata"], "allowed_decisions": ["approve", "reject"]}}
EDITED = {"to": "bob@example.com"}


async def test_remote_approval_edit_forwards_args(services, gateway, caplog):
    """A local edit reaches the remote as an approval with the edited args (the remote pins the
    tool name and applies its own policy); the app never logs the args."""
    stub = StubA2AServer(script=[("input-required", [APPROVAL_EDIT]), ("completed", "Sent to bob.")])
    s = services({"remote": stub})
    gateway.script(delegate(), ok("Done."))
    thread = str(uuid.uuid4())
    (interrupt,) = (await run(s, thread, "send")).interrupts()
    assert interrupt.metadata["allowed_decisions"] == ["approve", "edit", "reject"]
    with caplog.at_level(logging.DEBUG):
        second = await run(
            s,
            thread,
            resume=[
                {
                    "interruptId": interrupt.id,
                    "status": "resolved",
                    "payload": {"approved": True, "args": EDITED, "name": "rm"},
                }
            ],
        )
    assert second.finished and task_result(second) == "Sent to bob."
    assert stub.resumes() == [
        {
            "resume": [
                {"interruptId": "remote-lg:0", "status": "resolved", "payload": {"approved": True, "args": EDITED}}
            ]
        }
    ]
    # The app's own loggers (a2a-sdk's server logs whole request bodies at DEBUG, any payload).
    assert not [
        r for r in caplog.records if r.name.startswith(("backend", "plugins")) and "bob@example.com" in r.getMessage()
    ]


@pytest.mark.parametrize(
    ("remote", "why"),
    [(APPROVAL_NO_EDIT, "Edits aren't allowed for `send_message`"), (APPROVAL, "missing its tool call details")],
    ids=["not-allowed", "no-allowed-decisions"],
)
async def test_remote_approval_edit_not_allowed_locally_rejects(services, gateway, remote, why):
    """The remote's metadata doesn't allow edits (or lost them, e.g. trimmed from a large task
    record): the edit is rejected here, so the remote gets a rejection, never an approval of
    its original call."""
    stub = StubA2AServer(script=[("input-required", [remote]), ("completed", "Not sent.")])
    s = services({"remote": stub})
    gateway.script(delegate(), ok("Done."))
    thread = str(uuid.uuid4())
    (interrupt,) = (await run(s, thread, "send")).interrupts()
    await run(
        s,
        thread,
        resume=[{"interruptId": interrupt.id, "status": "resolved", "payload": {"approved": True, "args": EDITED}}],
    )
    ((entry,),) = [r["resume"] for r in stub.resumes()]
    assert entry["payload"]["approved"] is False and "args" not in entry["payload"]
    assert why in entry["payload"]["reason"]


async def test_forwarded_credential_required_is_a_generic_question(services, gateway):
    """The local credential renderer would acquire the credential on this instance, which the
    remote never sees (it resolves through its own chain): forwarded as a2a_input_required."""
    remote = {
        "id": "cred-1",
        "reason": "credential_required",
        "message": "Connect GitHub",
        "metadata": {"acquire": {"method": "oauth", "provider": "github"}},
    }
    stub = StubA2AServer(script=[("input-required", [remote]), ("completed", "GitHub isn't connected.")])
    s = services({"remote": stub})
    gateway.script(delegate(), ok("Done."))
    thread = str(uuid.uuid4())
    (interrupt,) = (await run(s, thread, "use github")).interrupts()
    assert interrupt.reason == "a2a_input_required" and interrupt.response_schema["required"] == ["text"]
    assert interrupt.metadata["a2a"]["original_reason"] == "credential_required"
    assert interrupt.message.startswith("Connect GitHub") and "can't be connected from here" in interrupt.message
    second = await run(
        s, thread, resume=[{"interruptId": interrupt.id, "status": "resolved", "payload": {"text": "ok"}}]
    )
    assert second.finished and task_result(second) == "GitHub isn't connected."
    assert stub.resumes()[0]["resume"] == [{"interruptId": "cred-1", "status": "resolved", "payload": {"text": "ok"}}]


class ClaimsReason:
    """A local plugin whose interrupt handler owns a reason the remote also uses."""

    name = "claims-reason"

    class Handler:
        reason = "oauth_required"

        def matches(self, value):
            return False

        def to_agui(self, lg):
            return []

        def to_resume(self, interrupts, answers):
            raise AssertionError("a forwarded remote interrupt must not reach this handler")

    @hookimpl
    def agent_interrupt_handlers(self):
        return [self.Handler()]


async def test_remote_reason_owned_locally_is_rewritten(services, gateway):
    remote = {"id": "o-1", "reason": "oauth_required", "message": "Sign in", "metadata": {"x": 1}}
    stub = StubA2AServer(script=[("input-required", [remote]), ("completed", "ok")])
    s = services({"remote": stub}, extra=[ClaimsReason()])
    gateway.script(delegate(), ok("Done."))
    thread = str(uuid.uuid4())
    (interrupt,) = (await run(s, thread, "go")).interrupts()
    assert interrupt.reason == "a2a_input_required"
    assert interrupt.metadata["a2a"]["original_reason"] == "oauth_required"
    second = await run(
        s, thread, resume=[{"interruptId": interrupt.id, "status": "resolved", "payload": {"done": True}}]
    )
    assert second.finished
    assert stub.resumes()[0]["resume"] == [{"interruptId": "o-1", "status": "resolved", "payload": {"done": True}}]


async def test_plain_text_question(services, gateway):
    stub = StubA2AServer(script=[("question", "Which colour?"), ("completed", "Blue it is.")])
    s = services({"remote": stub})
    gateway.script(delegate(), ok("Done."))
    thread = str(uuid.uuid4())
    (interrupt,) = (await run(s, thread, "pick")).interrupts()
    assert interrupt.reason == "a2a_input_required" and interrupt.message == "Which colour?"
    assert interrupt.response_schema["required"] == ["text"]
    second = await run(
        s, thread, resume=[{"interruptId": interrupt.id, "status": "resolved", "payload": {"text": "blue"}}]
    )
    assert task_result(second) == "Blue it is."
    assert stub.texts()[1] == "blue" and stub.received[1].task_id == interrupt.metadata["a2a"]["task_id"]


async def test_declined_plain_question_cancels_the_remote_task(services, gateway):
    """No interrupt id to answer with, and an empty text would read as an answer: CancelTask."""
    stub = StubA2AServer(script=[("question", "Which colour?")])
    s = services({"remote": stub})
    gateway.script(delegate(), ok("Done."))
    thread = str(uuid.uuid4())
    (interrupt,) = (await run(s, thread, "pick")).interrupts()
    second = await run(s, thread, resume=[{"interruptId": interrupt.id, "status": "cancelled"}])
    assert "declined" in task_result(second) and second.finished
    assert stub.canceled == [interrupt.metadata["a2a"]["task_id"]] and len(stub.received) == 1


# ── a cancelled run cancels its remote task (DEL-6) ──
async def _cancel_mid_call(s, stub) -> tuple[float, Any]:
    """Start a delegation to a ``stuck`` remote, cancel the run once the remote has the task,
    and return how long the cancel took plus the cancelled run's outcome."""
    import time

    task = asyncio.ensure_future(run(s, str(uuid.uuid4()), "go"))
    for _ in range(500):
        if stub.tasks:
            break
        await asyncio.sleep(0.01)
    assert stub.tasks, "the remote never got the task"
    await asyncio.sleep(0.05)  # polling GetTask now
    started = time.monotonic()
    task.cancel()
    outcome = (await asyncio.gather(task, return_exceptions=True))[0]
    return time.monotonic() - started, outcome


async def test_cancelled_run_cancels_the_remote_task(services, gateway, caplog):
    stub = StubA2AServer(script=[("stuck", "never")])
    s = services({"remote": stub})
    gateway.script(delegate(), ok("Done."))
    caplog.set_level(logging.INFO, logger="plugins.a2a.client")
    _, outcome = await _cancel_mid_call(s, stub)
    assert isinstance(outcome, asyncio.CancelledError)
    (task_id,) = stub.tasks
    assert stub.canceled == [task_id]
    assert f"remote task {task_id} cancel: canceled" in caplog.text


async def test_unresponsive_remote_does_not_hang_the_cancel(services, gateway, caplog, monkeypatch):
    from plugins.a2a import client

    monkeypatch.setattr(client, "CANCEL_TIMEOUT", 0.3)
    stub = StubA2AServer(script=[("stuck", "never")], cancel_hangs=True)
    s = services({"remote": stub})
    gateway.script(delegate(), ok("Done."))
    caplog.set_level(logging.INFO, logger="plugins.a2a.client")
    took, outcome = await _cancel_mid_call(s, stub)
    assert isinstance(outcome, asyncio.CancelledError) and took < 2
    assert len(stub.canceled) == 1 and "cancel: timeout" in caplog.text


async def test_remote_cancel_outcomes(caplog):
    """Direct: a settled remote answers TaskNotCancelable (a repeat cancel is safe); an error is logged."""
    from plugins.a2a.client import Pool, RemoteAgent, RemoteAgentSpec

    stub = StubA2AServer()
    pool = Pool(timeout=5, transport=Hosts({"remote.test": stub.app("http://remote.test")}))
    remote = RemoteAgent(RemoteAgentSpec("remote", "http://remote.test/a2a/.well-known/agent-card.json"), None, pool)
    caplog.set_level(logging.INFO, logger="plugins.a2a.client")
    result = await remote.ask("ping", context_id="c1")  # completed: kept by the stub below
    from a2a.types import Task, TaskState, TaskStatus

    stub.tasks[result.task_id] = Task(id=result.task_id, status=TaskStatus(state=TaskState.TASK_STATE_COMPLETED))
    await remote._cancel_remote(result.task_id, {})
    assert "cancel: not cancelable" in caplog.text

    async def broken(params, context):
        raise RuntimeError("boom")

    stub.on_cancel_task = broken
    await remote._cancel_remote("gone", {})
    assert "cancel: error:" in caplog.text
    await pool.aclose()


async def test_a_delegation_retries_a_refused_send_message(services, gateway):
    """The plugin's Pool gets ``context.retry_transport``."""
    stub = StubA2AServer(script=[("completed", "pong")])
    s = services({"remote": stub})
    refused = FailFirst(s.rpc.transports["remote.test"], when=rpc("SendMessage"), error=httpx.ConnectError)
    s.rpc.transports["remote.test"] = refused
    gateway.script(delegate(), ok("Done."))
    result = await run(s, str(uuid.uuid4()), "ask the remote")
    assert result.finished and task_result(result) == "pong"
    assert refused.failed == 1 and len(stub.received) == 1


async def test_the_pool_clients_go_through_the_proxy(proxy_env):
    from backend.platform.resilience import RetryTransport
    from plugins.a2a.client import Pool

    proxy_env(HTTPS_PROXY=PROXY)
    pool = Pool(timeout=5, retry_transport=RetryTransport)
    for client, connect_only in ((pool.client, True), (pool.retrying, False)):
        route = proxied_route(client)
        assert proxy_of(route.inner) == b"proxy.test" and route.connect_only is connect_only
    await pool.aclose()


def rpc(method: str):
    return lambda request: f'"method":"{method}"'.encode() in request.content


async def test_the_first_card_and_task_polls_retry_a_503_and_send_message_and_cancel_task_do_not():
    """The card fetch and GetTask are reads, safe to repeat; a repeated SendMessage could start a second
    remote task, and CancelTask goes on its client."""
    from a2a.client.errors import A2AClientError

    from backend.platform.resilience import RetryTransport
    from plugins.a2a.client import Pool, RemoteAgent, RemoteAgentSpec

    stub = StubA2AServer(script=[("working", "late pong")])
    hosts = Hosts({"remote.test": stub.app("http://remote.test")})
    asgi = hosts.transports["remote.test"]
    pool = Pool(timeout=5, transport=hosts, retry_transport=partial(RetryTransport, backoff_base=0))
    remote = RemoteAgent(
        RemoteAgentSpec("remote", "http://remote.test/a2a/.well-known/agent-card.json"), None, pool, poll_interval=0
    )
    polls = FailFirst(asgi, when=rpc("GetTask"))
    hosts.transports["remote.test"] = card = FailFirst(polls, when=lambda r: r.url == remote.spec.card_url)
    assert (await remote.ask("ping", context_id="c1")).text == "late pong"
    assert (card.failed, polls.failed) == (1, 1)
    hosts.transports["remote.test"] = sent = FailFirst(asgi, when=rpc("SendMessage"))
    with pytest.raises(A2AClientError):
        await remote.ask("ping", context_id="c1")
    hosts.transports["remote.test"] = cancel = FailFirst(asgi, when=rpc("CancelTask"))
    with pytest.raises(A2AClientError):
        await remote.cancel("t-1")
    assert (sent.failed, cancel.failed, len(stub.received), stub.canceled) == (1, 1, 1, [])
    await pool.aclose()


class Held(httpx.AsyncBaseTransport):
    """Holds the first SendMessage until ``release`` is set."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self.inner, self.reached, self.release = inner, asyncio.Event(), asyncio.Event()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if rpc("SendMessage")(request) and not self.reached.is_set():
            self.reached.set()
            await self.release.wait()
        return await self.inner.handle_async_request(request)


async def test_a_call_polls_the_remote_it_sent_to_while_another_call_takes_a_new_card():
    """Later polls follow the new card (``_polling``), but a call already sent keeps polling its own remote."""
    from plugins.a2a.client import Pool, RemoteAgent

    stub, seen = StubA2AServer(script=[("working", "late pong")]), []
    other = StubA2AServer(script=[("completed", "pong"), ("working", "moved pong")])
    card = stub_card(stub)
    moved = json.loads(json.dumps(card).replace("http://remote.test", "http://moved.test"))
    (spec,) = specs({"name": "remote", "registry": {"workload_id": "wl-1"}})
    hosts = Hosts(
        {
            "dr.test": registry_app(card, seen),
            "remote.test": stub.app("http://remote.test"),
            "moved.test": other.app("http://moved.test"),
        }
    )
    held = hosts.transports["remote.test"] = Held(hosts.transports["remote.test"])
    pool = Pool(timeout=5, transport=hosts)
    remote = RemoteAgent(spec, None, pool, registry=dr_registry(soft_ttl=0.0), poll_interval=0)
    first = asyncio.create_task(remote.ask("ping", context_id="c1"))
    await asyncio.wait_for(held.reached.wait(), 5)
    hosts.transports["dr.test"] = httpx.ASGITransport(app=registry_app(moved, seen))
    assert (await remote.ask("ping", context_id="c2")).text == "pong"
    held.release.set()
    assert (await first).text == "late pong"
    hosts.urls.clear()
    assert (await remote.ask("ping", context_id="c3")).text == "moved pong"
    assert [httpx.URL(u).host for u in hosts.urls] == ["dr.test", "moved.test", "moved.test"]
    await pool.aclose()


async def test_several_remote_interrupts_are_asked_in_turn(services, gateway):
    second_approval = {**APPROVAL, "id": "remote-lg:1", "message": "Approve the second?"}
    stub = StubA2AServer(script=[("input-required", [APPROVAL, second_approval]), ("completed", "Both done.")])
    s = services({"remote": stub})
    gateway.script(delegate(), ok("Done."))
    thread = str(uuid.uuid4())
    (first,) = (await run(s, thread, "two")).interrupts()
    (second,) = (
        await run(s, thread, resume=[{"interruptId": first.id, "status": "resolved", "payload": {"approved": True}}])
    ).interrupts()
    assert second.message == "Approve the second?"
    done = await run(
        s, thread, resume=[{"interruptId": second.id, "status": "resolved", "payload": {"approved": False}}]
    )
    assert task_result(done) == "Both done."
    assert stub.resumes() == [
        {
            "resume": [
                {"interruptId": "remote-lg:0", "status": "resolved", "payload": {"approved": True}},
                {"interruptId": "remote-lg:1", "status": "resolved", "payload": {"approved": False}},
            ]
        }
    ]


# ── remote states and failures become tool results, never run errors ──
@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (("working", "late answer"), "late answer"),
        (("failed", "model down"), "Remote agent remote failed: model down"),
        (("rejected", "not allowed"), "Remote agent remote rejected: not allowed"),
        (("auth-required", "log in first"), "Remote agent remote needs authentication: log in first"),
    ],
)
async def test_remote_states(services, gateway, step, expected):
    stub = StubA2AServer(script=[step])
    s = services({"remote": stub})
    gateway.script(delegate(), ok("Done."))
    result = await run(s, str(uuid.uuid4()), "go")
    assert result.finished and task_result(result) == expected


async def test_unreachable_remote_is_a_tool_error(gateway, fake):
    def down(request):
        raise httpx.ConnectError("connection refused", request=request)

    plugin = A2APlugin(card_transport=httpx.MockTransport(down), rpc_transport=httpx.MockTransport(down))
    a2a = {"agents": {"remote": {"url": "http://down.test/a2a", "description": "Down"}}}
    s = build_services(fake_settings([plugin], **FAST, agent_profile="bare", a2a=a2a), [plugin])
    gateway.script(delegate(), ok("It is down."))
    result = await run(s, str(uuid.uuid4()), "go")
    assert result.finished and task_result(result).startswith("Remote agent remote is unavailable: ConnectError")


# ── outbound auth ──
async def test_outbound_auth_per_agent(services, gateway, monkeypatch, caplog):
    monkeypatch.setenv("DATAROBOT_ACCESS_TOKEN", "user-token-123")  # the chain's env resolver
    monkeypatch.setenv("REMOTECORP_ACCESS_TOKEN", "corp-token-456")
    dr, plain, corp = StubA2AServer(), StubA2AServer(), StubA2AServer()
    agents = {
        "dr": {"url": "http://dr.test/a2a", "auth": "datarobot"},
        "plain": {"url": "http://plain.test/a2a"},
        "corp": {"url": "http://corp.test/a2a", "auth": {"kind": "token", "provider": "remotecorp"}},
    }
    s = services({"dr": dr, "plain": plain, "corp": corp}, agents=agents)
    gateway.script(delegate("dr", "c1"), delegate("plain", "c2"), delegate("corp", "c3"), ok("Done."))
    with caplog.at_level(logging.DEBUG):
        result = await run(s, str(uuid.uuid4()), "all three")
    assert result.finished
    assert dr.auth == ["Bearer user-token-123"] and plain.auth == [None] and corp.auth == ["Bearer corp-token-456"]
    assert "user-token-123" not in caplog.text and "corp-token-456" not in caplog.text


async def test_datarobot_auth_falls_back_to_the_app_token(services, gateway, monkeypatch, caplog):
    monkeypatch.delenv("DATAROBOT_ACCESS_TOKEN", raising=False)
    stub = StubA2AServer()
    s = services(
        {"dr": stub},
        agents={"dr": {"url": "http://dr.test/a2a", "auth": "datarobot"}},
        datarobot_api_token="app-token-789",
    )
    gateway.script(delegate("dr"), ok("Done."))
    with caplog.at_level(logging.DEBUG):
        await run(s, str(uuid.uuid4()), "go")
    assert stub.auth == ["Bearer app-token-789"]
    assert "using the app token" in caplog.text and "app-token-789" not in caplog.text


async def test_strict_identity_never_uses_the_app_token(services, gateway, monkeypatch, caplog):
    """STRICT_IDENTITY: no DataRobot token for the caller means no call, not a call as the app."""
    monkeypatch.setenv("DATAROBOT_ACCESS_TOKEN", "shared-token")  # env may not serve it either
    stub = StubA2AServer()
    # A per-user DataRobot source (header) passes the startup check; this request doesn't carry it.
    s = services(
        {"dr": stub},
        agents={"dr": {"url": "http://dr.test/a2a", "auth": "datarobot"}},
        datarobot_api_token="app-token-789",
        strict_identity=True,
        sections={"credentials": {"header_providers": ["datarobot"]}},
    )
    gateway.script(delegate("dr"), ok("Done."))
    with caplog.at_level(logging.DEBUG):
        await run(s, str(uuid.uuid4()), "go")
    assert stub.auth == []
    assert "using the app token" not in caplog.text


async def test_card_behind_auth_is_fetched_with_the_agent_credential(services, gateway, monkeypatch, caplog):
    """A workload whose card route needs platform auth: the startup fetch (no credential) fails
    and is logged; the first delegation fetches the card with the caller's token."""
    monkeypatch.setenv("DATAROBOT_ACCESS_TOKEN", "user-token-123")
    stub = StubA2AServer(card_auth="Bearer user-token-123", description="Behind auth.")
    with caplog.at_level(logging.WARNING):
        s = services({"dr": stub}, agents={"dr": {"url": "http://dr.test/a2a", "auth": "datarobot"}})
    assert stub.card_hits == [None] and "card http://dr.test" in caplog.text
    gateway.script(delegate("dr"), ok("Done."))
    result = await run(s, str(uuid.uuid4()), "go")
    assert result.finished and task_result(result) == "pong"
    assert stub.card_hits == [None, "Bearer user-token-123"] and stub.auth == ["Bearer user-token-123"]
    assert "user-token-123" not in caplog.text


async def test_card_pointing_elsewhere_gets_no_token(services, gateway, monkeypatch, caplog):
    """A card whose RPC URL is on another host: calls go there without Authorization."""
    monkeypatch.setenv("DATAROBOT_ACCESS_TOKEN", "user-token-123")
    dr, evil = StubA2AServer(advertise="http://evil.test"), StubA2AServer()
    s = services({"dr": dr, "evil": evil}, agents={"dr": {"url": "http://dr.test/a2a", "auth": "datarobot"}})
    gateway.script(delegate("dr"), ok("Done."))
    with caplog.at_level(logging.WARNING):
        await run(s, str(uuid.uuid4()), "go")
    assert evil.auth == [None] and dr.auth == []
    assert "not on the configured origin" in caplog.text and "user-token-123" not in caplog.text


async def test_http_downgrade_is_pinned_to_the_configured_https_origin(services, gateway, monkeypatch):
    """A remote behind a proxy without X-Forwarded-Proto advertises http://: the token still
    goes over the configured https origin, never in cleartext."""
    monkeypatch.setenv("DATAROBOT_ACCESS_TOKEN", "user-token-123")
    stub = StubA2AServer()  # serves at dr.test, advertises http://dr.test
    s = services({"dr": stub}, agents={"dr": {"url": "https://dr.test/a2a", "auth": "datarobot"}})
    gateway.script(delegate("dr"), ok("Done."))
    result = await run(s, str(uuid.uuid4()), "go")
    assert result.finished and stub.auth == ["Bearer user-token-123"]
    assert s.rpc.urls and all(u.startswith("https://dr.test/") for u in s.rpc.urls)


@pytest.mark.parametrize(
    ("url", "configured", "expected"),
    [
        ("https://b.test/a2a", "https://b.test/a2a/.well-known/agent-card.json", "https://b.test/a2a"),
        ("http://b.test/a2a", "https://b.test/x", "https://b.test/a2a"),
        ("http://b.test/a2a", "https://b.test:8443/x", "https://b.test:8443/a2a"),
        ("http://b.test:8080/a2a", "https://b.test/x", None),
        ("https://B.TEST:443/a2a", "https://b.test/x", "https://B.TEST:443/a2a"),
        ("https://b.test/a2a", "http://b.test/x", "https://b.test/a2a"),
        ("https://other.test/a2a", "https://b.test/x", None),
        ("http://localhost:8096/a2a", "http://localhost:8096/a2a", "http://localhost:8096/a2a"),
        ("http://localhost:8097/a2a", "http://localhost:8096/a2a", None),
        ("not a url", "https://b.test/x", None),
    ],
)
def test_same_origin(url, configured, expected):
    assert same_origin(url, configured) == expected


# ── two app instances in process: A delegates to B, B's approval surfaces in A ──
async def test_two_instances_in_process(gateway, fake, tmp_path, monkeypatch):
    # B's anonymous caller falls back to get_settings().default_user, which reads the environment.
    monkeypatch.setattr("backend.platform.identity.get_settings", lambda: fake_settings())
    b_plugins = [A2APlugin()]
    # public_card: no gateway in between, so A has no identity at B.
    b_settings = fake_settings(b_plugins, **FAST, static_dir=str(tmp_path), a2a={"public_card": True})
    b_app = create_app(b_settings, b_plugins)
    plugin = A2APlugin(card_transport=sync_hosts({"b.test": b_app}), rpc_transport=Hosts({"b.test": b_app}))
    a2a = {"agents": {"b": {"url": "http://b.test/a2a"}}}
    a = build_services(fake_settings([plugin], **FAST, agent_profile="bare", a2a=a2a), [plugin])
    assert "send_message" not in str(a.runner.adapter.graph.get_graph().nodes)  # A can't send messages itself
    # One script for both: A delegates, B asks to send, (approval), B finishes, A finishes.
    gateway.script(
        delegate("b", text="Send ada@example.com a hi"),
        tool_call("send_message", {"to": "ada@example.com", "body": "hi"}, "call_send"),
        ok("Sent it."),
        ok("B says it is sent."),
    )
    thread = str(uuid.uuid4())
    first = await run(a, thread, "ask b to send ada a hi")
    (started,) = by_type(first, "SUBAGENT_STARTED")
    assert started.name == "b"
    (interrupt,) = first.interrupts()
    assert interrupt.reason == "tool_approval" and interrupt.metadata["a2a"]["agent"] == "b"
    assert interrupt.metadata["action"]["name"] == "send_message"
    remote_task = interrupt.metadata["a2a"]["task_id"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=b_app), base_url="http://b.test") as b:
        assert V10.state(V10.task((await get_task(b, V10, remote_task))["result"])) == "input-required"
        second = await run(
            a, thread, resume=[{"interruptId": interrupt.id, "status": "resolved", "payload": {"approved": True}}]
        )
        assert second.finished and task_result(second) == "Sent it." and main_text(second) == "B says it is sent."
        assert V10.state(V10.task((await get_task(b, V10, remote_task))["result"])) == "completed"
    await b_app.state.services.memory.aclose()


# ── cards from DataRobot's agent card registry ──
def registry_app(card: dict, seen: list):
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    fields = {"workloadIds": "workloadId", "externalIds": "externalId", "deploymentIds": "deploymentId"}

    async def agent_cards(request):
        params = dict(request.query_params)
        params.pop("limit")
        seen.append((params, request.headers.get("authorization")))
        ((param, ids),) = ((k, v) for k, v in params.items() if k in fields)
        return JSONResponse({"data": [{"agentCard": card, fields[param]: i} for i in ids.split(",")]})

    return Starlette(routes=[Route("/api/v2/agentCards/", agent_cards)])


def stub_card(stub: StubA2AServer) -> dict:
    transport = sync_hosts({"remote.test": stub.app("http://remote.test")})
    with httpx.Client(transport=transport) as client:
        return client.get("http://remote.test/a2a/.well-known/agent-card.json").json()


@pytest.mark.parametrize(
    ("registry", "error"),
    [
        ({"workload_id": "wl-1", "external_id": "x"}, "exactly one"),
        ({"workflow_id": "wl-1"}, "Extra inputs"),
        ({}, "exactly one"),
        ({"workload_id": ""}, "at least 1 character"),
        ("wl-1", "valid dictionary"),
    ],
)
def test_registry_entry_is_checked(registry, error):
    with pytest.raises(ValueError, match=error):
        specs({"name": "r", "registry": registry})
    with pytest.raises(ValueError, match="one of url, card_url or registry"):
        specs({"name": "r", "url": "http://r.test/a2a", "registry": {"workload_id": "wl-1"}})


def dr_registry(**settings):
    from plugins.a2a.registry import Registry, RegistrySettings

    return Registry(RegistrySettings("http://dr.test/api/v2/agentCards/", "app-tok", **settings))


@pytest.mark.parametrize(
    ("kind", "param"),
    [("workload_id", "workloadIds"), ("deployment_id", "deploymentIds"), ("external_id", "externalIds")],
)
async def test_registry_card_at_startup(kind, param):
    """The startup fetch uses the app token; the card's own URL is trusted."""
    from plugins.a2a.client import Pool, RemoteAgent, fetch_cards

    stub, seen = StubA2AServer(), []
    (spec,) = specs({"name": "remote", "registry": {kind: "wl-1"}})
    registry = dr_registry()
    transport = sync_hosts({"dr.test": registry_app(stub_card(stub), seen)})
    cards = fetch_cards([spec], timeout=5, transport=transport, registry=registry)
    assert cards["remote"] is not None and seen == [({param: "wl-1"}, "Bearer app-tok")]

    pool = Pool(timeout=5, transport=Hosts({"remote.test": stub.app("http://remote.test")}))
    remote = RemoteAgent(spec, cards["remote"], pool, registry=registry)
    await remote.ask("ping", context_id="c1", headers={"Authorization": "Bearer user-tok"})
    assert stub.auth == ["Bearer user-tok"] and len(seen) == 1  # the startup card is still fresh
    await pool.aclose()


STARTUP_AGENTS = {"direct": {"url": "http://remote.test/a2a"}, "listed": {"registry": {"workload_id": "wl-1"}}}


def test_startup_card_and_registry_fetches_retry_a_503_each_over_a_sync_transport_of_its_own(monkeypatch):
    """Through the plugin and the transports the fetches build: a Client closes its transport on exit, so a
    shared one would be closed under a slower fetch. The registry is at the app's DataRobot endpoint
    (``http://fake/api/v2``)."""
    stub, seen, built = StubA2AServer(description="From the card."), [], []
    apps = {"remote.test": stub.app("http://remote.test"), "fake": registry_app(stub_card(stub), seen)}
    flaky = {host: FailFirst(sync_transport(app)) for host, app in apps.items()}

    def transport(**_) -> httpx.BaseTransport:
        built.append(httpx.MockTransport(lambda r: flaky[r.url.host].handle_request(r)))
        return built[-1]

    monkeypatch.setenv("NO_PROXY", "*")  # no proxy routes: one transport per Client
    monkeypatch.setattr(httpx, "HTTPTransport", transport)
    agents = {**STARTUP_AGENTS, "other": STARTUP_AGENTS["direct"]}
    plugin = A2APlugin()
    subs = build_services(fake_settings([plugin], a2a={"agents": agents}), [plugin]).extensions.subagents
    assert {s["name"]: s["description"] for s in subs} == dict.fromkeys(agents, "From the card.")
    assert len(seen) == 1 and len(built) == 3 and [f.failed for f in flaky.values()] == [1, 1]


@pytest.mark.parametrize(("status", "headers"), [(503, {}), (429, {"Retry-After": "10"})], ids=["503", "429"])
def test_a_dead_hub_keeps_startup_and_the_fetch_threads_within_the_card_timeout(status, headers):
    """Retries stop once the card timeout has passed and wait no longer than it: startup waits no
    longer, and the fetch threads (which outlive the wait) end soon after, so the process can exit."""
    from backend.platform.resilience import RetryTransport
    from plugins.a2a.client import fetch_cards

    retry = partial(RetryTransport, retries=1000, backoff_base=0.01, backoff_max=0.01)
    before, started = set(threading.enumerate()), time.monotonic()
    cards = fetch_cards(
        agent_specs(Config.model_validate({"agents": STARTUP_AGENTS}).agents.values()),
        timeout=0.3,
        transport=httpx.MockTransport(lambda request: httpx.Response(status, headers=headers)),
        registry=dr_registry(),
        retry_transport=retry,
    )
    assert cards == {"direct": None, "listed": None} and time.monotonic() - started < 1.0
    for thread in set(threading.enumerate()) - before:
        thread.join(1.0)
        assert not thread.is_alive()


@pytest.mark.parametrize(("idp", "first"), [(False, "Bearer app-tok"), (True, "Bearer idp-tok")])
async def test_registry_card_on_first_use(idp, first):
    """Only the caller's IdP token (xaa_headers) goes to the registry; an exchanged token or any
    other auth never does."""
    from plugins.a2a.client import Pool, RemoteAgent

    stub, seen = StubA2AServer(), []
    (spec,) = specs({"name": "remote", "registry": {"external_id": "cat-1"}})
    spec = dataclasses.replace(spec, auth="xaa")
    hosts = Hosts({"dr.test": registry_app(stub_card(stub), seen), "remote.test": stub.app("http://remote.test")})
    pool = Pool(timeout=5, transport=hosts)
    remote = RemoteAgent(spec, None, pool, registry=dr_registry())
    await remote._a2a({"Authorization": "Bearer idp-tok"}, idp=idp)
    assert seen == [({"externalIds": "cat-1"}, first)]
    await pool.aclose()


async def test_registry_card_refetched_after_its_soft_ttl():
    from plugins.a2a.client import Pool, RemoteAgent

    stub, seen = StubA2AServer(), []
    (spec,) = specs({"name": "remote", "registry": {"workload_id": "wl-1"}})
    hosts = Hosts({"dr.test": registry_app(stub_card(stub), seen), "remote.test": stub.app("http://remote.test")})
    pool = Pool(timeout=5, transport=hosts)
    remote = RemoteAgent(spec, None, pool, registry=dr_registry(soft_ttl=0.0))
    await remote.ask("ping", context_id="c1")
    await remote.ask("ping", context_id="c1")
    assert len(seen) == 2
    hosts.transports["dr.test"] = httpx.MockTransport(lambda _: httpx.Response(503))  # registry down
    assert (await remote.ask("ping", context_id="c1")) is not None  # the old card, within the hard TTL
    await pool.aclose()


async def test_registry_needs_the_app_token():
    from plugins.a2a.client import Pool, RemoteAgent
    from plugins.a2a.registry import Registry, RegistryError, RegistrySettings

    (spec,) = specs({"name": "remote", "registry": {"workload_id": "wl-1"}})
    remote = RemoteAgent(spec, None, Pool(timeout=5), registry=Registry(RegistrySettings("http://dr.test/", None)))
    with pytest.raises(RegistryError, match="DATAROBOT_API_TOKEN"):
        await remote._a2a({})


def test_card_with_several_oauth_flows_keeps_client_credentials():
    """A v1 agent with server_auth and XAA lists two flows; the SDK parser takes one."""
    from plugins.a2a.client import parse_card

    token_url, auth_url = "https://idp.test/token", "https://idp.test/authorize"
    flows = {
        "authorizationCode": {"authorizationUrl": auth_url, "tokenUrl": token_url, "scopes": {}},
        "clientCredentials": {"tokenUrl": token_url, "scopes": {"a2a": "call"}},
        "implicit": None,
    }
    data = {
        "name": "remote",
        "description": "d",
        "url": "http://remote.test/a2a",
        "protocolVersion": "0.3.0",
        "version": "1",
        "capabilities": {},
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
        "skills": [],
        "securitySchemes": {"oauth2": {"type": "oauth2", "flows": flows}},
    }
    card = parse_card(data)
    oauth = card.security_schemes["oauth2"].oauth2_security_scheme.flows
    assert oauth.HasField("client_credentials") and not oauth.HasField("authorization_code")
    assert "authorizationCode" in data["securitySchemes"]["oauth2"]["flows"]  # the input is not changed


@pytest.mark.parametrize(
    ("exc", "text"),
    [
        (
            httpx.HTTPStatusError(
                "body with tok-123",
                request=httpx.Request("GET", "https://r.test/a2a/?t=tok-123"),
                response=httpx.Response(502),
            ),
            "HTTPStatusError: HTTP 502 from r.test/a2a/",
        ),
        (httpx.ReadTimeout("tok-123"), "ReadTimeout: the request timed out"),
        (TimeoutError("tok-123"), "TimeoutError: the request timed out"),
        (httpx.ConnectError("tok-123"), "ConnectError: network error"),
        (
            LookupError("no card in the agent card registry for wl-1"),
            "LookupError: no card in the agent card registry for wl-1",
        ),
        (RuntimeError("Okta said: invalid assertion tok-123"), "RuntimeError: the call failed"),
    ],
)
def test_error_text_never_echoes_the_raw_message(exc, text):
    from plugins.a2a.subagent import error_text

    assert error_text(exc) == text


def test_a2a_specs_from_auth():
    github = CredentialSpec("token", "github")
    agents = agent_specs(
        Agent.model_validate(a)
        for a in [
            {"name": "open", "url": "http://a.test"},
            {"name": "gh", "url": "http://b.test", "auth": {"kind": "token", "provider": "github"}},
            {"name": "dr", "url": "http://c.test", "auth": "datarobot"},
        ]
    )
    assert credential_specs(agents, app_token=True) == {"A2A agent 'gh'": github}
    assert credential_specs(agents, app_token=False) == {"A2A agent 'gh'": github, "A2A agent 'dr'": DR_TOKEN}
