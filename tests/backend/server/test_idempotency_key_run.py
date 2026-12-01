"""The idempotency key a tool reads from its run context, end to end through ``AgentRunner.run``
(fake Gateway + Memory Service, no plugins): a tool body that runs again on a resume, on a cold
replica, gets the same key both times."""

from __future__ import annotations

import pytest
from langchain.tools import ToolRuntime
from langchain_core.tools import tool
from langgraph.types import interrupt

import backend.graph
from backend.loader import Profile
from backend.platform.identity import Caller
from backend.server.context import RunContext
from tests.fakes.gateway import FakeGateway, ok, tool_call
from tests.fakes.runner_rig import CALLER, Rig, install, run

keys: list[str] = []


@tool
def charge(amount: int, runtime: ToolRuntime[RunContext]) -> str:
    """Charge the card once the user confirms."""
    keys.append(runtime.context.idempotency_key(runtime.tool_call_id))
    interrupt({"reason": "confirm", "tool_call_id": runtime.tool_call_id, "message": f"Charge {amount}?"})
    return f"charged {amount}"


@pytest.fixture
async def rig(fake, monkeypatch):
    keys.clear()
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    backend.graph.get_profile.cache_clear()
    monkeypatch.setitem(backend.graph.PROFILES, "key-test", lambda: Profile("You charge cards.", tools=[charge]))
    rig = Rig(gateway, fake, {"agent_profile": "key-test"})
    yield rig
    await rig.aclose()
    backend.graph.get_profile.cache_clear()


async def go(services, thread, text=None, *, answers=None, interrupts=()):
    resume = None
    if answers is not None:
        resume = [{"interruptId": i.id, "status": "resolved", "payload": answers} for i in interrupts]
    result = await run(services, thread, text, resume=resume)
    assert result.finished, (result.types(), result.error)
    return result


async def test_a_resumed_tool_body_gets_the_same_key(rig):
    rig.gateway.script(tool_call("charge", {"amount": 5}, "call_1"))
    first = await go(rig.services(), "t1", "charge 5")
    (confirm,) = first.interrupts()
    assert confirm.reason == "confirm"
    rig.gateway.script(ok("Charged."))
    # A cold replica resumes it: a new request, a new run, the body from the top.
    second = await go(rig.services(), "t1", answers={"yes": True}, interrupts=first.interrupts())
    assert second.interrupts() == [] and second.text() == "Charged."
    assert len(keys) == 2 and keys[0] == keys[1]


# ── the key alone ──


def context(scope: str = CALLER.scope, thread: str = "t1") -> RunContext:
    return RunContext(caller=Caller("u", scope), thread_id=thread)


def test_key_is_stable_and_specific():
    key = context().idempotency_key("call_1")
    # Pinned: a downstream system dedupes on these bytes across deploys.
    assert key == context().idempotency_key("call_1") == "a5ead85089a24600b77769b33abaddff"
    others = {
        context(scope="user:v").idempotency_key("call_1"),
        context(thread="t2").idempotency_key("call_1"),
        context().idempotency_key("call_2"),
    }
    assert len({key, *others}) == 4


def test_key_needs_a_tool_call_id():
    with pytest.raises(ValueError, match="tool call id"):
        context().idempotency_key(None)
