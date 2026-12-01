"""A main-agent approval gate is a floor for subagents, end to end through ``AgentRunner.run``
(fake Gateway + Memory Service): a subagent's call to a main-gated tool pauses for approval
with the main agent's entry, even when the subagent sets its own ``interrupt_on`` or the tool
is in ``SUBAGENT_ONLY_TOOLS``; rejecting it means the tool body never runs."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.tools import tool

import backend.graph
from backend.loader import Profile
from tests.fakes.gateway import FakeGateway, ok, tool_call
from tests.fakes.runner_rig import Rig, install, run

MAIN_ENTRY = {"allowed_decisions": ["approve", "reject"]}
TASK = {"description": "Deploy x", "subagent_type": "helper"}

ran: list[str] = []
noted: list[str] = []


@tool
def deploy(target: str) -> str:
    """Deploy the target."""
    ran.append(target)
    return f"deployed {target}"


@tool
def note(text: str) -> str:
    """Write a note."""
    noted.append(text)
    return "noted"


def helper(**extra: Any) -> dict[str, Any]:
    return {"name": "helper", "description": "Deploys things.", "system_prompt": "You deploy.", **extra}


@pytest.fixture
async def rig(fake, monkeypatch):
    ran.clear()
    noted.clear()
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    backend.graph.get_profile.cache_clear()
    rig = Rig(gateway, fake, {"agent_profile": "gated-sub"})

    def use(profile: Profile) -> None:
        monkeypatch.setitem(backend.graph.PROFILES, "gated-sub", lambda: profile)

    rig.use = use
    yield rig
    await rig.aclose()
    backend.graph.get_profile.cache_clear()


async def go(services, thread, text=None, *, approved=None, interrupts=()):
    resume = None
    if approved is not None:
        resume = [{"interruptId": i.id, "status": "resolved", "payload": {"approved": approved}} for i in interrupts]
    result = await run(services, thread, text, resume=resume)
    assert result.finished, (result.types(), result.error)
    return result


def assert_approval(interrupt, name: str, args: dict[str, Any], allowed: list[str] | None = None) -> None:
    """What the approval card shows: the exact call and, when given, the allowed decisions."""
    assert interrupt.reason == "tool_approval"
    assert interrupt.metadata["action"] == {"name": name, "args": args}
    if allowed is not None:
        assert interrupt.metadata["allowed_decisions"] == allowed


async def test_subagent_own_interrupt_on_still_pauses_main_gated_tool(rig):
    rig.use(
        Profile(
            "Main.",
            tools=[deploy, note],
            interrupt_on={"deploy": MAIN_ENTRY},
            subagents=[helper(tools=["deploy", "note"], interrupt_on={"note": True})],
        )
    )
    s = rig.services()
    rig.gateway.script(tool_call("task", TASK, "c_task"), tool_call("deploy", {"target": "x"}, "c_dep"))
    first = await go(s, "t1", "deploy x")
    (interrupt,) = first.interrupts()
    assert_approval(interrupt, "deploy", {"target": "x"}, MAIN_ENTRY["allowed_decisions"])
    assert ran == []

    # Reject: the subagent goes on and calls `note`, which its own extra gate pauses.
    rig.gateway.script(tool_call("note", {"text": "skipped"}, "c_note"))
    second = await go(s, "t1", approved=False, interrupts=first.interrupts())
    (interrupt,) = second.interrupts()
    assert_approval(interrupt, "note", {"text": "skipped"})
    assert ran == [] and noted == []

    rig.gateway.script(ok("Not deployed."), ok("Done."))
    third = await go(s, "t1", approved=True, interrupts=second.interrupts())
    assert third.interrupts() == []
    assert third.text().endswith("Done.")
    assert ran == []  # the rejected tool body never ran
    assert noted == ["skipped"]


@pytest.mark.parametrize("own", [{}, None], ids=["own-empty", "inherits"])
async def test_subagent_only_tool_gated_in_main_pauses_in_subagent(rig, own):
    extra = {} if own is None else {"interrupt_on": own}
    rig.use(
        Profile(
            "Main.",
            tools=[deploy],
            interrupt_on={"deploy": MAIN_ENTRY},
            subagents=[helper(tools=["deploy"], **extra)],
            subagent_only_tools=frozenset({"deploy"}),
        )
    )
    s = rig.services()
    rig.gateway.script(tool_call("task", TASK, "c_task"), tool_call("deploy", {"target": "x"}, "c_dep"))
    first = await go(s, "t1", "deploy x")
    (interrupt,) = first.interrupts()
    assert_approval(interrupt, "deploy", {"target": "x"}, MAIN_ENTRY["allowed_decisions"])
    assert ran == []

    # Approving runs it: the gate pauses the tool, it doesn't just block it.
    rig.gateway.script(ok("Deployed."), ok("Done."))
    second = await go(s, "t1", approved=True, interrupts=first.interrupts())
    assert second.interrupts() == []
    assert ran == ["x"]
    assert second.text().endswith("Done.")
