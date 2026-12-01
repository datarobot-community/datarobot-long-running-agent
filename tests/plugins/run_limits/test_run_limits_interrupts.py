"""HIT-5: the run limits plugin's interrupt cap. Each resume after a pause for a human counts
once; at the cap the run stops at its next model call, so the tools approved in the last
pause still run but no further pause can be raised."""

from __future__ import annotations

from tests.fakes.gateway import ok, tool_call
from tests.fakes.runner_rig import run
from tests.plugins.run_limits.test_run_limits_run import APPROVE, SEND, counters, services, stop


def resume(interrupt) -> list[dict]:
    return [{"interruptId": interrupt.id, **APPROVE}]


async def test_the_interrupt_cap_stops_the_run_after_its_last_pause(rig):
    """Two pauses with a cap of two, each resumed on a fresh replica: the second approval's
    send still runs, then the run stops instead of asking a third time."""
    a = services(rig, interrupts=2)
    rig.gateway.script(tool_call(*SEND))
    (first,) = (await run(a, "t1", "Send Ada three notes")).interrupts()
    assert (await counters(a, "t1"))["interrupts"] == 0

    b = services(rig, interrupts=2)
    rig.gateway.script(tool_call(*SEND, call_id="call_2"))
    (second,) = (await run(b, "t1", resume=resume(first))).interrupts()
    assert (await counters(b, "t1"))["interrupts"] == 1

    c = services(rig, interrupts=2)
    stopped = await run(c, "t1", resume=resume(second))
    assert stopped.finished and not stopped.failed and not stopped.interrupts()
    assert stop(stopped) == "Stopped: this run reached its interrupt limit (2). Say *continue* to carry on."
    assert len(rig.gateway.requests) == 2  # no model call after the second resume
    assert (await counters(c, "t1"))["interrupts"] == 2
    results = [e.tool_call_id for e in stopped.events if e.type.value == "TOOL_CALL_RESULT"]
    assert results == ["call_2"]  # the send approved in the last pause still ran


async def test_a_run_under_the_cap_finishes_and_the_next_run_starts_at_zero(rig):
    s = services(rig, interrupts=2)
    rig.gateway.script(tool_call(*SEND))
    (interrupt,) = (await run(s, "t1", "Send Ada a note")).interrupts()
    rig.gateway.script(ok("Sent."))
    assert stop(await run(s, "t1", resume=resume(interrupt))) == "Sent."
    assert (await counters(s, "t1"))["interrupts"] == 1

    rig.gateway.script(ok("Hi."))
    assert stop(await run(s, "t1", "Thanks")) == "Hi."
    assert (await counters(s, "t1"))["interrupts"] == 0
