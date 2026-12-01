"""The run limits plugin inside subagents: their spend counts toward the run, and a ceiling
reached inside one aborts it. Each fake model response reports 8 tokens."""

from __future__ import annotations

from backend.extensions import hookimpl
from backend.platform.threads import thread_key
from plugins.run_limits import Limits, RunLimitsPlugin
from tests.fakes.gateway import ok, tool_call, tool_calls
from tests.fakes.runner_rig import CALLER, run
from tests.plugins.run_limits.test_run_limits_run import APPROVE, SEND, TIME, counters, services

GP = {"description": "Find the time", "subagent_type": "general-purpose"}
TASK = tool_call("task", GP, "call_task")


async def messages(services, thread: str) -> list:
    """The main agent's messages (the AG-UI snapshot also carries the subagent's)."""
    config = {"configurable": {"thread_id": thread_key(CALLER.scope, thread)}}
    return (await services.runner.adapter.graph.aget_state(config)).values["messages"]


async def final(services, thread: str) -> str:
    return (await messages(services, thread))[-1].content


async def task_result(services, thread: str) -> str:
    return next(m.content for m in await messages(services, thread) if getattr(m, "tool_call_id", None) == "call_task")


async def test_subagent_spend_counts_toward_the_run(rig):
    s = services(rig)
    rig.gateway.script(TASK, tool_call(*TIME, call_id="sub_1"), ok("It is noon"), ok("Noon"))
    await run(s, "t1", "What time is it?")
    assert await final(s, "t1") == "Noon"
    # main: the task call and the answer; subagent: a tool call and its answer
    used = await counters(s, "t1")
    assert (used["model_calls"], used["tokens"], used["tool_calls"]) == (4, 32, 2)


async def test_a_ceiling_reached_inside_a_subagent_aborts_it_and_stops_the_run(rig, caplog):
    s = services(rig, model_calls=3)
    rig.gateway.script(
        TASK,
        tool_call(*TIME, call_id="sub_1"),
        tool_call(*TIME, call_id="sub_2"),
        ok("never"),
        ok("never"),
    )
    result = await run(s, "t1", "What time is it?")
    assert result.finished and not result.failed
    assert len(rig.gateway.requests) == 3  # the subagent's third model call never ran
    assert await task_result(s, "t1") == "Subagent stopped: this run reached its model-call limit (3)."
    assert "stopping a subagent at the run's model_calls limit" in caplog.text
    assert "model-call limit (3)" in await final(s, "t1")  # and the main agent stopped too
    assert (await counters(s, "t1"))["model_calls"] == 3


async def test_a_token_ceiling_inside_a_subagent(rig):
    s = services(rig, tokens=16)
    rig.gateway.script(TASK, tool_call(*TIME, call_id="sub_1"), ok("never"), ok("never"))
    await run(s, "t1", "What time is it?")
    assert len(rig.gateway.requests) == 2 and "token limit (16)" in await task_result(s, "t1")
    assert (await counters(s, "t1"))["tokens"] == 16


async def test_parallel_subagents_each_add_their_spend(rig):
    s = services(rig)
    rig.gateway.script(
        tool_calls(("task", GP, "call_a"), ("task", GP, "call_b")),
        ok("Noon"),
        ok("Noon"),
        ok("Both say noon"),
    )
    await run(s, "t1", "Ask twice")
    assert await final(s, "t1") == "Both say noon"
    assert (await counters(s, "t1"))["model_calls"] == 4


class Forker:
    name = "forker"

    @hookimpl
    def agent_subagents(self):
        return [{"name": "forker", "description": "Forks.", "system_prompt": "Also do this.", "mode": "fork"}]


async def test_a_forked_subagent_is_counted_once(rig):
    s = rig.services((RunLimitsPlugin(Limits()), Forker()))
    fork = tool_call("task", {"description": "Find the time", "subagent_type": "forker"}, "call_task")
    rig.gateway.script(fork, ok("It is noon"), ok("Noon"))
    await run(s, "t1", "What time is it?")
    assert await final(s, "t1") == "Noon" and len(rig.gateway.requests) == 3
    assert (await counters(s, "t1"))["model_calls"] == 3


async def test_subagent_spend_carries_across_an_approval_pause(rig):
    """BUD-4 with a subagent: its spend before the pause still counts after the resume."""
    a = services(rig, model_calls=4)
    rig.gateway.script(TASK, ok("It is noon"), tool_call(*SEND, call_id="call_2"))
    (interrupt,) = (await run(a, "t1", "Find the time, then send it to Ada")).interrupts()
    assert (await counters(a, "t1"))["model_calls"] == 3

    b = services(rig, model_calls=4)
    rig.gateway.script(tool_call(*TIME, call_id="call_3"), ok("never"))
    await run(b, "t1", resume=[{"interruptId": interrupt.id, **APPROVE}])
    assert len(rig.gateway.requests) == 4 and "model-call limit (4)" in await final(b, "t1")
