"""The run limits plugin's delegation caps (DEL-5, GOV-3): fan-out per model turn, and one
level of subagent depth. Each fake model response reports 8 tokens."""

from __future__ import annotations

from deepagents.backends import StateBackend
from deepagents.middleware.subagents import SubAgentMiddleware
from langchain.agents import create_agent

from backend.extensions import hookimpl
from backend.graph import build_model
from plugins.run_limits import Limits, RunLimitsPlugin
from tests.fakes.gateway import ok, tool_call, tool_calls
from tests.fakes.runner_rig import run
from tests.plugins.run_limits.test_run_limits_run import counters, services
from tests.plugins.run_limits.test_run_limits_subagents import GP, final, messages

INNER = {"description": "Find the time", "subagent_type": "inner"}


def results(msgs: list) -> dict[str, str]:
    return {m.tool_call_id: m.content for m in msgs if getattr(m, "tool_call_id", None)}


async def test_task_calls_past_the_fan_out_limit_are_refused(rig, caplog):
    s = services(rig, parallel_subagents=2)
    calls = [("task", GP, f"call_{c}") for c in "abc"]
    rig.gateway.script(tool_calls(*calls), ok("Noon"), ok("Noon"), ok("Two said noon"))
    result = await run(s, "t1", "Ask three times")
    assert result.finished and not result.failed
    assert len(rig.gateway.requests) == 4  # two subagents ran, the third never started
    got = results(await messages(s, "t1"))
    assert got["call_a"] == got["call_b"] == "Noon"
    assert got["call_c"].startswith("Not run: this run allows 2 subagents per turn")
    assert "refusing a task call past the fan-out limit (3 of 2)" in caplog.text
    assert await final(s, "t1") == "Two said noon"  # a refusal doesn't stop the run
    assert (await counters(s, "t1"))["model_calls"] == 4


async def test_other_tool_calls_dont_count_toward_fan_out(rig):
    s = services(rig, parallel_subagents=1)
    time_call = ("get_current_time", {"timezone": "UTC"}, "call_t")
    rig.gateway.script(tool_calls(time_call, ("task", GP, "call_a")), ok("Noon"), ok("Done"))
    await run(s, "t1", "Time, and ask once")
    got = results(await messages(s, "t1"))
    assert got["call_a"] == "Noon" and not got["call_t"].startswith("Not run")


class Delegator:
    """A CompiledSubAgent that brings its own SubAgentMiddleware: the one way past depth 1."""

    name = "delegator"

    @hookimpl
    def agent_subagents(self, context):
        model = build_model(context.settings)
        inner = {
            "name": "inner",
            "description": "Finds the time.",
            "system_prompt": "Be brief.",
            "model": model,
            "tools": [],
        }
        runnable = create_agent(model, middleware=[SubAgentMiddleware(backend=StateBackend, subagents=[inner])])
        return [{"name": "delegator", "description": "Delegates.", "runnable": runnable}]


async def test_a_subagent_that_delegates_is_stopped(rig, caplog):
    s = rig.services((RunLimitsPlugin(Limits()), Delegator()))
    outer = tool_call("task", {"description": "Find the time", "subagent_type": "delegator"}, "call_task")
    rig.gateway.script(outer, tool_call("task", INNER, "call_inner"), ok("never"), ok("I'll do it myself"))
    result = await run(s, "t1", "What time is it?")
    assert result.finished and not result.failed
    # main, the delegator's task call, then the main agent's answer: the inner model never ran
    assert len(rig.gateway.requests) == 3
    got = results(await messages(s, "t1"))
    assert got["call_task"].startswith("Subagent stopped: it tried to delegate to another subagent")
    assert "tried to delegate (depth limit 1)" in caplog.text
    assert await final(s, "t1") == "never"  # the run carries on: the main agent answers
    assert (await counters(s, "t1"))["model_calls"] == 3


async def test_with_the_plugin_off_a_subagent_may_delegate(rig):
    s = rig.services((Delegator(),))
    outer = tool_call("task", {"description": "Find the time", "subagent_type": "delegator"}, "call_task")
    rig.gateway.script(outer, tool_call("task", INNER, "call_inner"), ok("Noon"), ok("Noon"), ok("It is noon"))
    await run(s, "t1", "What time is it?")
    assert len(rig.gateway.requests) == 5 and await final(s, "t1") == "It is noon"
