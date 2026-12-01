"""The run limits plugin end to end: AgentRunner.run with the fake Gateway and Memory Service.

Each fake model response reports 8 tokens (tests/fakes/gateway.py)."""

from __future__ import annotations

from backend.platform.threads import thread_key
from plugins.run_limits import Limits, RunLimitsPlugin
from plugins.run_limits import middleware as run_limits_middleware
from tests.fakes.gateway import ok, tool_call
from tests.fakes.runner_rig import CALLER, Rig, run

TIME = ("get_current_time", {"timezone": "UTC"})
SEND = ("send_message", {"to": "ada@example.com", "body": "hi"})
APPROVE = {"status": "resolved", "payload": {"approved": True}}


def services(rig: Rig, **limits):
    return rig.services((RunLimitsPlugin(Limits(**limits)),))


async def counters(services, thread: str) -> dict:
    config = {"configurable": {"thread_id": thread_key(CALLER.scope, thread)}}
    return (await services.runner.adapter.graph.aget_state(config)).values["run_limits"]


def stop(result) -> str:
    """The last assistant message's text; empty if the last message isn't the assistant's."""
    snapshot = [e for e in result.events if e.type.value == "MESSAGES_SNAPSHOT"][-1]
    last = snapshot.messages[-1]
    content = last.content if last.role == "assistant" else ""
    assert isinstance(content, str)
    return content


class Clock:
    """``time.monotonic`` for the middleware: one second per reading."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        self.now += 1.0
        return self.now


async def test_model_call_ceiling_stops_the_run_with_a_reply(rig, caplog):
    s = services(rig, model_calls=2)
    rig.gateway.script(tool_call(*TIME), tool_call(*TIME, call_id="call_2"), ok("never"))
    result = await run(s, "t1", "What time is it, twice?")
    assert result.finished and not result.failed
    assert len(rig.gateway.requests) == 2
    assert stop(result) == "Stopped: this run reached its model-call limit (2). Say *continue* to carry on."
    assert "model_calls limit" in caplog.text
    assert (await counters(s, "t1"))["model_calls"] == 2
    history = await s.threads.history(CALLER.scope, "t1")
    assert "model-call limit" in str(history)


async def test_token_ceiling(rig):
    s = services(rig, tokens=10)
    rig.gateway.script(tool_call(*TIME), tool_call(*TIME, call_id="call_2"), ok("never"))
    result = await run(s, "t1", "Time?")
    assert len(rig.gateway.requests) == 2 and "token limit (10)" in stop(result)
    assert (await counters(s, "t1"))["tokens"] == 16


async def test_tool_call_ceiling(rig):
    s = services(rig, tool_calls=1)
    rig.gateway.script(tool_call(*TIME), ok("never"))
    result = await run(s, "t1", "Time?")
    assert len(rig.gateway.requests) == 1 and "tool-call limit (1)" in stop(result)


async def test_the_next_message_is_a_new_run_with_a_fresh_budget(rig):
    s = services(rig, model_calls=1)
    rig.gateway.script(tool_call(*TIME), ok("It is noon."))
    assert "model-call limit" in stop(await run(s, "t1", "Time?"))
    resumed = await run(s, "t1", "continue")
    assert resumed.finished and stop(resumed) == "It is noon."
    assert (await counters(s, "t1"))["model_calls"] == 1


async def test_the_budget_survives_an_approval_pause_on_another_replica(rig):
    """BUD-4: two model calls before the pause, one after it on a fresh replica, then the
    ceiling of three stops the run. A count that reset on resume would let it go on."""
    a = services(rig, model_calls=3)
    rig.gateway.script(tool_call(*TIME), tool_call(*SEND, call_id="call_2"))
    (interrupt,) = (await run(a, "t1", "Send Ada the time")).interrupts()
    assert (await counters(a, "t1"))["model_calls"] == 2

    b = services(rig, model_calls=3)
    rig.gateway.script(tool_call(*TIME, call_id="call_3"), ok("never"))
    resumed = await run(b, "t1", resume=[{"interruptId": interrupt.id, **APPROVE}])
    assert resumed.finished and not resumed.failed
    assert len(rig.gateway.requests) == 3 and "model-call limit (3)" in stop(resumed)


async def test_active_time_ceiling_and_time_parked_for_a_human_does_not_count(rig, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(run_limits_middleware, "time", clock)
    s = services(rig, minutes=0.1)  # 6 s; each boundary reads the clock once, so 1 s apart

    rig.gateway.script(tool_call(*SEND))
    (interrupt,) = (await run(s, "t1", "Send Ada a note")).interrupts()
    before = (await counters(s, "t1"))["active_s"]
    assert 0 < before < 6
    clock.now += 3600  # an hour waiting for the approval
    rig.gateway.script(ok("Sent."))
    resumed = await run(s, "t1", resume=[{"interruptId": interrupt.id, **APPROVE}])
    assert stop(resumed) == "Sent."
    assert (await counters(s, "t1"))["active_s"] < 6

    rig.gateway.script(*[tool_call(*TIME, call_id=f"call_{i}") for i in range(20)])
    stopped = await run(s, "t2", "Keep checking the time")
    assert "time limit (0.1 minutes)" in stop(stopped)
    assert (await counters(s, "t2"))["active_s"] >= 6


async def test_plugin_off_changes_nothing(rig):
    s = rig.services(())
    rig.gateway.script(tool_call(*TIME), ok("Noon."))
    result = await run(s, "t1", "Time?")
    assert stop(result) == "Noon."
    config = {"configurable": {"thread_id": thread_key(CALLER.scope, "t1")}}
    assert "run_limits" not in (await s.runner.adapter.graph.aget_state(config)).values


def stopped_counts(reader) -> dict[tuple[str, str], int]:
    data = reader.get_metrics_data()
    return {
        (p.attributes["reason"], p.attributes["limit"]): p.value
        for rm in (data.resource_metrics if data else [])
        for sm in rm.scope_metrics
        for m in sm.metrics
        if m.name == "agent.runs.stopped"
        for p in m.data.data_points
    }


async def test_a_limit_stop_counts_in_agent_runs_stopped(rig, metric_reader):
    s = services(rig, model_calls=1)
    rig.gateway.script(tool_call(*TIME), ok("never"))
    await run(s, "t1", "Time?")
    assert stopped_counts(metric_reader) == {("run_limit", "model_calls"): 1}


async def test_a_subagent_stopped_at_a_limit_counts_once(rig, metric_reader):
    s = services(rig, model_calls=3)
    task = tool_call("task", {"description": "Find the time", "subagent_type": "general-purpose"}, "call_task")
    rig.gateway.script(task, tool_call(*TIME, call_id="sub_1"), tool_call(*TIME, call_id="sub_2"), ok("never"))
    await run(s, "t1", "What time is it?")
    assert stopped_counts(metric_reader) == {("run_limit", "model_calls"): 1}


async def test_plugin_off_counts_no_stop(rig, metric_reader):
    s = rig.services(())
    rig.gateway.script(tool_call(*TIME), ok("Noon."))
    await run(s, "t1", "Time?")
    assert stopped_counts(metric_reader) == {}
