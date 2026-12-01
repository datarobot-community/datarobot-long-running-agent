"""gen_ai.client.* histograms with explicit buckets, next to the unchanged agent.* metrics."""

from __future__ import annotations

import uuid

from backend.platform.telemetry import SECONDS_BUCKETS, TOKEN_BUCKETS
from tests.conftest import fake_settings
from tests.fakes.genai import (
    INPUT_TOKENS,
    MODEL,
    OUTPUT_TOKENS,
    ScriptedChatModel,
    answer,
    collect,
    make_runner,
    run_input,
    tool_call,
)


def collected(reader) -> dict[str, object]:
    data = reader.get_metrics_data()
    return {m.name: m for rm in data.resource_metrics for sm in rm.scope_metrics for m in sm.metrics}


async def test_genai_and_agent_metrics(monkeypatch, memory, metric_reader):
    model = ScriptedChatModel(script=[tool_call("get_current_time", {"timezone": "UTC"}, "c1"), answer("It is now.")])
    runner = make_runner(monkeypatch, memory, fake_settings(), model)
    await collect(runner, run_input(str(uuid.uuid4()), "time?"))
    got = collected(metric_reader)

    usage = got["gen_ai.client.token.usage"].data.data_points
    base = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "anthropic", "gen_ai.request.model": MODEL}
    by_type = {p.attributes["gen_ai.token.type"]: p for p in usage}
    assert set(by_type) == {"input", "output"}
    for kind, point in by_type.items():
        # Low-cardinality attributes only: no conversation or thread id.
        assert dict(point.attributes) == {**base, "gen_ai.token.type": kind}
        assert tuple(point.explicit_bounds) == TOKEN_BUCKETS
        assert point.count == 2
    assert by_type["input"].sum == 2 * INPUT_TOKENS and by_type["output"].sum == 2 * OUTPUT_TOKENS

    (duration,) = got["gen_ai.client.operation.duration"].data.data_points
    assert dict(duration.attributes) == base
    assert tuple(duration.explicit_bounds) == SECONDS_BUCKETS and duration.count == 2

    # The existing run metrics are still recorded, with seconds buckets.
    assert got["agent.runs.started"].data.data_points[0].value == 1
    assert got["agent.runs.succeeded"].data.data_points[0].value == 1
    assert "agent.runs.failed" not in got
    for name in ("agent.run.duration", "agent.run.ttft"):
        (point,) = got[name].data.data_points
        assert tuple(point.explicit_bounds) == SECONDS_BUCKETS and point.count == 1


async def test_failed_model_call_duration_has_error_type(monkeypatch, memory, metric_reader):
    model = ScriptedChatModel(script=[RuntimeError("boom")])
    runner = make_runner(monkeypatch, memory, fake_settings(), model)
    await collect(runner, run_input(str(uuid.uuid4()), "hi"))
    got = collected(metric_reader)
    (duration,) = got["gen_ai.client.operation.duration"].data.data_points
    assert duration.attributes["error.type"] == "RuntimeError"
    assert "gen_ai.client.token.usage" not in got
    (failed,) = got["agent.runs.failed"].data.data_points
    assert dict(failed.attributes) == {"error.type": "run_error"} and failed.value == 1


async def test_delegating_run_counts_subagent_tokens(monkeypatch, memory, metric_reader, spans):
    model = ScriptedChatModel(
        script=[
            tool_call("task", {"description": "Say hi", "subagent_type": "general-purpose"}, "call_task"),
            answer("hi"),  # the general-purpose subagent's model call
            answer("Done."),
        ]
    )
    runner = make_runner(monkeypatch, memory, fake_settings(), model)
    await collect(runner, run_input(str(uuid.uuid4()), "Delegate a greeting."))
    chats = [s for s in spans.get_finished_spans() if s.name.startswith("chat ")]
    assert len(chats) == model.calls == 3

    usage = collected(metric_reader)["gen_ai.client.token.usage"].data.data_points
    by_type = {p.attributes["gen_ai.token.type"]: p for p in usage}
    assert by_type["input"].count == by_type["output"].count == len(chats)
    assert by_type["input"].sum == 3 * INPUT_TOKENS and by_type["output"].sum == 3 * OUTPUT_TOKENS
