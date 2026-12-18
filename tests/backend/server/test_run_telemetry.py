"""A run that pauses and resumes, in telemetry (docs/reference/telemetry.md): each segment is its own
trace, a resume links to the first segment, and parks and resumes are counted by
interrupt reason with the time parked."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from opentelemetry.trace import StatusCode

from backend.platform import tracing
from core.storage import RunBusy
from tests.fakes.gateway import FakeGateway, ok, tool_call
from tests.fakes.runner_rig import CALLER, Rig, install, run

SEND = ("send_message", {"to": "ada@example.com", "body": "green"})
APPROVE = {"status": "resolved", "payload": {"approved": True}}


@pytest.fixture
async def rig(fake, monkeypatch):
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    rig = Rig(gateway, fake, {"agent_profile": "default"})
    yield rig
    await rig.aclose()


def segments(spans) -> list:
    """The finished ``invoke_agent`` spans, in the order they ended."""
    return [
        s for s in spans.get_finished_spans() if s.attributes.get(tracing.OPERATION_NAME) == tracing.OP_INVOKE_AGENT
    ]


def traceparent(span) -> str:
    c = span.context
    return f"00-{c.trace_id:032x}-{c.span_id:016x}-{c.trace_flags:02x}"


def record(fake) -> dict:
    [session] = fake.live("//da-thread/")
    return session.metadata


def collect(reader) -> dict[str, list]:
    """Data points by metric name since the last collect (the reader is DELTA)."""
    data = reader.get_metrics_data()
    found: dict[str, list] = {}
    for rm in data.resource_metrics if data else []:
        for sm in rm.scope_metrics:
            for m in sm.metrics:
                found.setdefault(m.name, []).extend(m.data.data_points)
    return found


async def resume(services, interrupt) -> object:
    return await run(services, "t1", resume=[{"interruptId": interrupt.id, **APPROVE}])


async def test_resumed_run_links_back_to_the_first_segment(rig, spans):
    rig.gateway.script(tool_call(*SEND), tool_call(*SEND, call_id="call_2"), ok("Sent twice."))
    paused = await run(rig.services(), "t1", "Tell Ada the build is green, twice")
    [interrupt] = paused.interrupts()
    assert interrupt.reason == "tool_approval"
    # Each resume on a fresh replica: the origin travels in the run record, not in process.
    again = await resume(rig.services(), interrupt)
    [interrupt] = again.interrupts()
    done = await resume(rig.services(), interrupt)
    assert done.finished

    first, second, third = segments(spans)
    assert first.attributes[tracing.RUN_PARKED] == ("tool_approval",)
    assert not first.links and tracing.RUN_RESUMED not in first.attributes
    for segment in (second, third):  # both link to the first segment, not to the one before
        [link] = segment.links
        assert (link.context.trace_id, link.context.span_id) == (first.context.trace_id, first.context.span_id)
        assert link.attributes[tracing.RUN_LINK] == "resume"
        assert segment.context.trace_id != first.context.trace_id  # its own trace
        assert segment.attributes[tracing.RUN_RESUMED] is True
        assert segment.attributes[tracing.RUN_PARKED_SECONDS] >= 0
    assert second.attributes[tracing.RUN_PARKED] == ("tool_approval",)
    assert tracing.RUN_PARKED not in third.attributes
    assert record(rig.fake)["trace_origin"] == traceparent(first)


async def test_a_new_message_after_completion_starts_a_new_origin(rig, spans):
    services = rig.services()
    rig.gateway.script(ok("Hi."), ok("Hi again."))
    await run(services, "t1", "hello")
    await run(services, "t1", "hello again")
    first, second = segments(spans)
    assert not second.links and tracing.RUN_RESUMED not in second.attributes
    assert record(rig.fake)["trace_origin"] == traceparent(second)


async def test_tracing_off_records_no_origin_and_links_nothing(rig, monkeypatch):
    services = rig.services()
    monkeypatch.setattr(tracing, "_tracer", tracing.trace.NoOpTracer())
    rig.gateway.script(tool_call(*SEND), ok("Sent."))
    [interrupt] = (await run(services, "t1", "Tell Ada")).interrupts()
    assert record(rig.fake)["trace_origin"] == ""
    assert (await resume(services, interrupt)).finished


async def test_park_and_resume_are_counted_by_reason_with_time_parked(rig, metric_reader):
    services = rig.services()
    rig.gateway.script(tool_call(*SEND), ok("Sent."))
    [interrupt] = (await run(services, "t1", "Tell Ada")).interrupts()
    assert [(p.attributes, p.value) for p in collect(metric_reader)["agent.runs.parked"]] == [
        ({"reason": "tool_approval"}, 1)
    ]
    # Parked an hour: the paused record's finished_at is when the wait began.
    record(rig.fake)["finished_at"] = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    await resume(services, interrupt)
    data = collect(metric_reader)
    assert [(p.attributes, p.value) for p in data["agent.runs.resumed"]] == [({"reason": "tool_approval"}, 1)]
    [duration] = data["agent.run.parked.duration"]
    assert duration.attributes == {"reason": "tool_approval"} and duration.count == 1
    assert 3600 <= duration.sum < 3660
    assert tuple(duration.explicit_bounds)[-1] == 604800  # park buckets, a single stream


async def test_a_refused_start_counts_as_started_only(rig, metric_reader, spans, caplog):
    """A start refused because the thread's run is live (on any replica) never ran: it is
    counted as started, never as failed or succeeded, has no duration, logs no warning, and
    its span carries no error, only the refusal."""
    await rig.services().threads.start_run(CALLER.scope, "t1", "r1", [{"id": "m1", "role": "user", "content": "hi"}])
    active = lambda data: sum(p.value for p in data.get("agent.runs.active", []))  # noqa: E731 - cumulative
    before = active(collect(metric_reader))
    result = await run(rig.services(), "t1", "again")
    assert isinstance(result.error, RunBusy) and not result.events
    data = collect(metric_reader)
    assert [p.value for p in data["agent.runs.started"]] == [1]
    assert data.keys().isdisjoint({"agent.runs.failed", "agent.runs.succeeded", "agent.run.duration"})
    assert active(data) == before
    [span] = segments(spans)
    assert span.status.status_code == StatusCode.UNSET and tracing.ERROR_TYPE not in span.attributes
    assert span.attributes[tracing.RUN_REFUSED] is True
    assert "without RUN_FINISHED" not in caplog.text


async def test_a_completed_run_counts_no_park(rig, metric_reader):
    rig.gateway.script(ok("Hi."))
    await run(rig.services(), "t1", "hello")
    assert set(collect(metric_reader)).isdisjoint(
        {"agent.runs.parked", "agent.runs.resumed", "agent.run.parked.duration"}
    )
