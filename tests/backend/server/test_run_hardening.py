"""Run hardening, end to end through ``AgentRunner.run``: Gateway stalls and 5xx, and
transient Memory Service faults, must not fail a run (or hang it, or duplicate anything)."""

from __future__ import annotations

import logging

import httpx
import pytest
from langchain_core.tools import tool

import backend.graph
from backend.graph import build_model
from backend.loader import Profile
from backend.platform.resilience import ResilientChatOpenAI
from tests.conftest import env_settings, fake_settings
from tests.fakes.gateway import (
    FakeGateway,
    ok,
    stall_after_headers,
    stall_headers,
    stall_mid_stream,
    status,
    tool_call,
)
from tests.fakes.genai import custom_graph
from tests.fakes.runner_rig import CALLER, FAST, Rig, install, run

SAVE_FAILED = "Failed to save chat history"


@pytest.fixture
async def rig(fake, monkeypatch):
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    rig = Rig(gateway, fake, {"agent_profile": "bare"})
    yield rig
    await rig.aclose()


def one_reply(result, text: str = "Hello there") -> None:
    assert result.finished, (result.types(), result.error)
    assert result.text() == text
    assert result.count("TEXT_MESSAGE_START") == 1 and result.count("TEXT_MESSAGE_END") == 1


# ── LLM Gateway ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "stall",
    [stall_headers(), stall_after_headers(), stall_after_headers(role_chunk=False)],
    ids=["no-headers", "role-chunk-then-nothing", "headers-then-nothing"],
)
async def test_stall_before_first_token_is_restarted(rig, stall):
    rig.gateway.script(stall, ok())
    result = await run(rig.services(), "t1", "hi")
    one_reply(result)  # no stray TEXT_MESSAGE_START from the abandoned attempt
    assert rig.gateway.calls == 2
    assert result.elapsed < FAST["llm_ttft_timeout"] + 1.5


async def test_mid_stream_stall_fails_without_duplicating(rig):
    rig.gateway.script(stall_mid_stream("Partial answer"), ok())
    result = await run(rig.services(), "t1", "hi")
    assert result.failed and not result.finished
    assert result.text() == "Partial answer"
    assert result.count("TEXT_MESSAGE_START") == 1
    assert rig.gateway.calls == 1  # never restarted once tokens went out
    assert result.elapsed < FAST["llm_stream_timeout"] + 1.0


TTFT_FIRED = "No first token within"


@pytest.mark.parametrize("code", [502, 503, 500])
async def test_gateway_error_then_success(rig, code, caplog):
    rig.gateway.script(status(code), ok())
    with caplog.at_level(logging.WARNING):
        result = await run(rig.services(), "t1", "hi")
    one_reply(result)
    assert rig.gateway.calls == 2
    assert TTFT_FIRED not in caplog.text  # the SDK retried the 5xx; the watchdog never fired


@pytest.mark.parametrize("failure", ["503", "stall", "stall-no-watchdog"])
async def test_gateway_failing_every_attempt_ends_bounded(rig, failure, caplog):
    s = {**FAST, **({"llm_ttft_timeout": 0} if failure == "stall-no-watchdog" else {})}
    rig.gateway.default = status(503) if failure == "503" else stall_headers()
    with caplog.at_level(logging.WARNING):
        result = await run(rig.services(**s), "t1", "hi")
    assert result.failed and not result.finished, result.types()
    ttft_attempts = s["llm_ttft_retries"] + 1 if s["llm_ttft_timeout"] else 1
    max_requests = ttft_attempts * (s["llm_max_retries"] + 1)
    assert 1 <= rig.gateway.calls <= max_requests
    if failure == "503":
        assert rig.gateway.calls == s["llm_max_retries"] + 1  # an API error is the SDK's to retry
        assert TTFT_FIRED not in caplog.text
    elif failure == "stall":
        assert rig.gateway.calls == ttft_attempts
    else:
        # langchain-openai's stream_chunk_timeout bounds opening the stream across all SDK
        # retries, so without the watchdog a stall before headers is never retried.
        assert rig.gateway.calls == 1
    # Bounded by the settings (SDK backoff is 1 ms here), never the SDK's 600s.
    bound = (ttft_attempts * s["llm_ttft_timeout"]) if s["llm_ttft_timeout"] else s["llm_stream_timeout"] * max_requests
    assert result.elapsed < bound + 2.0


async def test_a_custom_graphs_own_recursion_limit_applies(rig, monkeypatch):
    """A graph's bound config wins over the adapter's default limit: model, tools, model is three steps."""

    @tool
    def now() -> str:
        """The current time."""
        return "noon"

    def factory(parts):
        return custom_graph(parts.model, parts.tools, parts.checkpointer).with_config({"recursion_limit": 2})

    monkeypatch.setitem(backend.graph.PROFILES, "limited", lambda: Profile("You help.", [now], graph_factory=factory))
    rig.gateway.script(tool_call("now", {}, "call_1"), ok("Noon."))
    result = await run(rig.services(agent_profile="limited"), "t1", "What time is it?")
    assert result.failed and "Recursion limit of 2" in str(result.events[-1]), result.events[-1]


def test_build_model_takes_the_settings(monkeypatch):
    monkeypatch.setenv("LANGCHAIN_OPENAI_STREAM_CHUNK_TIMEOUT_S", "999")
    for key, value in {
        "LLM_TIMEOUT": "42",
        "LLM_STREAM_TIMEOUT": "77",
        "LLM_MAX_RETRIES": "4",
        "LLM_TTFT_TIMEOUT": "9",
        "LLM_TTFT_RETRIES": "3",
    }.items():
        monkeypatch.setenv(key, value)
    s = env_settings()
    assert (s.llm_timeout, s.llm_max_retries, s.llm_ttft_timeout, s.llm_ttft_retries) == (42.0, 4, 9.0, 3)
    model = build_model(s)
    assert isinstance(model, ResilientChatOpenAI)
    assert (model.request_timeout, model.max_retries) == (httpx.Timeout(42.0, read=77.0), 4)
    assert model.stream_chunk_timeout == 77.0
    assert (model.ttft_timeout, model.ttft_retries) == (9.0, 3)
    assert build_model(fake_settings(llm_ttft_timeout=0)).ttft_timeout is None


def test_llm_defaults(monkeypatch):
    for key in ("LLM_TIMEOUT", "LLM_STREAM_TIMEOUT", "LLM_MAX_RETRIES", "LLM_TTFT_TIMEOUT", "LLM_TTFT_RETRIES"):
        monkeypatch.delenv(key, raising=False)
    s = fake_settings()
    assert s.llm_stream_timeout == 300.0
    assert (s.llm_timeout, s.llm_max_retries, s.llm_ttft_timeout, s.llm_ttft_retries) == (60.0, 2, 20.0, 1)


# ── Memory Service faults ────────────────────────────────────────────────


def nth(n: int, prefix: str, *, body: bool = False):
    """Match the ``n``-th (1-based) request whose session (or, for creates, body) is ``prefix``."""
    seen = [0]

    def match(request, session) -> bool:
        hit = prefix in request.content.decode() if body else (session is not None and prefix in session.description)
        if not hit:
            return False
        seen[0] += 1
        return seen[0] == n

    return match


def listing(n: int):
    """Match the ``n``-th session list (a dedup key lookup: the URL doesn't say which kind)."""
    seen = [0]

    def match(request, session) -> bool:
        seen[0] += 1
        return seen[0] == n

    return match


# (method, path, match factory): each fires on its first match, whichever turn that is. Lists:
# turn 1 looks the checkpoint log up (new thread), turn 2 the thread session (warm save).
FAULT_POINTS = {
    "checkpoint-find": ("GET", "sessions/", lambda: listing(1)),
    "checkpoint-create": ("POST", "sessions/", lambda: nth(1, "da-ckpt", body=True)),
    "checkpoint-batch-first": ("POST", "sessions/{id}/events/batch/", lambda: nth(1, "da-ckpt")),
    "checkpoint-batch-turn2": ("POST", "sessions/{id}/events/batch/", lambda: nth(9, "da-ckpt")),
    "checkpoint-events-list": ("GET", "sessions/{id}/events/", lambda: nth(1, "da-ckpt")),
    "thread-create": ("POST", "sessions/", lambda: nth(1, "da-thread", body=True)),
    "thread-batch-new": ("POST", "sessions/{id}/events/batch/", lambda: nth(1, "da-thread")),
    "thread-find": ("GET", "sessions/", lambda: listing(2)),
    "thread-events-list": ("GET", "sessions/{id}/events/", lambda: nth(1, "da-thread")),
    "thread-batch-warm": ("POST", "sessions/{id}/events/batch/", lambda: nth(2, "da-thread")),
    "thread-patch": ("PATCH", "sessions/{id}/", lambda: nth(1, "da-thread")),
}
FAULTS = {
    "502": {"status": 502},
    "connect-error": {"exc": httpx.ConnectError},
    "502-after-apply": {"status": 502, "after_apply": True},
    "read-error-after-apply": {"exc": httpx.ReadError, "after_apply": True},
}
READS = {"checkpoint-find", "checkpoint-events-list", "thread-find", "thread-events-list"}
CASES = [
    (point, fault)
    for point in FAULT_POINTS
    for fault in FAULTS
    if not (point in READS and "after-apply" in fault)  # a lost read is the same as a failed one
]


async def three_turns(rig, caplog):
    """Two turns on one replica, then a third on a cold one. Returns the results."""
    warm = rig.services()
    results = [await run(warm, "t1", "first"), await run(warm, "t1", "second")]
    cold = rig.services()
    results.append(await run(cold, "t1", "third"))
    return results, cold


@pytest.mark.parametrize(("point", "fault"), CASES)
async def test_memory_fault_is_retried(rig, caplog, point, fault):
    method, path, match = FAULT_POINTS[point]
    injected = rig.fake.fault(method, path, match=match(), **FAULTS[fault])
    caplog.set_level(logging.WARNING)
    results, cold = await three_turns(rig, caplog)

    assert injected.hits == 1, f"fault {point} never fired"
    for result in results:
        one_reply(result)
    assert SAVE_FAILED not in caplog.text  # a lost save would be swallowed by the runner

    # The cold replica replayed both earlier turns from the checkpoint log, once each.
    assert rig.gateway.user_texts() == ["first", "second", "third"]
    assistant = [m for m in rig.gateway.requests[-1]["messages"] if m["role"] == "assistant"]
    assert len(assistant) == 2

    # The chat history mirror is complete, in order, without duplicates.
    history = await cold.threads.history(CALLER.scope, "t1")
    ids = [m["id"] for m in history["messages"]]
    assert ids == results[-1].snapshot_ids() and len(ids) == len(set(ids)) == 6
    session = rig.fake.live("//da-thread/")[0]
    assert session.metadata["message_order"] == ids


@pytest.mark.parametrize("point", sorted(FAULT_POINTS))
async def test_memory_fault_fails_without_retries(rig, caplog, point):
    """The fault tests above exercise the retry path: with retries off, each one shows."""
    method, path, match = FAULT_POINTS[point]
    rig.overrides["memory_retries"] = 0
    rig.fake.fault(method, path, match=match(), status=502)
    caplog.set_level(logging.WARNING)
    results, _ = await three_turns(rig, caplog)
    assert any(not r.finished for r in results) or SAVE_FAILED in caplog.text


# ── HITL across faults and a cold replica ────────────────────────────────


@pytest.mark.parametrize("resume_stall", [False, True], ids=["plain", "ttft-stall-on-resume"])
async def test_approval_survives_lost_interrupt_write_and_cold_replica(fake, monkeypatch, caplog, resume_stall):
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    rig = Rig(gateway, fake, {"agent_profile": "default"})
    caplog.set_level(logging.INFO)
    # The checkpoint batch holding the interrupt write is stored, but its response is lost.
    injected = fake.fault(
        "POST",
        "sessions/{id}/events/batch/",
        after_apply=True,
        match=lambda request, session: "__interrupt__" in request.content.decode(),
    )
    gateway.script(tool_call("send_message", {"to": "ada@example.com", "body": "green"}))
    first = await run(rig.services(), "t1", "Tell Ada the build is green")
    assert first.finished, first.types()
    interrupts = first.interrupts()
    assert len(interrupts) == 1 and interrupts[0].reason == "tool_approval"
    assert injected.hits == 1

    if resume_stall:
        gateway.script(stall_headers())
    gateway.script(ok("Done, sent."))
    resumed = await run(
        rig.services(),
        "t1",
        resume=[{"interruptId": interrupts[0].id, "status": "resolved", "payload": {"approved": True}}],
    )
    one_reply(resumed, "Done, sent.")
    results = [e.content for e in resumed.events if e.type.value == "TOOL_CALL_RESULT"]
    assert results == ["Message sent to ada@example.com."]
    assert caplog.text.count("send_message (") == 1  # the tool ran once
    tool_messages = [m for m in gateway.requests[-1]["messages"] if m["role"] == "tool"]
    assert [m["content"] for m in tool_messages] == ["Message sent to ada@example.com."]

    session = fake.live("//da-thread/")[0]
    assert session.metadata["interrupt_ids"] == []
    await rig.aclose()


# ── agent.retries ────────────────────────────────────────────────────────


def retry_counts(reader) -> dict[tuple[str, str], int]:
    data = reader.get_metrics_data()
    points = [
        p
        for rm in (data.resource_metrics if data else [])
        for sm in rm.scope_metrics
        for m in sm.metrics
        if m.name == "agent.retries"
        for p in m.data.data_points
    ]
    return {(p.attributes["component"], p.attributes["reason"]): p.value for p in points}


async def test_retries_are_counted_by_component_and_reason(rig, metric_reader):
    rig.gateway.script(stall_headers(), ok())
    rig.fake.fault("POST", "sessions/{id}/events/batch/", status=502)
    one_reply(await run(rig.services(), "t1", "hi"))
    assert retry_counts(metric_reader) == {("llm", "ttft"): 1, ("memory", "502"): 1}


async def test_pending_interrupts_reads_the_checkpoint_under_the_callers_scope(rig):
    """``AgentRunner.pending_interrupts``: the generic seam transports (A2A) resume from. A cold
    replica sees the open approval; another caller's thread id reads as nothing pending."""
    from backend.platform.identity import Caller

    rig.gateway.script(tool_call("send_message", {"to": "ada@example.com", "body": "green"}))
    first = await run(rig.services(agent_profile="default"), "t1", "Tell Ada the build is green")
    [paused] = first.interrupts()

    runner = rig.services(agent_profile="default").runner
    [pending] = await runner.pending_interrupts(CALLER, "t1")
    assert (pending.id, pending.reason) == (paused.id, "tool_approval")
    assert await runner.pending_interrupts(Caller("v", "user:v"), "t1") == []

    rig.gateway.script(ok("Not sent."))
    await run(
        runner_services := rig.services(agent_profile="default"),
        "t1",
        resume=[{"interruptId": paused.id, "status": "resolved", "payload": {"approved": False}}],
    )
    assert await runner_services.runner.pending_interrupts(CALLER, "t1") == []
