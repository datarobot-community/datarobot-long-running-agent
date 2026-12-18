"""The run record (docs/concepts/runs.md): written on the thread session at submission and kept
current through the run, end to end through ``AgentRunner.run``."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from ag_ui.core import RunAgentInput

from backend.platform import threads as threads_mod
from backend.platform.memory import ThreadSession
from backend.platform.threads import run_status
from backend.server.factory import build_services, create_app
from backend.server.run_version import _canon, agent_version
from core.storage import RunBusy
from tests.conftest import fake_settings
from tests.fakes.gateway import FakeGateway, ok, status, tool_call
from tests.fakes.runner_rig import CALLER, FAST, Rig, hold_calls, install, run

SEND = ("send_message", {"to": "ada@example.com", "body": "green"})


@pytest.fixture
async def rig(fake, monkeypatch):
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    rig = Rig(gateway, fake, {"agent_profile": "default"})
    yield rig
    await rig.aclose()


def record(fake) -> dict:
    [session] = fake.live("//da-thread/")
    return session.metadata


async def history_ids(services, thread_id: str = "t1") -> list[str]:
    return [m["id"] for m in (await services.threads.history(CALLER.scope, thread_id))["messages"]]


async def test_completed_run_is_recorded(rig):
    rig.gateway.script(ok("Hi."))
    services = rig.services()
    result = await run(services, "t1", "hello")
    assert result.finished
    meta = record(rig.fake)
    assert meta["status"] == "completed"
    assert meta["owner"] == CALLER.scope
    assert meta["run_id"] == result.events[0].run_id
    assert meta["started_at"] <= meta["heartbeat_at"] <= meta["finished_at"]
    assert meta["title"] == "hello"
    # The input posted at submission is the snapshot's user message, stored once.
    assert await history_ids(services) == result.snapshot_ids()


async def test_pause_and_resume_are_recorded(rig):
    rig.gateway.script(tool_call(*SEND))
    services = rig.services()
    paused = await run(services, "t1", "Tell Ada the build is green")
    [interrupt] = paused.interrupts()
    meta = record(rig.fake)
    assert meta["status"] == "paused"  # the parked reason is the pending interrupt
    assert [i["id"] for i in meta["interrupt"]] == [interrupt.id]

    rig.gateway.script(ok("Not sent."))
    resumed = await run(
        services, "t1", resume=[{"interruptId": interrupt.id, "status": "resolved", "payload": {"approved": False}}]
    )
    assert resumed.finished
    meta = record(rig.fake)
    assert meta["status"] == "completed" and meta["interrupt"] is None
    assert meta["resumed"] == [{"interruptId": interrupt.id, "status": "resolved"}]
    assert meta["run_id"] == resumed.events[0].run_id


async def test_input_is_durable_before_the_agent_answers(rig):
    """A run that fails before any checkpoint still leaves its input on the thread."""
    rig.gateway.script(status(500), status(500), status(500))
    services = rig.services()
    result = await run(services, "t1", "remember this")
    assert result.failed
    [message] = (await services.threads.history(CALLER.scope, "t1"))["messages"]
    assert message["content"] == "remember this"
    assert record(rig.fake)["started_at"]


async def test_follow_up_input_is_not_stored_twice(rig):
    rig.gateway.script(ok("One."), ok("Two."))
    services = rig.services()
    first = await run(services, "t1", "first")
    second = await run(services, "t1", messages=[*_wire(first), {"id": "m2", "role": "user", "content": "second"}])
    assert second.finished
    ids = await history_ids(services)
    assert ids == second.snapshot_ids() and ids.count("m2") == 1


async def test_failed_start_write_fails_the_run_before_the_agent(rig):
    rig.fake.fault("POST", "sessions/", status=500, times=None)
    result = await run(rig.services(), "t1", "hello")
    assert [e.type.value for e in result.events] == ["RUN_ERROR"]
    assert result.events[0].code == "RUN_RECORD_FAILED"
    assert rig.gateway.calls == 0


@pytest.mark.parametrize(
    ("kind", "before", "after"),
    [("new", 15, 23), ("follow-up", 16, 24), ("pause", 15, 21), ("resume", 11, 18)],
)
async def test_memory_calls_per_run(rig, kind, before, after):
    """Memory Service calls per run, default profile. ``before`` is d4708b3, without the record
    or the event log.

    The record: a new thread pays the lookup, the input event and the finishing patch (+3); a
    follow-up or pause the start patch and the input event (+2, the lookup moves to the start);
    a resume only the start patch (+1).

    The event log: creating it, listing the thread's older logs and one batch of events (+3),
    plus deleting the previous run's log on a thread that had one (+1). A run that streams
    longer than ``EventLog.FLUSH_SECONDS`` posts one more batch per interval.

    deepagents' after_agent node (0.7.49) is one more checkpoint (+2) on a run that finishes;
    a paused run never reaches it."""
    services = rig.services()
    await services.memory.space()
    messages = None
    if kind != "new":
        rig.gateway.script(tool_call(*SEND) if kind == "resume" else ok("One."))
        first = await run(services, "t1", "Tell Ada the build is green" if kind == "resume" else "first")
        messages = [*_wire(first), {"id": "m2", "role": "user", "content": "again"}]
    rig.gateway.script(tool_call(*SEND) if kind == "pause" else ok("Done."))
    resume = None
    if kind == "resume":
        [interrupt] = first.interrupts()
        resume, messages = [{"interruptId": interrupt.id, "status": "resolved", "payload": {"approved": False}}], []
    rig.fake.reset_calls()
    result = await run(services, "t1", "hello", messages=messages, resume=resume)
    assert result.finished
    assert rig.fake.total() == after, dict(rig.fake.calls)


def _wire(result) -> list[dict]:
    """The last snapshot's messages, as the browser would send them back."""
    snaps = [e for e in result.events if e.type.value == "MESSAGES_SNAPSHOT"]
    return [m.model_dump(mode="json", by_alias=True, exclude_none=True) for m in snaps[-1].messages]


async def test_error_is_recorded(rig):
    rig.gateway.script(status(500), status(500), status(500))
    result = await run(rig.services(), "t1", "hello")
    assert result.failed
    meta = record(rig.fake)
    assert meta["status"] == "error" and meta["error_type"] and meta["finished_at"]


async def test_consumer_that_stops_early_is_recorded_as_cancelled(rig):
    """A client disconnect: the run's generator is closed mid-stream."""
    rig.gateway.script(ok("A long answer."))
    services = rig.services()
    events = services.runner.run(CALLER, _input("t1", "hello"))
    async for event in events:
        if event.type.value == "TEXT_MESSAGE_CONTENT":
            break
    await events.aclose()
    meta = record(rig.fake)
    assert meta["status"] == "cancelled" and meta["finished_at"] and not meta["error_type"]


async def test_heartbeat_refreshes_a_live_run(rig, monkeypatch):
    monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.01)
    rig.gateway.script(ok("Hi."))
    services = rig.services()
    events = services.runner.run(CALLER, _input("t1", "hello"))
    await anext(events)
    started = record(rig.fake)["heartbeat_at"]
    await asyncio.sleep(0.1)
    assert record(rig.fake)["heartbeat_at"] > started
    assert record(rig.fake)["status"] == "running"
    async for _ in events:
        pass
    assert record(rig.fake)["status"] == "completed"


@pytest.mark.parametrize("slow", ["save", "finish_run"])
async def test_the_record_stays_fresh_until_the_runs_last_write(rig, monkeypatch, slow, no_gc):
    """The run beats until its last write: while a slow end write (the history save of a
    finished run, the end of a failed one) outlasts the stale window, the record reads
    ``running``, and another replica's start is refused instead of taking the thread over."""
    monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.01)
    rig.gateway.script(*([ok("Hi.")] if slow == "save" else [status(500)] * 3))
    services = rig.services()
    other = rig.services()  # built now: building blocks the loop, so not inside the stale window
    writing, release = hold_calls(monkeypatch, services.threads, slow)
    running = asyncio.create_task(run(services, "t1", "hello"))
    await writing.wait()
    await asyncio.sleep(threads_mod.STALE_AFTER * threads_mod.HEARTBEAT_SECONDS * 3)
    assert (await services.threads.run_record(CALLER.scope, "t1"))["status"] == "running"
    with pytest.raises(RunBusy):
        await other.threads.start_run(CALLER.scope, "t1", "r2", [{"id": "m2", "role": "user", "content": "x"}])
    release.set()
    await running
    assert record(rig.fake)["status"] == ("completed" if slow == "save" else "error")


async def test_a_failed_end_write_still_stops_the_beat(rig, monkeypatch):
    monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.01)
    rig.gateway.script(status(500), status(500), status(500))  # the run fails: finish_run ends it
    services = rig.services()

    async def storage_down(*args, **kwargs):
        raise RuntimeError("storage down")

    monkeypatch.setattr(services.threads, "finish_run", storage_down)
    assert (await run(services, "t1", "hello")).failed
    patches = rig.fake.calls["PATCH /api/v2/memory/{id}/sessions/{id}/"]
    await asyncio.sleep(threads_mod.HEARTBEAT_SECONDS * 5)
    assert rig.fake.calls["PATCH /api/v2/memory/{id}/sessions/{id}/"] == patches  # no beat outlives the run


async def test_a_cancel_mark_after_run_finished_does_not_stop_the_save(rig, monkeypatch, no_gc):
    """The run ends on its own from RUN_FINISHED: a mark that arrives meanwhile is too late."""
    monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.01)
    rig.gateway.script(ok("Hi."))
    services, other = rig.services(), rig.services()
    saving, release = hold_calls(monkeypatch, services.threads, "save")
    running = asyncio.create_task(run(services, "t1", "hello"))
    await saving.wait()
    assert await other.threads.request_cancel(CALLER.scope, "t1")
    await asyncio.sleep(threads_mod.HEARTBEAT_SECONDS * 5)  # beats that see the mark
    release.set()
    assert (await running).finished
    assert record(rig.fake)["status"] == "completed"
    assert len(await history_ids(services)) == 2  # the save landed: the question and the answer


def test_stale_is_a_running_record_whose_heartbeat_lapsed():
    now = datetime.now(UTC)
    beat = lambda seconds: ThreadSession.model_construct(  # noqa: E731
        status="running", heartbeat_at=(now - timedelta(seconds=seconds)).isoformat()
    )
    limit = threads_mod.STALE_AFTER * threads_mod.HEARTBEAT_SECONDS
    assert run_status(beat(limit - 1), now) == "running"
    assert run_status(beat(limit + 1), now) == "stale"
    assert run_status(ThreadSession.model_construct(status="paused", heartbeat_at=""), now) == "paused"
    assert run_status(ThreadSession.model_construct(status="", heartbeat_at=""), now) is None


async def test_killed_run_reads_stale(rig, monkeypatch):
    """A process killed mid-run leaves the record ``running``; its lapsed heartbeat reads ``stale``."""
    services = rig.services()
    await services.threads.start_run(CALLER.scope, "t1", "r1", [{"id": "m1", "role": "user", "content": "hi"}])
    assert (await services.threads.run_record(CALLER.scope, "t1"))["status"] == "running"
    monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.001)
    await asyncio.sleep(0.01)
    view = await services.threads.run_record(CALLER.scope, "t1")
    assert view["status"] == "stale" and view["run_id"] == "r1" and view["owner"] == CALLER.scope
    [listed] = await services.threads.list_threads(CALLER.scope)
    assert listed["status"] == "stale"


async def test_status_route_and_thread_list(fake, monkeypatch, tmp_path):
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    app = create_app(fake_settings(**{**FAST, "static_dir": str(tmp_path)}), [])
    alice, bob = {"x-user-email": "alice@example.com"}, {"x-user-email": "bob@example.com"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", headers=alice) as client:
        try:
            gateway.script(tool_call(*SEND))
            body = {
                "threadId": "t1",
                "runId": "r1",
                "messages": [{"id": "m1", "role": "user", "content": "go"}],
                "tools": [],
                "context": [],
                "state": {},
                "forwardedProps": {},
            }
            assert (await client.post("/generate/stream", json=body)).status_code == 200
            view = (await client.get("/api/threads/t1/run")).json()
            assert view["status"] == "paused" and view["run_id"] == "r1" and view["interrupt"] and view["agent_version"]
            assert (await client.get("/api/threads")).json()["threads"][0]["status"] == "paused"
            # Another caller's thread id is not found, never another user's record.
            assert (await client.get("/api/threads/t1/run", headers=bob)).status_code == 404
        finally:
            await app.state.services.memory.aclose()


def _input(thread_id: str, text: str) -> RunAgentInput:
    return RunAgentInput.model_validate(
        {
            "threadId": thread_id,
            "runId": str(uuid.uuid4()),
            "messages": [{"id": "m1", "role": "user", "content": text}],
            "tools": [],
            "context": [],
            "state": {},
            "forwardedProps": {},
        }
    )


def test_agent_version_covers_the_definition_not_unrelated_settings(fake, monkeypatch):
    install(monkeypatch, FakeGateway(), fake)
    version = lambda **o: build_services(fake_settings(**{"agent_profile": "default", **o})).runner.version  # noqa: E731
    base = version()
    assert base == version() == version(llm_timeout=5.0, memory_space_id="other", default_user="x")
    assert version(llm_model="other/model") != base
    assert version(llm_model="datarobot/other/model") == version(llm_model="other/model")  # one gateway model
    assert version(agent_profile="travel") != base


def test_agent_version_has_no_process_specific_parts():
    """Callables and objects are hashed by name, never by repr (a memory address)."""
    policy = {"send": {"allowed_decisions": ["approve"], "description": lambda *_: "x"}, "other": object()}
    assert "0x" not in json.dumps(_canon(policy))
    version = lambda: agent_version(  # noqa: E731
        instructions="p", tools=[], subagents=[], interrupt_on=policy, model="m", plugins=["b", "a"], graph="default"
    )
    assert version() == version()


async def _pause_then_resume(rig, **overrides):
    rig.gateway.script(tool_call(*SEND))
    paused = await run(rig.services(), "t1", "Tell Ada the build is green")
    [interrupt] = paused.interrupts()
    old = record(rig.fake)["agent_version"]
    rig.gateway.script(ok("Not sent."))
    calls = rig.gateway.calls
    services = rig.services(**overrides)
    resumed = await run(
        services, "t1", resume=[{"interruptId": interrupt.id, "status": "resolved", "payload": {"approved": False}}]
    )
    return old, services.runner.version, resumed, rig.gateway.calls - calls


async def test_version_mismatch_on_resume_is_flagged(rig):
    old, new, resumed, _ = await _pause_then_resume(rig, llm_model="other/model")
    assert old and new != old
    assert resumed.finished
    meta = record(rig.fake)
    assert meta["status"] == "completed" and meta["agent_version"] == new
    assert meta["version_mismatch"] == {"from": old, "to": new}
    # The flag belongs to that run: the next one clears it.
    rig.gateway.script(ok("Hi."))
    assert (await run(rig.services(llm_model="other/model"), "t1", "again")).finished
    assert record(rig.fake).get("version_mismatch") is None


async def test_version_mismatch_on_resume_can_be_refused(rig):
    old, _, resumed, calls = await _pause_then_resume(rig, llm_model="other/model", run_version_mismatch="refuse")
    assert [e.type.value for e in resumed.events] == ["RUN_ERROR"]
    assert resumed.events[0].code == "RUN_VERSION_MISMATCH"
    assert calls == 0
    meta = record(rig.fake)  # untouched: still paused, under the old version
    assert meta["status"] == "paused" and meta["agent_version"] == old and meta["interrupt"]


async def test_same_version_and_finished_threads_are_not_flagged(rig):
    _, _, resumed, _ = await _pause_then_resume(rig, run_version_mismatch="refuse")
    assert resumed.finished and record(rig.fake).get("version_mismatch") is None
    # A completed thread starts a new run under the new version without a flag.
    rig.gateway.script(ok("Hi."))
    follow_up = await run(rig.services(llm_model="other/model", run_version_mismatch="refuse"), "t1", "again")
    assert follow_up.finished and record(rig.fake).get("version_mismatch") is None


def test_unknown_mismatch_setting_fails_at_startup(fake, monkeypatch):
    install(monkeypatch, FakeGateway(), fake)
    with pytest.raises(ValueError, match="RUN_VERSION_MISMATCH"):
        build_services(fake_settings(run_version_mismatch="ignore"))
