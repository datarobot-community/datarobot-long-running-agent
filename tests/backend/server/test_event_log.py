"""The runner's event log: a reader on another replica follows a run until it ends, resumes
from where it left off, and is told when the run ended early."""

from __future__ import annotations

import asyncio
from typing import Any, cast

from ag_ui.core import TextMessageContentEvent

from backend.platform.memory import MemoryContext
from backend.platform.threads import MemoryThreadStore
from backend.server import runs
from backend.server.live import LiveRun
from backend.server.runs import AgentRunner, EventLog
from core.credentials import Caller
from core.storage import RunRecord
from tests.conftest import fake_settings

ALICE = Caller(user="alice", scope="user:alice")
INPUT = [{"id": "m1", "role": "user", "content": "Hi"}]
FINISHED = {"type": "RUN_FINISHED", "threadId": "t1", "runId": "r1"}


def delta(i: int) -> dict[str, Any]:
    return {"type": "TEXT_MESSAGE_CONTENT", "messageId": "m", "delta": str(i)}


def replica(fake) -> tuple[MemoryThreadStore, AgentRunner]:
    threads = MemoryThreadStore(MemoryContext(fake_settings(), transport=fake.transport))
    return threads, AgentRunner(adapter=cast(Any, None), threads=threads, checkpointer=cast(Any, None))


async def read(stream) -> list[tuple[int, str]]:
    """``(index, text)`` per event: the delta, or the final event's type or code."""
    return [(i, getattr(e, "delta", None) or getattr(e, "code", None) or e.type.value) async for i, e in stream]


async def test_another_replica_follows_a_run_to_its_end(fake, monkeypatch):
    monkeypatch.setattr(runs, "FOLLOW_SECONDS", 0.01)
    monkeypatch.setattr(EventLog, "FLUSH_SECONDS", 0.01)
    writer, _ = replica(fake)
    _, reader = replica(fake)

    run = await writer.start_run(ALICE.scope, "t1", "r1", INPUT)
    log = EventLog(writer, run)
    log.add(delta(0))
    await asyncio.sleep(0.05)

    stream = await reader.stream(ALICE, "t1")
    assert stream is not None
    task = asyncio.create_task(read(stream))
    await asyncio.sleep(0.05)
    assert not task.done()  # replayed; the run is still going
    for event in (delta(1), delta(2), FINISHED):
        log.add(event)
    await log.close()
    await writer.finish_run(run, "completed")
    assert await asyncio.wait_for(task, 1) == [(0, "0"), (1, "1"), (2, "2"), (3, "RUN_FINISHED")]


async def test_a_reader_resumes_after_the_events_it_has(fake):
    writer, reader = replica(fake)
    run = await writer.start_run(ALICE.scope, "t1", "r1", INPUT)
    log = EventLog(writer, run)
    for event in (delta(0), delta(1), delta(2), FINISHED):
        log.add(event)
    await log.close()
    await writer.finish_run(run, "completed")

    stream = await reader.stream(ALICE, "t1", after=2)
    assert stream is not None
    assert await read(stream) == [(2, "2"), (3, "RUN_FINISHED")]


async def test_a_run_cut_by_a_rollout_ends_with_an_error_that_says_so(fake, monkeypatch):
    writer, reader = replica(fake)
    run = await writer.start_run(ALICE.scope, "t1", "r1", INPUT)
    log = EventLog(writer, run)
    log.add(delta(0))
    await log.close()
    await writer.finish_run(run, "interrupted")

    stream = await reader.stream(ALICE, "t1")
    assert stream is not None
    assert await read(stream) == [(0, "0"), (1, "RUN_INTERRUPTED")]
    again = await reader.stream(ALICE, "t1", after=2)  # the client already has it
    assert again is not None and await read(again) == []

    monkeypatch.setattr(reader.live, "closing", True)  # a reconnect that lands on a replica shutting down
    closing = await reader.stream(ALICE, "t1")
    assert closing is not None and await read(closing) == [(0, "0"), (1, "RUN_INTERRUPTED")]


async def test_a_failed_write_is_retried_and_no_event_is_read_twice(fake, monkeypatch):
    writer, reader = replica(fake)
    run = await writer.start_run(ALICE.scope, "t1", "r1", INPUT)
    append, calls = writer.append_events, 0

    async def flaky(run: RunRecord, events: list[dict[str, Any]]) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ConnectionError  # nothing written
        await append(run, events)
        if calls == 2:
            raise ConnectionError  # written, but the caller can't know

    monkeypatch.setattr(writer, "append_events", flaky)
    log = EventLog(writer, run)
    for event in (delta(0), delta(1), FINISHED):
        log.add(event)
    await log.close()
    await writer.finish_run(run, "completed")

    assert calls == 3
    stream = await reader.stream(ALICE, "t1")
    assert stream is not None
    assert await read(stream) == [(0, "0"), (1, "1"), (2, "RUN_FINISHED")]


async def test_a_reader_behind_memory_reads_the_log(fake, monkeypatch):
    monkeypatch.setattr(LiveRun, "KEEP", 2)
    threads, runner = replica(fake)
    run = await threads.start_run(ALICE.scope, "t1", "r1", INPUT)
    log, live = EventLog(threads, run), LiveRun("r1")
    for i in range(4):
        log.add(delta(i))
        await live._publish(TextMessageContentEvent(message_id="m", delta=str(i)))
    log.add(FINISHED)
    await log.close()
    await threads.finish_run(run, "completed")
    await live._publish()  # the run ended

    assert await read(runner.attach(ALICE, "t1", live, after=3)) == [(3, "3")]  # still in memory
    assert await read(runner.attach(ALICE, "t1", live)) == [(0, "0"), (1, "1"), (2, "2"), (3, "3"), (4, "RUN_FINISHED")]


async def test_a_thread_without_a_run_has_nothing_to_stream(fake):
    _, reader = replica(fake)
    assert await reader.stream(ALICE, "t1") is None
