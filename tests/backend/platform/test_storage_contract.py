"""The storage interfaces in ``core.storage``, run against every ``STORAGE`` implementation.

A new implementation adds one entry to ``STORAGES``: a function that builds its document
store, thread store and checkpoint saver over shared state. Called twice, it gives two
processes over the same storage.
"""

from __future__ import annotations

import asyncio
import operator
from collections.abc import Callable
from typing import Annotated, Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph

from backend.platform.checkpointer import MemoryCheckpointStore
from backend.platform.doc_store import MemoryDocStore
from backend.platform.memory import MemoryContext
from backend.platform.threads import MemoryThreadStore
from core.storage import CheckpointStore, DocStore, RunBusy, RunRecord, ThreadStore, VersionMismatch
from tests.conftest import fake_settings
from tests.fakes.memory import FakeMemoryService

Storage = tuple[DocStore, ThreadStore, CheckpointStore]


def _memory() -> Callable[[], Storage]:
    fake = FakeMemoryService()

    def build() -> Storage:
        memory = MemoryContext(fake_settings(), transport=fake.transport)
        return MemoryDocStore(memory), MemoryThreadStore(memory), MemoryCheckpointStore(memory)

    return build


STORAGES = {"memory": _memory}

ALICE, BOB = "user:alice", "user:bob"


@pytest.fixture(params=list(STORAGES))
def storage(request) -> Callable[[], Storage]:
    return STORAGES[request.param]()


def msg(mid: str, role: str, content: str) -> dict[str, Any]:
    return {"id": mid, "role": role, "content": content}


# ── documents ────────────────────────────────────────────────────────────


async def test_doc_round_trip_and_delete(storage):
    docs, _, _ = storage()
    assert await docs.get("ns", ALICE, "d") is None
    await docs.put("ns", ALICE, "d", {"a": 1})
    assert await docs.get("ns", ALICE, "d") == {"a": 1}
    assert await docs.get("ns", BOB, "d") is None
    assert await docs.delete("ns", ALICE, "d") == {"a": 1}
    assert await docs.get("ns", ALICE, "d") is None


async def test_doc_patch_merges_and_creates(storage):
    docs, _, _ = storage()
    assert await docs.patch("ns", ALICE, "d", {"a": {"x": 1}, "b": 2}) == {"a": {"x": 1}, "b": 2}
    assert await docs.patch("ns", ALICE, "d", {"a": {"y": 2}, "b": None}) == {"a": {"x": 1, "y": 2}}


async def test_doc_concurrent_patches_all_land(storage):
    docs, _, _ = storage()
    other, _, _ = storage()
    await asyncio.gather(*(s.patch("ns", ALICE, "d", {f"k{i}": i}) for i, s in enumerate([docs, other] * 3)))
    assert await docs.get("ns", ALICE, "d") == {f"k{i}": i for i in range(6)}


async def test_doc_take_is_read_once(storage):
    docs, _, _ = storage()
    other, _, _ = storage()
    await docs.put("ns", ALICE, "d", {"a": 1})
    results = await asyncio.gather(docs.take("ns", ALICE, "d"), other.take("ns", ALICE, "d"))
    assert sorted(results, key=bool) == [None, {"a": 1}]


async def test_doc_list_by_namespace_and_scope(storage):
    docs, _, _ = storage()
    await docs.put("ns", ALICE, "d1", {"n": 1})
    await docs.put("ns", ALICE, "d2", {"n": 2})
    await docs.put("ns", BOB, "d1", {"n": 3})
    await docs.put("other", ALICE, "d1", {"n": 4})
    assert await docs.list("ns", ALICE) == {"d1": {"n": 1}, "d2": {"n": 2}}


# ── threads ──────────────────────────────────────────────────────────────


async def test_ensure_thread_is_idempotent(storage):
    _, threads, _ = storage()
    first = await threads.ensure_thread(ALICE, "t1", "Custom")
    assert await threads.ensure_thread(ALICE, "t1") == first == {"thread_id": "t1", "title": "Custom"}


async def test_ensure_thread_titles_a_thread_that_has_no_title(storage):
    _, threads, _ = storage()
    await threads.ensure_thread(ALICE, "t1")
    assert await threads.ensure_thread(ALICE, "t1", "Custom") == {"thread_id": "t1", "title": "Custom"}
    assert [t["title"] for t in await threads.list_threads(ALICE)] == ["Custom"]


async def test_run_record_and_history(storage):
    _, threads, _ = storage()
    turn = [msg("m1", "user", "Hello"), msg("m2", "assistant", "Hi")]
    run = await threads.start_run(ALICE, "t1", "r1", turn[:1])
    assert (await threads.run_record(ALICE, "t1"))["status"] == "running"
    assert (await threads.history(ALICE, "t1"))["messages"] == turn[:1]  # input is durable before the run

    await threads.save(ALICE, "t1", turn, None, run=run)
    fresh = storage()[1]  # another process
    assert (await fresh.run_record(ALICE, "t1"))["status"] == "completed"
    assert await fresh.history(ALICE, "t1") == {"messages": turn, "interrupt": None, "state": None}


async def test_save_with_interrupt_pauses(storage):
    _, threads, _ = storage()
    interrupt = [{"id": "i1", "value": {"tool": "send"}}]
    run = await threads.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Send it")])
    await threads.save(ALICE, "t1", [msg("m1", "user", "Send it")], interrupt, run=run)
    assert (await threads.run_record(ALICE, "t1"))["status"] == "paused"
    assert (await threads.history(ALICE, "t1"))["interrupt"] == interrupt


async def test_finish_run_records_the_error(storage):
    _, threads, _ = storage()
    run = await threads.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Hi")])
    await threads.heartbeat(run)
    await threads.finish_run(run, "error", "TimeoutError")
    record = await threads.run_record(ALICE, "t1")
    assert (record["status"], record["error_type"]) == ("error", "TimeoutError")


async def test_refused_version_mismatch_writes_nothing(storage):
    _, threads, _ = storage()
    run = await threads.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Hi")], version="v1")
    await threads.save(ALICE, "t1", [msg("m1", "user", "Hi")], [{"id": "i1"}], run=run)
    with pytest.raises(VersionMismatch):
        await threads.start_run(ALICE, "t1", "r2", [], version="v2", refuse_mismatch=True)
    assert (await threads.run_record(ALICE, "t1"))["status"] == "paused"
    flagged = await threads.start_run(ALICE, "t1", "r2", [], version="v2")
    assert flagged.version_mismatch == {"from": "v1", "to": "v2"}


async def test_concurrent_starts_have_one_winner(storage):
    _, threads, _ = storage()
    other = storage()[1]
    results = await asyncio.gather(
        threads.start_run(ALICE, "t1", "r1", [msg("m1", "user", "One")]),
        other.start_run(ALICE, "t1", "r2", [msg("m2", "user", "Two")]),
        return_exceptions=True,
    )
    [winner] = [r for r in results if isinstance(r, RunRecord)]
    assert [type(r) for r in results].count(RunBusy) == 1
    assert (await threads.run_record(ALICE, "t1"))["run_id"] == winner.run_id


async def test_a_cancel_stops_only_the_run_it_names(storage):
    _, threads, _ = storage()
    other = storage()[1]  # another process asks
    assert not await other.request_cancel(ALICE, "t1")  # no thread
    assert not await other.request_cancel(ALICE, "t1", "r1")  # nor a named run: no record is made for it
    run = await threads.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Hi")])
    assert not await threads.heartbeat(run)
    assert not await other.request_cancel(ALICE, "t1", "r2")  # a run the record doesn't hold
    assert not await threads.heartbeat(run)
    assert await other.request_cancel(ALICE, "t1", "r1")
    assert await threads.heartbeat(run)  # the run's own process sees the mark
    assert await other.request_cancel(ALICE, "t1")  # the run the record shows
    await threads.finish_run(run, "cancelled")
    assert not await other.request_cancel(ALICE, "t1", "r1")  # no run in progress
    again = await threads.start_run(ALICE, "t1", "r1", [msg("m2", "user", "Again")])
    assert not await threads.heartbeat(again)  # a run reusing the id starts without the spent mark
    unnamed = await threads.start_run(ALICE, "t2", "", [msg("m3", "user", "Hi")])
    assert not await threads.heartbeat(unnamed)  # a run without an id has no mark to read


async def test_threads_are_per_scope(storage):
    _, threads, _ = storage()
    await threads.save(ALICE, "t1", [msg("m1", "user", "First")], None, new_thread=True)
    await threads.save(ALICE, "t2", [msg("m1", "user", "Second")], None, new_thread=True)
    assert [t["thread_id"] for t in await threads.list_threads(ALICE)] == ["t2", "t1"]
    assert await threads.list_threads(BOB) == []
    assert await threads.run_record(BOB, "t1") is None
    assert (await threads.history(BOB, "t1"))["messages"] == []


async def test_rename_and_delete(storage):
    _, threads, _ = storage()
    assert not await threads.rename(ALICE, "t1", "x")
    await threads.ensure_thread(ALICE, "t1")
    assert await threads.rename(ALICE, "t1", "Renamed")
    assert [t["title"] for t in await threads.list_threads(ALICE)] == ["Renamed"]
    assert await threads.delete(ALICE, "t1")
    assert not await threads.delete(ALICE, "t1")
    assert await threads.list_threads(ALICE) == []


# ── checkpoints ──────────────────────────────────────────────────────────


class _State(TypedDict):
    steps: Annotated[list[str], operator.add]


def _graph(saver: CheckpointStore) -> Any:
    builder = StateGraph(_State)
    builder.add_node("step", lambda _: {"steps": ["done"]})
    builder.add_edge(START, "step")
    builder.add_edge("step", END)
    return builder.compile(checkpointer=saver)


async def test_checkpoints_outlive_the_process(storage):
    config: Any = {"configurable": {"thread_id": "t1"}}
    await _graph(storage()[2]).ainvoke({"steps": []}, config)
    saver = storage()[2]  # another process
    assert (await _graph(saver).aget_state(config)).values == {"steps": ["done"]}
    await saver.adelete_thread("t1")
    assert (await _graph(storage()[2]).aget_state(config)).values == {}


# ── event log ────────────────────────────────────────────────────────────


def ev(i: int, text: str = "x") -> dict[str, Any]:
    return {"type": "TEXT_MESSAGE_CONTENT", "messageId": "m", "delta": f"{i}:{text}"}


async def test_event_log_round_trip(storage):
    _, threads, _ = storage()
    run = await threads.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Hi")])
    big = ev(2, "y" * 250_000)  # over one Memory Service event
    await threads.append_events(run, [ev(0), ev(1)])
    await threads.append_events(run, [big, ev(3)])

    reader = storage()[1]  # another process
    events, cursor = await reader.read_events(ALICE, "t1", "r1")
    assert events == [ev(0), ev(1), big, ev(3)]
    assert await reader.read_events(ALICE, "t1", "r1", cursor) == ([], cursor)
    await threads.append_events(run, [ev(4)])
    assert (await reader.read_events(ALICE, "t1", "r1", cursor))[0] == [ev(4)]


async def test_event_log_keeps_only_the_latest_run(storage):
    _, threads, _ = storage()
    first = await threads.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Hi")])
    await threads.append_events(first, [ev(0)])
    await threads.finish_run(first, "completed")
    second = await threads.start_run(ALICE, "t1", "r2", [])
    await threads.append_events(second, [ev(1)])
    assert await threads.read_events(ALICE, "t1", "r1") == ([], 0)
    assert (await threads.read_events(ALICE, "t1", "r2"))[0] == [ev(1)]


async def test_event_log_is_per_scope_and_goes_with_the_thread(storage):
    _, threads, _ = storage()
    run = await threads.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Hi")])
    await threads.append_events(run, [ev(0)])
    assert await threads.read_events(BOB, "t1", "r1") == ([], 0)
    assert await threads.delete(ALICE, "t1")
    assert await threads.read_events(ALICE, "t1", "r1") == ([], 0)
