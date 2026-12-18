"""MemoryThreadStore behaviour and Memory Service call counts, against the in-memory fake."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from backend.platform import threads as threads_mod
from backend.platform.threads import DEFAULT_TITLE, MemoryThreadStore, _join
from core.storage import RunBusy

ALICE = "user:alice"
BOB = "user:bob"
INTERRUPT = [{"id": "int-1", "value": {"tool": "send_message"}}]


def msg(mid: str, role: str, content: str) -> dict:
    return {"id": mid, "role": role, "content": content}


TURN_1 = [msg("m1", "user", "Hello there"), msg("m2", "assistant", "Hi!")]
TURN_2 = [*TURN_1, msg("m3", "user", "And again"), msg("m4", "assistant", "Sure.")]


async def test_a_run_whose_thread_another_run_took_over_writes_nothing(memory, fake):
    """Run x's record read stale and run y took the thread over: x's beat tells x to stop, and
    neither the beat nor x's end touches y's record."""
    store = MemoryThreadStore(memory)
    x = await store.start_run(ALICE, "t1", "x", [msg("m1", "user", "Hi")])
    [session] = fake.live("//da-thread/")
    session.metadata["heartbeat_at"] = "2000-01-01T00:00:00+00:00"  # x's process stopped beating
    await store.start_run(ALICE, "t1", "y", [msg("m2", "user", "Again")])
    y_record = dict(session.metadata)
    assert await store.heartbeat(x)
    await store.finish_run(x, "cancelled")
    assert session.metadata == y_record


async def test_ensure_thread_is_idempotent(memory, fake):
    store = MemoryThreadStore(memory)
    first = await store.ensure_thread(ALICE, "t1", "Custom")
    second = await store.ensure_thread(ALICE, "t1")
    assert first == second == {"thread_id": "t1", "title": "Custom"}
    assert len(fake.live("//da-thread/")) == 1


async def test_save_new_thread_costs_two_calls(memory, fake):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "t1", TURN_1, None, new_thread=True)
    assert fake.total() == 2, fake.calls  # session POST + one message batch
    history = await store.history(ALICE, "t1")
    assert history["messages"] == TURN_1
    assert history["interrupt"] is None


async def test_save_warm_thread_costs_four_calls(memory, fake):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "t1", TURN_1, None, new_thread=True)
    fake.reset_calls()
    await store.save(ALICE, "t1", [*TURN_1, msg("m3", "user", "More")], None)
    assert fake.total() == 4, fake.calls  # find + event list + batch + PATCH
    assert [m["id"] for m in (await store.history(ALICE, "t1"))["messages"]] == ["m1", "m2", "m3"]


async def test_save_adopts_session_created_through_threads_api(memory):
    store = MemoryThreadStore(memory)
    await store.ensure_thread(ALICE, "t1")
    await store.save(ALICE, "t1", TURN_1, None, new_thread=True)
    threads = await store.list_threads(ALICE)
    assert [(t["thread_id"], t["title"]) for t in threads] == [("t1", "Hello there")]
    assert (await store.history(ALICE, "t1"))["messages"] == TURN_1


async def test_save_patches_changed_and_deletes_removed_messages(memory):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "t1", TURN_2, None, new_thread=True)
    edited = [TURN_2[0], msg("m2", "assistant", "Hi, edited"), TURN_2[2]]
    await store.save(ALICE, "t1", edited, None)
    assert (await store.history(ALICE, "t1"))["messages"] == edited


async def test_history_returns_stored_order_then_stragglers(memory, fake):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "t1", TURN_2, None, new_thread=True)
    session = next(iter(fake.live("//da-thread/")))
    session.metadata["message_order"] = ["m3", "m1"]  # m2 and m4 are unlisted stragglers
    ids = [m["id"] for m in (await store.history(ALICE, "t1"))["messages"]]
    assert ids == ["m3", "m1", "m2", "m4"]


async def test_history_of_unknown_thread_is_empty(memory):
    assert await MemoryThreadStore(memory).history(ALICE, "nope") == {"messages": [], "interrupt": None, "state": None}


async def test_list_threads_is_sorted_and_scoped(memory):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "old", TURN_1, None, new_thread=True)
    await store.save(ALICE, "new", TURN_1, None, new_thread=True)
    await store.save(BOB, "bobs", TURN_1, None, new_thread=True)
    await store.rename(ALICE, "new", "Newest")
    alice = await store.list_threads(ALICE)
    assert [t["thread_id"] for t in alice] == ["new", "old"]
    assert alice[0]["title"] == "Newest"
    assert [t["thread_id"] for t in await store.list_threads(BOB)] == ["bobs"]


async def test_same_thread_id_under_two_users_is_two_threads(memory):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "t1", TURN_1, None, new_thread=True)
    assert (await store.history(BOB, "t1"))["messages"] == []
    assert await store.rename(BOB, "t1", "Not yours") is False


async def test_rename_and_delete_report_whether_found(memory):
    store = MemoryThreadStore(memory)
    assert await store.rename(ALICE, "t1", "x") is False
    assert await store.delete(ALICE, "t1") is False
    await store.ensure_thread(ALICE, "t1")
    assert await store.rename(ALICE, "t1", "Renamed") is True
    assert (await store.list_threads(ALICE))[0]["title"] == "Renamed"
    assert await store.delete(ALICE, "t1") is True
    assert await store.list_threads(ALICE) == []
    assert await store.delete(ALICE, "t1") is False


async def test_rename_survives_a_concurrent_write(memory, fake):
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)
    await store.ensure_thread(ALICE, "t1")
    fake.before_patch(lambda: other.rename(ALICE, "t1", "Theirs"))
    assert await store.rename(ALICE, "t1", "Mine") is True
    assert fake.statuses[409] == 1
    assert (await store.list_threads(ALICE))[0]["title"] == "Mine"


async def test_a_start_that_another_start_beats_to_the_write_is_refused(memory, fake):
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)
    await store.ensure_thread(ALICE, "t1")
    fake.before_patch(lambda: other.start_run(ALICE, "t1", "r2", [msg("m2", "user", "Theirs")]))
    with pytest.raises(RunBusy):  # the conflict's re-read finds the thread busy
        await store.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Mine")])
    assert fake.statuses[409] == 1
    record = await store.run_record(ALICE, "t1")
    assert record is not None and record["run_id"] == "r2"


async def test_a_start_whose_thread_another_start_creates_first_is_refused(memory, fake):
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)
    fake.before_post(lambda: other.start_run(ALICE, "t1", "r2", [msg("m2", "user", "Theirs")]))
    with pytest.raises(RunBusy):  # its create adopts the thread the other start made, which is busy
        await store.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Mine")])
    record = await store.run_record(ALICE, "t1")
    assert record is not None and record["run_id"] == "r2"


async def test_a_cancel_never_marks_the_run_that_replaced_its_target(memory, fake):
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)
    first = await store.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Hi")])

    async def replace() -> None:  # r1 ends and r2 starts between the cancel's read and its PATCH
        await store.finish_run(first, "completed")
        await store.start_run(ALICE, "t1", "r2", [msg("m2", "user", "Next")])

    fake.before_patch(replace)
    assert await other.request_cancel(ALICE, "t1") is False
    assert fake.live("//da-thread/")[0].metadata["cancel_run_id"] == ""


async def test_a_cancel_on_a_thread_deleted_meanwhile_finds_no_run(memory, fake):
    store = MemoryThreadStore(memory)
    await store.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Hi")])
    fake.before_patch(lambda: store.delete(ALICE, "t1"))  # between the cancel's read and its PATCH
    assert await MemoryThreadStore(memory).request_cancel(ALICE, "t1") is False


async def test_a_start_takes_a_stale_record_over(memory, monkeypatch):
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)  # other: another process
    await store.start_run(ALICE, "t1", "r1", [msg("m1", "user", "One")])
    monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.001)
    await asyncio.sleep(0.01)  # the first run went quiet
    await other.start_run(ALICE, "t1", "r2", [msg("m2", "user", "Two")])
    record = await store.run_record(ALICE, "t1")
    assert record is not None and record["run_id"] == "r2"


async def test_a_cancel_needs_a_fresh_record(memory, monkeypatch):
    store = MemoryThreadStore(memory)
    await store.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Hi")])
    monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.001)
    await asyncio.sleep(0.01)  # the record reads stale: its replica likely died
    assert await store.request_cancel(ALICE, "t1") is False


async def test_interrupt_round_trip(memory):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "t1", TURN_1, INTERRUPT, new_thread=True)
    assert (await store.history(ALICE, "t1"))["interrupt"] == INTERRUPT
    assert (await store.list_threads(ALICE))[0]["pending_interrupt"] is True

    await store.save(ALICE, "t1", TURN_2, None)  # the explicit None must reach the service
    assert (await store.history(ALICE, "t1"))["interrupt"] is None
    assert (await store.list_threads(ALICE))[0]["pending_interrupt"] is False


async def test_interrupt_clears_despite_a_concurrent_write(memory, fake):
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)
    await store.save(ALICE, "t1", TURN_1, INTERRUPT, new_thread=True)
    fake.before_patch(lambda: other.rename(ALICE, "t1", "Renamed meanwhile"))
    await store.save(ALICE, "t1", TURN_2, None)
    assert fake.statuses[409] == 1
    history = await store.history(ALICE, "t1")
    assert history["interrupt"] is None
    assert [m["id"] for m in history["messages"]] == ["m1", "m2", "m3", "m4"]
    assert (await store.list_threads(ALICE))[0]["title"] == "Renamed meanwhile"


async def test_new_thread_title_defaults_without_user_text(memory):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "t1", [msg("a1", "assistant", "Welcome")], None, new_thread=True)
    assert (await store.list_threads(ALICE))[0]["title"] == DEFAULT_TITLE


def test_a_write_sent_again_after_failing_part_way_is_read_once():
    big, last = json.dumps({"seq": 0, "event": "x" * 30}), json.dumps({"seq": 1})
    chunks = [big[i : i + 20] for i in range(0, len(big), 20)]
    sent = [(i, len(chunks), c) for i, c in enumerate(chunks)]
    log = [*sent[:2], *sent, (0, 1, last)]  # two parts landed, then the whole event again
    events = [SimpleNamespace(part=p, parts=n, content=c, sequence_id=i) for i, (p, n, c) in enumerate(log)]
    assert list(_join(events)) == [(json.loads(big), len(log) - 1), (json.loads(last), len(log))]
