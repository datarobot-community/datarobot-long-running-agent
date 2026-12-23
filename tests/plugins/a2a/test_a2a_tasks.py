"""A2A task records on MemoryDocStore: scope isolation, the state machine, the resume claim, expiry."""

from __future__ import annotations

import asyncio
import json

import pytest

from backend.platform.doc_store import DocTooLarge, MemoryDocStore
from core.storage import stamp
from plugins.a2a.tasks import (
    ANSWERED_KEPT,
    REPLY_JSON,
    ClaimLost,
    InvalidTransition,
    TaskRecords,
    answered,
    transition,
)


@pytest.fixture
def records(memory):
    return TaskRecords(MemoryDocStore(memory))


async def test_records_are_scoped_to_the_caller(records):
    await records.create("user:alice", "t1", "c1")
    assert (await records.get("user:alice", "t1"))["context_id"] == "c1"
    assert await records.get("user:bob", "t1") is None
    assert await records.get("user:alice", "x" * 500) is None  # too long for a doc id: not found


async def test_a_task_record_is_stamped_as_content(records):
    record = await records.create("user:a", "t1", "c1")
    assert stamp("c1", "t1", "user:a").items() <= record.items() and record["created_at"]


async def test_finish_and_context_pointer(records):
    await records.create("user:a", "t1", "c1")
    await records.finish("user:a", "t1", "input-required", interrupts=[{"id": "i1", "reason": "tool_approval"}])
    await records.mark_context("user:a", "c1", "t1", "input-required")
    assert await records.awaiting("user:a", "c1") == "t1"
    assert await records.awaiting("user:b", "c1") is None
    await records.mark_context("user:a", "c1", "t1", "completed")
    assert await records.awaiting("user:a", "c1") is None
    record = await records.finish("user:a", "t1", "completed", reply="x" * 20_000)
    assert len(record["reply"]) < 20_000 and record["reply_truncated"] is True and "interrupts" not in record


async def test_finish_fits_non_ascii_reply(records):
    """The limit counts escaped JSON: 3,000 Japanese characters are ~18,000 of it."""
    await records.create("user:a", "t1", "c1")
    reply = "日本語" * 1_000
    record = await records.finish("user:a", "t1", "completed", reply=reply)
    assert record["state"] == "completed" and record["reply_truncated"] is True
    assert reply.startswith(record["reply"]) and len(json.dumps(record["reply"])) <= REPLY_JSON
    emoji = await records.finish("user:a", "t1", "completed", reply="\U0001f600" * 5_000)
    assert emoji["state"] == "completed" and emoji["reply_truncated"] is True


async def test_finish_fits_large_interrupts(records):
    """Tool args in interrupt metadata are dropped before the ids are; the state always lands."""
    await records.create("user:a", "t1", "c1")
    big = {
        "id": "i1",
        "reason": "tool_approval",
        "message": "Approve send_message?",
        "responseSchema": {"type": "object"},
        "metadata": {"args": {"body": "é" * 20_000}},
    }
    record = await records.finish("user:a", "t1", "input-required", interrupts=[big], reply="ü" * 5_000)
    assert record["state"] == "input-required" and record["interrupts_truncated"] is True
    assert record["interrupts"] == [{k: v for k, v in big.items() if k != "metadata"}]
    many = [{**big, "id": f"i{n}", "message": "m" * 3_000} for n in range(10)]
    record = await records.finish("user:a", "t1", "input-required", interrupts=many)
    assert [i["id"] for i in record["interrupts"]] == [f"i{n}" for n in range(10)]


async def test_finish_falls_back_to_a_minimal_record(memory):
    """If the full write still fails, the state change is saved without the bulky fields."""

    class Flaky(MemoryDocStore):
        failures = 1

        async def patch(self, *args, **kwargs):
            if self.failures:
                self.failures -= 1
                raise DocTooLarge("too big")
            return await super().patch(*args, **kwargs)

    records = TaskRecords(Flaky(memory))
    await records.create("user:a", "t1", "c1")
    record = await records.finish(
        "user:a",
        "t1",
        "input-required",
        reply="hello",
        interrupts=[{"id": "i1", "reason": "tool_approval", "message": "ok?"}],
    )
    assert record["state"] == "input-required" and record["interrupts"] == [{"id": "i1"}]
    assert "reply" not in record and record["reply_truncated"] is True


async def test_claim_once(records):
    await records.create("user:a", "t1", "c1")
    first = await records.finish("user:a", "t1", "input-required", interrupts=[{"id": "i1"}])
    assert first["generation"] == first["awaiting"] == 1
    assert (await records.claim("user:a", "t1", "r1", 1))["state"] == "working"
    with pytest.raises(ClaimLost):
        await records.claim("user:a", "t1", "r2", 1)
    # A second pause on the same task is a new generation, claimable once.
    second = await records.finish("user:a", "t1", "input-required", interrupts=[{"id": "i2"}])
    assert second["generation"] == second["awaiting"] == 2
    await records.claim("user:a", "t1", "r3", 2)


async def test_stale_claim_cannot_take_a_later_pause(records):
    """A resume validated against pause 1 claims only after the run it raced has paused again:
    it must not claim pause 2 (which it never validated, and its client never saw)."""
    await records.create("user:a", "t1", "c1")
    await records.finish("user:a", "t1", "input-required", interrupts=[{"id": "i1"}])
    await records.claim("user:a", "t1", "winner", 1)
    await records.finish("user:a", "t1", "input-required", interrupts=[{"id": "i2"}])
    with pytest.raises(ClaimLost):
        await records.claim("user:a", "t1", "stale", 1)
    # Nor an ended (or canceled) task, which a resume validated earlier might still try.
    await records.claim("user:a", "t1", "r", 2)
    await records.finish("user:a", "t1", "canceled", error="x")
    with pytest.raises(ClaimLost):
        await records.claim("user:a", "t1", "late", 2)
    assert (await records.get("user:a", "t1"))["state"] == "canceled"


async def test_answered_message_ids_and_shown(records):
    await records.create("user:a", "t1", "c1")
    await records.finish("user:a", "t1", "input-required", interrupts=[{"id": "i1"}])
    assert await records.mark_shown("user:a", "t1", 1)
    record = await records.claim("user:a", "t1", "r1", 1, message_id="m-1")
    assert answered(record, "m-1") and not answered(record, "m-2") and not answered(record, "")
    assert record["shown"] == 1
    await records.finish("user:a", "t1", "input-required", interrupts=[{"id": "i2"}])
    assert not await records.mark_shown("user:a", "t1", 1)  # a stale generation marks nothing
    assert (await records.get("user:a", "t1"))["shown"] == 1
    assert await records.mark_shown("user:a", "t1", 2)
    assert not await records.mark_shown("user:a", "missing", 1)
    assert await records.get("user:a", "missing") is None
    for n in range(40):  # the remembered ids are bounded
        await records.claim("user:a", "t1", f"r{n}", n + 2, message_id=f"m{n}")
        await records.finish("user:a", "t1", "input-required", interrupts=[{"id": f"i{n}"}])
    record = await records.get("user:a", "t1")
    assert len(record["answered"]) == ANSWERED_KEPT and answered(record, "m39") and not answered(record, "m0")


async def test_unclaim_gives_back_only_its_own_claim(records):
    await records.create("user:a", "t1", "c1")
    await records.finish("user:a", "t1", "input-required", interrupts=[{"id": "i1"}])
    await records.claim("user:a", "t1", "r1", 1, message_id="m-1")
    await records.finish("user:a", "t1", "input-required", interrupts=[{"id": "i2"}])
    await records.claim("user:a", "t1", "r2", 2, message_id="m-2")
    await records.unclaim("user:a", "t1", 2, message_id="m-2")
    record = await records.get("user:a", "t1")
    assert (record["state"], record["awaiting"]) == ("input-required", 2)
    assert answered(record, "m-1") and not answered(record, "m-2")
    await records.finish("user:a", "t1", "canceled")
    await records.unclaim("user:a", "t1", 2, message_id="m-2")  # the task moved on: untouched
    assert (await records.get("user:a", "t1"))["state"] == "canceled"


async def test_concurrent_claims_have_one_winner(records):
    await records.create("user:a", "t1", "c1")
    await records.finish("user:a", "t1", "input-required", interrupts=[{"id": "i1"}])
    results = await asyncio.gather(
        *(records.claim("user:a", "t1", f"r{i}", 1) for i in range(3)), return_exceptions=True
    )
    assert sum(not isinstance(r, Exception) for r in results) == 1
    assert all(isinstance(r, ClaimLost) for r in results if isinstance(r, Exception))


async def test_expired_record_is_not_found(memory):
    now = [1000.0]
    records = TaskRecords(MemoryDocStore(memory), ttl=10, clock=lambda: now[0])
    await records.create("user:a", "t1", "c1")
    now[0] += 5
    assert await records.get("user:a", "t1") is not None
    now[0] += 10
    assert await records.get("user:a", "t1") is None


async def test_context_pointer_expires(memory):
    now = [1000.0]
    records = TaskRecords(MemoryDocStore(memory), ttl=10, clock=lambda: now[0])
    await records.mark_context("user:a", "c1", "t1", "input-required")
    now[0] += 5
    assert await records.awaiting("user:a", "c1") == "t1"
    now[0] += 10
    assert await records.awaiting("user:a", "c1") is None
    assert await MemoryDocStore(memory).get("a2a", "user:a", "ctx:c1") is None  # deleted when read


def test_transitions():
    assert transition("working", "input-required") == "input-required"
    assert transition("input-required", "working") == "working"
    for old, new in [("completed", "working"), ("failed", "completed"), ("input-required", "completed")]:
        with pytest.raises(InvalidTransition):
            transition(old, new)
