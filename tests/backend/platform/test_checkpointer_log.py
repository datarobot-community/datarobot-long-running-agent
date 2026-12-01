"""The checkpointer's log lookup and append path, against the in-memory fake."""

from __future__ import annotations

from backend.platform.checkpointer import MemoryCheckpointStore


async def test_log_lookup_and_append(memory, fake):
    saver = MemoryCheckpointStore(memory)
    assert await saver._find_session("t1") is None
    assert fake.total() == 1  # one list call by dedup key

    with saver.run_scope() as scope:
        await saver._append("t1", [["blob", "", "messages", "1", ["json", "e30="]]])
    assert "t1" in scope.created
    assert len(fake.live("//da-ckpt/")) == 1

    fresh = MemoryCheckpointStore(memory)  # another replica replays the log
    found = await fresh._find_session("t1")
    assert found is not None and found.id == fake.live("//da-ckpt/")[0].id
    await fresh._sync("t1")
    assert fresh.blobs[("t1", "", "messages", "1")] == ("json", b"{}")

    await fresh.adelete_thread("t1")
    assert await fresh._find_session("t1") is None
