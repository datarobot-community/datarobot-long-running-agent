"""Memory Service retries as wired in ``MemoryContext`` (RetryTransport), against the fake."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest
from datarobot.application_utils.persistence import (
    DRMemoryNotFoundError,
    DRMemoryServiceError,
    DRMemoryUnavailableError,
    DRMemoryVersionConflictError,
)

from backend.platform import threads as threads_mod
from backend.platform.checkpointer import MemoryCheckpointStore
from backend.platform.doc_store import MemoryDocStore
from backend.platform.memory import PATCH_RETRIES, MemoryContext, ThreadMessage, ThreadSession, cas_patch, find
from backend.platform.resilience import RetryTransport
from backend.platform.threads import MemoryThreadStore
from tests.conftest import env_settings, fake_settings
from tests.fakes.memory import SPACE_ID

FAST = {"memory_backoff_base": 0.001, "memory_backoff_max": 0.002}


async def context(fake, **overrides) -> MemoryContext:
    memory = MemoryContext(fake_settings(memory_call_counts=True, **{**FAST, **overrides}), transport=fake.transport)
    await memory.space()
    fake.reset_calls()
    assert memory.calls is not None
    memory.calls.clear()
    return memory


@pytest.mark.parametrize("fault", [{"status": 502}, {"status": 503}, {"status": 504}, {"exc": httpx.ConnectError}])
async def test_transient_fault_is_retried_and_each_attempt_counted(fake, fault):
    memory = await context(fake)
    store = MemoryDocStore(memory)
    fake.fault("GET", "sessions/", **fault)
    assert await store.get("ns", "user:x", "missing") is None
    assert memory.calls is not None and memory.calls == fake.calls  # the counter sees the retried attempt too
    assert memory.calls["GET /api/v2/memory/{id}/sessions/"] == 2
    await memory.aclose()


async def test_no_retries_when_disabled(fake):
    memory = await context(fake, memory_retries=0)
    fake.fault("GET", "sessions/", exc=httpx.ConnectError)
    with pytest.raises(DRMemoryUnavailableError):
        await MemoryDocStore(memory).get("ns", "user:x", "missing")
    assert fake.total() == 1
    await memory.aclose()


@pytest.mark.parametrize("code", [404, 409, 422, 500])
async def test_other_errors_are_not_retried(fake, code):
    memory = await context(fake)
    fake.fault("GET", "sessions/", status=code)
    if code == 404:  # the SDK's mapping, unchanged: find() reads a 404 as "none"
        assert await find(ThreadSession, await memory.space(), thread_key="k") is None
    else:
        with pytest.raises(Exception):  # noqa: B017
            await find(ThreadSession, await memory.space(), thread_key="k")
    assert fake.total() == 1
    await memory.aclose()


async def test_find_still_returns_none_and_conflicts_still_raise(fake):
    memory = await context(fake)
    space = await memory.space()
    assert await find(ThreadSession, space, thread_key="nope") is None
    assert fake.total() == 1

    session = await ThreadSession.post(space, scope_key="s", thread_key="k", participants=[])
    fake.reset_calls()
    fake.fault("PATCH", "sessions/{id}/", status=409, times=None)
    with pytest.raises(DRMemoryVersionConflictError):
        await cas_patch(session, lambda: find(ThreadSession, space, thread_key="k"), {"title": "x"})
    assert fake.calls["PATCH /api/v2/memory/{id}/sessions/{id}/"] == PATCH_RETRIES  # cas retries only

    fake.fault("GET", "sessions/{id}/", status=404)
    with pytest.raises(DRMemoryNotFoundError):
        await ThreadSession.get(space, id=session.id)
    await memory.aclose()


async def test_429_waits_for_retry_after(fake):
    memory = await context(fake)
    fake.fault("GET", "sessions/", status=429, headers={"retry-after": "0.3"})
    started = time.monotonic()
    assert await MemoryDocStore(memory).get("ns", "user:x", "missing") is None
    assert time.monotonic() - started >= 0.3
    assert fake.total() == 2
    await memory.aclose()


async def test_retried_create_adopts_its_own_session(fake):
    """A create whose response was lost: the retry hits the dedup key and adopts the stored
    session, which carries this call's nonce, so it still reports ``created``."""
    from backend.platform.memory import create_or_adopt

    memory = await context(fake)
    fake.fault("POST", "sessions/", after_apply=True)
    session, created = await create_or_adopt(ThreadSession, await memory.space(), scope_key="s", thread_key="k")
    assert created
    assert len(fake.live("//da-thread/")) == 1
    await memory.aclose()


async def test_settings_from_env(monkeypatch):
    env = {
        "DATAROBOT_ENDPOINT": "http://fake/api/v2",
        "DATAROBOT_API_TOKEN": "t",
        "MEMORY_SPACE_ID": SPACE_ID,
        "MEMORY_RETRIES": "5",
        "MEMORY_BACKOFF_BASE": "0.5",
        "MEMORY_BACKOFF_MAX": "4",
        "MEMORY_RETRY_AFTER_MAX": "7",
        "MEMORY_RETRY_BUDGET": "12",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    memory = MemoryContext(env_settings())
    transport = memory._http._transport
    assert isinstance(transport, RetryTransport)
    assert (transport.retries, transport.backoff_base, transport.backoff_max) == (5, 0.5, 4.0)
    assert (transport.retry_after_max, transport.budget) == (7.0, 12.0)
    pool = transport.inner._pool  # same pool limits as before the retry layer
    assert (pool._max_connections, pool._max_keepalive_connections, pool._keepalive_expiry) == (100, 20, 30.0)
    assert memory._http.timeout == httpx.Timeout(30.0)
    await memory.aclose()


def test_defaults():
    s = fake_settings()
    assert (s.memory_retries, s.memory_backoff_base, s.memory_backoff_max) == (3, 0.2, 2.0)
    assert (s.memory_retry_after_max, s.memory_retry_budget) == (10.0, 10.0)


# ── ThreadStore under lost responses ─────────────────────────────────────


def _msgs(*ids: str) -> list[dict]:
    return [{"id": i, "role": "user" if n % 2 == 0 else "assistant", "content": f"text {i}"} for n, i in enumerate(ids)]


async def test_save_survives_a_retried_orphan_delete(fake):
    """A DELETE applied whose response was lost: the retry's 404 must not abort the save."""
    memory = await context(fake)
    store = MemoryThreadStore(memory)
    await store.save("user:a", "t1", _msgs("m1", "m2", "m3"), None, new_thread=True)
    fake.fault("DELETE", "sessions/{id}/events/{id}/", after_apply=True)
    await store.save("user:a", "t1", _msgs("m1", "m2"), None)
    assert fake.calls["DELETE /api/v2/memory/{id}/sessions/{id}/events/{id}/"] == 2
    history = await store.history("user:a", "t1")
    assert [m["id"] for m in history["messages"]] == ["m1", "m2"]
    assert fake.live("//da-thread/")[0].metadata["message_order"] == ["m1", "m2"]
    await memory.aclose()


async def test_history_has_no_duplicates_after_a_retried_batch_and_failed_patch(fake):
    """A message batch stored twice (response lost, retried), then the order PATCH fails:
    the duplicated messages are unlisted stragglers and must still appear once."""
    memory = await context(fake, memory_retries=1)
    store = MemoryThreadStore(memory)
    await store.save("user:a", "t1", _msgs("m1", "m2"), None, new_thread=True)
    fake.fault("POST", "sessions/{id}/events/batch/", after_apply=True)
    fake.fault("PATCH", "sessions/{id}/", times=None)
    with pytest.raises(Exception):  # noqa: B017 - the PATCH keeps failing
        await store.save("user:a", "t1", _msgs("m1", "m2", "m3", "m4"), None)
    assert len([e for e in fake.live("//da-thread/")[0].events if not e["deleted"]]) == 6  # m3, m4 twice
    ids = [m["id"] for m in (await store.history("user:a", "t1"))["messages"]]
    assert ids == ["m1", "m2", "m3", "m4"]
    await memory.aclose()


async def test_retried_start_patch_keeps_its_own_run(fake):
    """A start PATCH applied whose response was lost: the retry's conflict re-reads the record,
    finds this call's own write, and neither refuses the run as busy nor writes it again."""
    memory = await context(fake)
    store = MemoryThreadStore(memory)
    await store.ensure_thread("user:a", "t1")
    fake.reset_calls()
    fake.fault("PATCH", "sessions/{id}/", after_apply=True)
    run = await store.start_run("user:a", "t1", "r1", _msgs("m1"))
    assert fake.calls["PATCH /api/v2/memory/{id}/sessions/{id}/"] == 2  # applied, then the retry's 409
    record = await store.run_record("user:a", "t1")
    assert record is not None and (record["status"], record["run_id"]) == ("running", "r1")
    await store.finish_run(run, "completed")  # the returned record still writes
    assert fake.live("//da-thread/")[0].metadata["status"] == "completed"
    await memory.aclose()


async def test_a_failed_end_after_a_failed_message_post_raises_the_post_error(fake, caplog):
    """The ``error`` end write is best effort: when it fails too, the message post's error is
    the one raised, and the failed end is logged."""
    memory = await context(fake)
    store = MemoryThreadStore(memory)
    await store.ensure_thread("user:a", "t1")
    fake.fault("POST", "sessions/{id}/events/batch/", status=500)
    ends = lambda request, _session: json.loads(request.content)["metadata"].get("status") == "error"  # noqa: E731
    fake.fault("PATCH", "sessions/{id}/", status=400, match=ends)
    with pytest.raises(DRMemoryServiceError) as raised:
        await store.start_run("user:a", "t1", "r1", _msgs("m1"))
    assert raised.value.status_code == 500
    assert "not ended" in caplog.text
    await memory.aclose()


async def test_a_failed_message_post_never_ends_a_run_that_took_the_thread_over(fake, monkeypatch):
    """The post outlasted the stale window and another run took the thread: its record stays."""
    memory = await context(fake)
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)
    await store.ensure_thread("user:a", "t1")
    post = ThreadMessage.post_batch

    async def slow_failing_post(*, session, events):
        if events[0]["message_id"] != "m1":
            return await post(session=session, events=events)
        monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.001)
        await asyncio.sleep(0.01)
        await other.start_run("user:a", "t1", "r2", _msgs("m2"))
        monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 5.0)
        raise httpx.ReadTimeout("post")

    monkeypatch.setattr(ThreadMessage, "post_batch", slow_failing_post)
    with pytest.raises(httpx.ReadTimeout):
        await store.start_run("user:a", "t1", "r1", _msgs("m1"))
    record = await other.run_record("user:a", "t1")
    assert record is not None
    assert (record["run_id"], record["status"]) == ("r2", "running")
    await memory.aclose()


async def test_retried_thread_delete_still_deletes_the_checkpoint_log(fake):
    """Both session DELETEs applied but lost their responses: the retries' 404s must not
    fail the thread delete (a 500) or leave the checkpoint log behind."""
    memory = await context(fake)
    store = MemoryThreadStore(memory)
    saver = MemoryCheckpointStore(memory)
    await store.save("user:a", "t1", _msgs("m1"), None, new_thread=True)
    with saver.run_scope():
        await saver._append("t1", [["blob", "", "messages", "1", ["json", "e30="]]])
    fake.fault("DELETE", "sessions/{id}/", after_apply=True)
    assert await store.delete("user:a", "t1") is True
    fake.fault("DELETE", "sessions/{id}/", after_apply=True)
    await saver.adelete_thread("t1")
    assert fake.calls["DELETE /api/v2/memory/{id}/sessions/{id}/"] == 5  # each of the two twice, and the title
    assert fake.live("//da-thread/") == [] and fake.live("//da-ckpt/") == []
    assert "t1" not in saver._logs
    await memory.aclose()


async def test_each_request_sends_the_current_app_token(fake, monkeypatch):
    tokens = iter(["startup", "renewed"])
    monkeypatch.setattr("backend.config.workload_token", lambda: next(tokens))
    seen: list[str] = []

    async def record(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["authorization"])
        return await fake.transport.handle_async_request(request)

    memory = MemoryContext(fake_settings(datarobot_api_token=""), transport=httpx.MockTransport(record))
    await memory.space()
    assert seen == ["Bearer renewed"]
