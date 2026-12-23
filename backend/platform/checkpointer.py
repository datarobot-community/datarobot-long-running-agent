"""LangGraph checkpointer backed by the DataRobot Memory Service.

LangGraph's own ``InMemorySaver`` does all checkpoint logic (versions, pending writes,
``DeltaChannel`` history walks); this subclass makes it durable and shareable across
replicas. Every record ``InMemorySaver`` stores (checkpoint, channel blob, pending write)
is also appended to an event log: one ``CheckpointLog`` memory session per LangGraph
thread. Before each read the thread's log is replayed from where this process last left
off, so a replica that never saw a thread (or a restarted one) rebuilds it, and one that
did only fetches the new tail.

Why a log instead of one memory session per checkpoint: deepagents keeps ``messages`` in a
``DeltaChannel``, so restoring state walks the parent chain (up to 50 checkpoints between
snapshots). Per-checkpoint storage would cost several sequential HTTP calls per ancestor
on every turn; the log costs one page per 100 records, and usually one call per turn.
For the same reason nothing is pruned: dropping ancestors would break delta replay, and
delta channels keep each checkpoint small.

Within one run this process is the thread's only writer, so ``run_scope`` lets each read
sync a thread at most once per run (including "no log yet"). Appends advance ``applied``
from the sequence ids the service returns (per-session, contiguous from 0, equal to the
list offset), so the next run doesn't re-download what this process wrote.

Only the async API is durable; the sync methods inherited from ``InMemorySaver`` touch
the in-process cache alone.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections import OrderedDict
from collections.abc import AsyncIterator, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, cast, override

from datarobot.application_utils.persistence import DRMemoryNotFoundError
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    DeltaChannelHistory,
)
from langgraph.checkpoint.memory import InMemorySaver

from . import telemetry
from .memory import (
    CheckpointLog,
    CheckpointRecord,
    MemoryContext,
    create_or_adopt,
    find,
    iter_events,
    post_records,
    short_hash,
)

logger = logging.getLogger(__name__)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _typed(value: list[str]) -> tuple[str, bytes]:
    return value[0], base64.b64decode(value[1])


@dataclass
class RunScope:
    synced: set[str] = field(default_factory=set)  # threads read from the log during this run
    created: set[str] = field(default_factory=set)  # threads whose log this run created
    stamp: Mapping[str, Any] = field(default_factory=dict)  # core.storage.stamp, on every checkpoint record of the run


_run_scope: ContextVar[RunScope | None] = ContextVar("checkpoint_run_scope", default=None)


@dataclass
class _ThreadLog:
    session: CheckpointLog | None = None
    applied: int = 0  # next log sequence id to replay (= events already in the in-memory saver)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    parts: dict[str, list[str | None]] = field(default_factory=dict)  # partially read records


class MemoryCheckpointStore(InMemorySaver):
    def __init__(self, memory: MemoryContext, *, cached_threads: int = 256, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._memory = memory
        self._cached_threads = cached_threads
        self._logs: OrderedDict[str, _ThreadLog] = OrderedDict()

    # ── log bookkeeping ──────────────────────────────────────────────────

    def _log(self, thread_id: str) -> _ThreadLog:
        log = self._logs.get(thread_id)
        if log is None:
            log = self._logs[thread_id] = _ThreadLog()
        self._logs.move_to_end(thread_id)
        while len(self._logs) > self._cached_threads:
            evicted, _ = self._logs.popitem(last=False)
            InMemorySaver.delete_thread(self, evicted)
        return log

    def _forget(self, thread_id: str) -> None:
        """Drop a thread from the process cache; the next read replays it from the log."""
        self._logs.pop(thread_id, None)
        InMemorySaver.delete_thread(self, thread_id)
        if (scope := _run_scope.get()) is not None:
            scope.synced.discard(thread_id)

    @staticmethod
    @contextmanager
    def run_scope(stamp: Mapping[str, Any] | None = None) -> Generator[RunScope]:
        """Mark one agent run: reads sync each thread from the log once, not before every read.

        Only valid while nothing else writes the run's thread, which already holds for
        LangGraph threads (two concurrent runs on one thread would fork its history).
        """
        scope = RunScope(stamp=stamp or {})
        token = _run_scope.set(scope)
        try:
            yield scope
        finally:
            try:
                _run_scope.reset(token)
            except ValueError:  # finalized from another context; the scope dies with it
                pass

    @staticmethod
    def _log_key(thread_id: str) -> str:
        return short_hash(thread_id, length=64)

    async def _find_session(self, thread_id: str) -> CheckpointLog | None:
        return await find(CheckpointLog, await self._memory.space(), log_key=self._log_key(thread_id))

    async def _sync(self, thread_id: str) -> None:
        """Replay log events this process has not applied yet."""
        with telemetry.timed_persistence("checkpoint_sync"):
            await self._sync_log(thread_id)

    async def _sync_log(self, thread_id: str) -> None:
        scope = _run_scope.get()
        if scope is not None and thread_id in scope.synced and thread_id in self._logs:
            self._logs.move_to_end(thread_id)
            return
        log = self._log(thread_id)
        async with log.lock:
            if log.session is None:
                log.session = await self._find_session(thread_id)
            if log.session is not None:
                count = 0
                async for event in iter_events(CheckpointRecord, log.session, offset=log.applied):
                    self._apply(thread_id, log, event)
                    # By sequence id, not count: an append may have advanced it meanwhile.
                    log.applied = max(log.applied, event.sequence_id + 1)
                    count += 1
                if count:
                    logger.debug("Replayed %d checkpoint log events for thread %s", count, thread_id)
            if scope is not None:
                scope.synced.add(thread_id)

    def _apply(self, thread_id: str, log: _ThreadLog, event: CheckpointRecord) -> None:
        if event.parts > 1:
            parts = log.parts.setdefault(event.record_id, [None] * event.parts)
            parts[event.part] = event.content
            if any(p is None for p in parts):
                return
            content = "".join(cast("list[str]", parts))  # no None left (checked above)
            del log.parts[event.record_id]
        else:
            content = event.content
        record = json.loads(content)
        kind, ns = record[0], record[1]
        if kind == "blob":
            _, _, channel, version, value = record
            self.blobs[(thread_id, ns, channel, version)] = _typed(value)
        elif kind == "checkpoint":
            _, _, checkpoint_id, checkpoint, metadata, parent = record
            self.storage[thread_id][ns][checkpoint_id] = (_typed(checkpoint), _typed(metadata), parent)
        elif kind == "write":
            _, _, checkpoint_id, task_id, idx, channel, value, task_path = record
            writes = self.writes[(thread_id, ns, checkpoint_id)]
            if idx >= 0 and (task_id, idx) in writes:
                return  # same rule as InMemorySaver.put_writes: regular writes are write-once
            writes[(task_id, idx)] = (task_id, channel, _typed(value), task_path)

    async def _append(self, thread_id: str, records: list[list[Any]]) -> None:
        with telemetry.timed_persistence("checkpoint_append"):
            await self._append_log(thread_id, records)

    async def _append_log(self, thread_id: str, records: list[list[Any]]) -> None:
        log = self._log(thread_id)
        if log.session is None:
            # A run's first appends are concurrent tasks; create the log once.
            async with log.lock:
                if log.session is None:
                    space = await self._memory.space()
                    # Creates the log, or adopts it if another replica just did (dedup key).
                    log.session, created = await create_or_adopt(CheckpointLog, space, log_key=self._log_key(thread_id))
                    if created and (scope := _run_scope.get()) is not None:
                        scope.created.add(thread_id)
        mark = scope.stamp if (scope := _run_scope.get()) is not None else {}
        for posted in await post_records(CheckpointRecord, log.session, records, lambda r: {"kind": r[0], **mark}):
            self._advance(log, posted)

    @staticmethod
    def _advance(log: _ThreadLog, posted: list[Any]) -> None:
        """Count our own appended records as replayed (they are already in memory), but only
        when they directly follow what was replayed; after a gap the next sync fetches both."""
        if posted and posted[0].sequence_id == log.applied:
            log.applied = posted[-1].sequence_id + 1

    # ── reads: replay the log tail, then let InMemorySaver answer ────────

    @override
    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        await self._sync(config["configurable"]["thread_id"])
        return self.get_tuple(config)

    @override
    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        if config is not None:
            await self._sync(config["configurable"]["thread_id"])
        for item in self.list(config, filter=filter, before=before, limit=limit):
            yield item

    @override
    async def aget_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, DeltaChannelHistory]:
        await self._sync(config["configurable"]["thread_id"])
        return self.get_delta_channel_history(config=config, channels=channels)

    # ── writes: update InMemorySaver, then append what it stored ─────────

    @override
    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        thread_id = config["configurable"]["thread_id"]
        ns = config["configurable"]["checkpoint_ns"]
        result = self.put(config, checkpoint, metadata, new_versions)
        records: list[list[Any]] = []
        for channel, version in new_versions.items():
            value_type, value = self.blobs[(thread_id, ns, channel, version)]
            records.append(["blob", ns, channel, version, [value_type, _b64(value)]])
        (c_type, c_bytes), (m_type, m_bytes), parent = self.storage[thread_id][ns][checkpoint["id"]]
        records.append(["checkpoint", ns, checkpoint["id"], [c_type, _b64(c_bytes)], [m_type, _b64(m_bytes)], parent])
        try:
            await self._append(thread_id, records)
        except BaseException:
            self._forget(thread_id)  # the cache must never get ahead of the durable log
            raise
        return result

    @override
    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = config["configurable"]["thread_id"]
        ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]
        self.put_writes(config, writes, task_id, task_path)
        stored = self.writes[(thread_id, ns, checkpoint_id)]
        records: list[list[Any]] = []
        for idx, (channel, _) in enumerate(writes):
            key = (task_id, WRITES_IDX_MAP.get(channel, idx))
            _, _, (value_type, value), _ = stored[key]
            records.append(["write", ns, checkpoint_id, task_id, key[1], channel, [value_type, _b64(value)], task_path])
        try:
            await self._append(thread_id, records)
        except BaseException:
            self._forget(thread_id)
            raise

    @override
    async def adelete_thread(self, thread_id: str) -> None:
        session = self._logs[thread_id].session if thread_id in self._logs else None
        session = session or await self._find_session(thread_id)
        if session is not None:
            try:
                await session.delete()
            except DRMemoryNotFoundError:  # already gone, e.g. a retried DELETE that had applied
                pass
        self._forget(thread_id)


# The runner marks every run with it; other checkpoint savers ignore the mark.
run_scope = MemoryCheckpointStore.run_scope
