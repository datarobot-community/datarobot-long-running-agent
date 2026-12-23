"""``core.storage.ThreadStore`` in the DataRobot Memory Service: run record, chat history and
the latest run's event log.

The agent's state of record is the LangGraph checkpoint (see ``checkpointer.py``). After
every run the AG-UI ``MESSAGES_SNAPSHOT`` (the conversation as the browser sees it) is
mirrored here as one ``message`` event per message, so the Memory Service holds a readable,
append-mostly chat log, the thread list is two range queries per user, and reopening a
thread needs no checkpoint replay. Only new or changed messages are written.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

from datarobot.application_utils.persistence import SYSTEM_PARTICIPANT, DRMemoryNotFoundError

from core.storage import Parked, RunBusy, RunRecord, VersionMismatch, content, stamp

from .doc_store import MemoryDocStore
from .memory import (
    MemoryContext,
    RunEvent,
    RunLog,
    ThreadMessage,
    ThreadSession,
    all_events,
    batched,
    cas_patch,
    create_or_adopt,
    find,
    iter_events,
    post_records,
    short_hash,
)

logger = logging.getLogger(__name__)

DEFAULT_TITLE = "New chat"
TITLE = "title"  # the namespace of the title documents, each named by its session's id
PAUSE = "interrupt"  # the role of the ThreadMessage that holds a pause's interrupts
_PREVIEW_CHARS = 2_000
# A live run refreshes ``heartbeat_at`` this often, and sees a cancel mark at the latest one beat
# later; a ``running`` record whose heartbeat is older than STALE_AFTER intervals reads as
# ``stale`` (its process likely died).
HEARTBEAT_SECONDS = 5.0
STALE_AFTER = 9


def thread_key(scope: str, thread_id: str) -> str:
    """Storage key for a user's thread; also the LangGraph thread id, so threads can't cross users."""
    return short_hash(scope, thread_id, length=64)


def scope_key(scope: str) -> str:
    return short_hash(scope)


def _log_key(scope: str, thread_id: str, run_id: str) -> str:
    return short_hash(scope, thread_id, run_id, length=64)


def _join(events: list[RunEvent]) -> Iterator[tuple[dict[str, Any], int]]:
    """Whole AG-UI events from log events in sequence order, each with the offset after it.
    Stops at an event still missing a part: one writer posts an event's parts in order, so
    a missing part can only be at the end. A write that failed part way is sent again from
    part 0, so a new part 0 replaces the parts before it."""
    parts: list[RunEvent] = []
    for event in events:
        if event.part == 0:
            parts = []
        if event.part != len(parts):
            return
        parts.append(event)
        if len(parts) == event.parts:
            yield json.loads("".join(p.content for p in parts)), event.sequence_id + 1
            parts = []


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _preview(message: dict[str, Any]) -> str:
    """Human-readable event ``content`` (must be non-empty); the full message lives in the body."""
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    text = content if isinstance(content, str) and content.strip() else ""
    if not text and message.get("toolCalls"):
        text = "tool calls: " + ", ".join(tc.get("function", {}).get("name", "?") for tc in message["toolCalls"])
    return f"[{message.get('role', '?')}] {text}"[:_PREVIEW_CHARS]


def _title_from(messages: list[dict[str, Any]]) -> str | None:
    for m in messages:
        if m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].strip():
            content: str = m["content"]
            text = " ".join(content.split())
            return text[:60] + ("…" if len(text) > 60 else "")
    return None


def _new_event(message_id: str, message: dict[str, Any], mark: dict[str, Any]) -> dict[str, Any]:
    user = message.get("role") == "user"
    return {
        "content": _preview(message),
        "emitter_type": "user" if user else "agent",
        "emitter_id": SYSTEM_PARTICIPANT if user else None,
        "message_id": message_id,
        "message": message,
        **mark,
    }


@dataclass
class MemoryRun(RunRecord):
    """``RunRecord`` with the thread session, so later writes need no lookup.

    ``stored`` is the thread's message events when the run created the session (only its
    input), so the end save needs neither the lookup nor the event read; ``None`` means
    read them as usual.
    """

    session: ThreadSession | None = None
    stored: dict[str, ThreadMessage] | None = None
    log: RunLog | None = None  # the run's event log, once its first append created it


def interrupt_reasons(interrupts: list[dict[str, Any]] | None) -> list[str]:
    """The distinct AG-UI ``reason`` values of stored or pending interrupts."""
    return sorted({str(i.get("reason") or "unknown") for i in interrupts or []})


def _ids(interrupts: list[dict[str, Any]] | None) -> list[str]:
    return [str(i.get("id") or "") for i in interrupts or []]


def _pending(session: ThreadSession, events: list[ThreadMessage]) -> list[dict[str, Any]] | None:
    """The newest pause with the record's ids: one that a replica posted after it lost the thread is never shown."""
    for event in reversed(events):
        if event.message.get("role") == PAUSE and _ids(event.message[PAUSE]) == session.interrupt_ids:
            return event.message[PAUSE]
    return session.interrupt


def _untitled(session: ThreadSession) -> bool:
    return not session.titled and session.title in ("", DEFAULT_TITLE)


def _shown_title(session: ThreadSession, doc: dict[str, Any] | None) -> str:
    title: str = doc["title"] if doc else session.title
    return title or DEFAULT_TITLE


def run_status(session: ThreadSession, now: datetime | None = None) -> str | None:
    """The record's status, with ``stale`` for a ``running`` run whose heartbeat has lapsed.

    ``stale`` means the process stopped refreshing the record, not that the run failed.
    Only the next start acts on it, taking the thread over (a sweeper is the platform's part).
    """
    if session.status != "running":
        return session.status or None
    try:
        beat = datetime.fromisoformat(session.heartbeat_at)
    except ValueError:
        return "stale"
    age = ((now or datetime.now(UTC)) - beat).total_seconds()
    return "stale" if age > STALE_AFTER * HEARTBEAT_SECONDS else "running"


def run_view(session: ThreadSession, interrupt: list[dict[str, Any]] | None) -> dict[str, Any]:
    """The run record as the status route returns it."""
    return {
        "thread_id": session.thread_id,
        "status": run_status(session),
        "run_id": session.run_id or None,
        "owner": session.owner or None,
        "started_at": session.started_at or None,
        "heartbeat_at": session.heartbeat_at or None,
        "finished_at": session.finished_at or None,
        "error_type": session.error_type or None,
        "interrupt": interrupt,
        "resumed": session.resumed,
        "agent_version": session.agent_version or None,
        "version_mismatch": session.version_mismatch,
    }


class _Unchanged(Exception):
    """Raised by a ``cas_patch`` update function to write nothing; carries the session it read."""

    def __init__(self, session: ThreadSession) -> None:
        self.session = session


def _input_message(messages: list[dict[str, Any]], known: list[str]) -> dict[str, Any] | None:
    """The run's new user message: the last message, if it is a user message not yet stored."""
    if messages and messages[-1].get("role") == "user" and messages[-1].get("id") not in known:
        return messages[-1]
    return None


class MemoryThreadStore:
    def __init__(self, memory: MemoryContext) -> None:
        self._memory = memory
        self._docs = MemoryDocStore(memory)

    async def _find(self, scope: str, thread_id: str) -> ThreadSession | None:
        return await find(ThreadSession, await self._memory.space(), thread_key=thread_key(scope, thread_id))

    async def ensure_thread(self, scope: str, thread_id: str, title: str | None = None) -> dict[str, Any]:
        """Create the thread session if missing (idempotent via the dedup key), and title one that has no title."""
        session, created = await self._create(scope, thread_id)
        if title and title != DEFAULT_TITLE and _untitled(session):
            doc: dict[str, Any] | None = await self._add_title(scope, session, title)
        else:
            doc = None if created else await self._docs.get(TITLE, scope, session.id)
        return {"thread_id": session.thread_id, "title": _shown_title(session, doc)}

    # TODO(ALIFE-3556): tech debt. ``_put_title``, ``_add_title``, ``_drop_title`` and ``ThreadSession.titled`` only
    # keep a title in step with its thread when a write between them fails. Remove them once the Memory Service
    # writes several records in one transaction (INF-5192).
    async def _put_title(self, scope: str, session: ThreadSession, title: str, run_id: str = "") -> dict[str, Any]:
        data = content(session.thread_id, run_id, scope, title=title)
        return await self._docs.put(TITLE, scope, session.id, data, replace=False)

    async def _add_title(self, scope: str, session: ThreadSession, title: str, run_id: str = "") -> dict[str, Any]:
        """Title a thread that has none. Returns the stored title, which is another writer's if that one was first."""
        doc = await self._put_title(scope, session, title, run_id)
        try:
            await session.patch(titled=True)
        except DRMemoryNotFoundError:  # deleted meanwhile
            await self._drop_title(scope, session)
        except Exception as exc:  # the next save marks it
            logger.warning("Title of thread %s not marked: %s", session.thread_id, type(exc).__name__)
        return doc

    async def _drop_title(self, scope: str, session: ThreadSession) -> None:
        """Delete a deleted thread's title. One that can't be deleted stays stored, and is never shown."""
        try:
            await self._docs.delete(TITLE, scope, session.id)
        except Exception as exc:
            logger.warning(
                "Title document %s of deleted thread %s not deleted: %s",
                session.id,
                session.thread_id,
                type(exc).__name__,
            )

    async def _interrupts(self, session: ThreadSession) -> list[dict[str, Any]] | None:
        """What the thread waits on, None also when it can't be read: a status or a resume goes on without it."""
        try:
            if not session.interrupt_ids:
                return session.interrupt
            # A pause follows its turn's messages, unless a later save that failed or lost the thread deleted some.
            tail = await all_events(ThreadMessage, session, len(session.message_order))
            return _pending(session, tail) or _pending(session, await all_events(ThreadMessage, session))
        except Exception as exc:
            logger.warning("Interrupts of thread %s not read: %s", session.thread_id, type(exc).__name__)
            return None

    async def _parked(self, session: ThreadSession, now: datetime) -> Parked:
        try:
            seconds: float | None = max(0.0, (now - datetime.fromisoformat(session.finished_at)).total_seconds())
        except ValueError:
            seconds = None
        return Parked(interrupt_reasons(await self._interrupts(session)) or ["unknown"], seconds, session.trace_origin)

    async def _create(self, scope: str, thread_id: str, **fields: Any) -> tuple[ThreadSession, bool]:
        space = await self._memory.space()
        return await create_or_adopt(
            ThreadSession,
            space,
            scope_key=scope_key(scope),
            thread_key=thread_key(scope, thread_id),
            thread_id=thread_id,
            updated_at=_now(),
            participants=[SYSTEM_PARTICIPANT],
            **fields,
        )

    async def _patch(self, scope: str, thread_id: str, session: ThreadSession, **fields: Any) -> ThreadSession:
        return await cas_patch(session, lambda: self._find(scope, thread_id), fields)

    async def _patch_run(
        self, run: MemoryRun, session: ThreadSession, *, while_running: dict[str, Any] | None = None, **fields: Any
    ) -> ThreadSession | None:
        """Patch ``run``'s record; None, writing nothing, when the thread was deleted or another run
        holds the record (it took a stale record over, or started after this run's end and a
        retried end write re-read it). ``while_running`` is left out when the record has ended: a save
        whose answer was lost had applied."""

        def own(current: ThreadSession) -> dict[str, Any]:
            if (current.run_id, current.started_at) != (run.run_id, session.started_at):
                raise _Unchanged(current)
            return fields | (while_running or {}) if current.status == "running" else fields

        try:
            run.session = await cas_patch(session, lambda: self._find(run.scope, run.thread_id), own)
        except _Unchanged as other:
            logger.warning(
                "Run %s on thread %s: run %s holds the record, not written",
                run.run_id,
                run.thread_id,
                other.session.run_id,
            )
            return None
        except DRMemoryNotFoundError:
            logger.warning("Run %s on thread %s: the thread was deleted, not written", run.run_id, run.thread_id)
            return None
        return run.session

    async def start_run(
        self,
        scope: str,
        thread_id: str,
        run_id: str,
        messages: list[dict[str, Any]],
        resumed: list[dict[str, Any]] | None = None,
        *,
        version: str = "",
        refuse_mismatch: bool = False,
        trace_origin: str = "",
    ) -> MemoryRun:
        """Record a run at submission, before the agent starts.

        Sets the record to ``running`` and posts the run's new user message as a message
        event, so accepted input is durable before the first checkpoint. The end ``save``
        matches it by id and doesn't write it again. A resume carries no message; its
        answers (``resumed``) go into the record instead.

        ``version`` is the agent version the run starts under. On a thread paused under
        another version the record gets ``version_mismatch``, or, with
        ``refuse_mismatch``, ``VersionMismatch`` is raised and nothing is written.

        While the record is ``running`` (not stale), ``RunBusy`` is raised and nothing is
        written. The check runs on every read the record write is based on, the adopted
        session of a create that lost to another included, so of concurrent starts on any
        replica exactly one wins.

        ``trace_origin`` is the run's traceparent. A resume of a paused thread keeps the
        stored one instead, so it names the durable run's first segment, and the
        returned record's ``parked`` says what the thread was waiting on.
        """
        started = datetime.now(UTC)
        now = started.isoformat()
        record: dict[str, Any] = {
            "status": "running",
            "run_id": run_id,
            "owner": scope,
            "started_at": now,
            "heartbeat_at": now,
            "finished_at": "",
            "error_type": "",
            "resumed": resumed,
            "agent_version": version,
            "version_mismatch": None,
            "cancel_run_id": "",  # an ended run's mark is spent: a run reusing its id isn't stopped
        }
        session = await self._find(scope, thread_id)
        if (
            session is not None
            and session.status == "paused"
            and version
            and session.agent_version not in ("", version)
        ):
            if refuse_mismatch:
                raise VersionMismatch(session.agent_version, version)
            record["version_mismatch"] = {"from": session.agent_version, "to": version}
        parked = await self._parked(session, started) if session is not None and session.status == "paused" else None
        record["trace_origin"] = (parked and parked.trace_origin) or trace_origin
        new = _input_message(messages, session.message_order if session else [])
        stored: dict[str, ThreadMessage] | None = None
        created = False

        def claim(current: ThreadSession) -> dict[str, Any]:
            if (current.run_id, current.started_at) == (run_id, now):
                raise _Unchanged(current)  # this call's own write: a PATCH that applied, then was retried
            if run_status(current) == "running":
                raise RunBusy(thread_id)
            return record

        if session is None:
            session, created = await self._create(scope, thread_id, **record)
            if created and (title := _title_from([new] if new else [])):
                try:
                    await self._put_title(scope, session, title, run_id)
                    session.titled = True  # stored by the record's next write, or after a conflict by the next save
                except Exception as exc:  # the run's save writes it
                    logger.warning("Title of thread %s not written: %s", thread_id, type(exc).__name__)
        if not created:
            try:
                session = await cas_patch(session, lambda: self._find(scope, thread_id), claim)
            except _Unchanged as own:
                session = own.session
        if new is not None:
            try:
                event = _new_event(str(new["id"]), new, stamp(thread_id, run_id, scope))
                posted = await ThreadMessage.post_batch(session=session, events=[event])
            except Exception as exc:
                if created and isinstance(exc, DRMemoryNotFoundError):  # deleted meanwhile
                    await self._drop_title(scope, session)
                    session.titled = False  # with the title gone, the run's end must not mark it as stored
                # No run will end this record: end it here, or the thread reads busy until stale.
                try:
                    run = MemoryRun(scope, thread_id, run_id, session=session)
                    await self._patch_run(
                        run, session, status="error", error_type=type(exc).__name__, finished_at=_now()
                    )
                except Exception as end:  # the post's error is the one to raise
                    logger.warning("Run record on thread %s not ended: %s", thread_id, type(end).__name__)
                raise
            if created:
                stored = {e.message_id: e for e in cast(list[ThreadMessage], posted)}
        elif created:
            stored = {}
        return MemoryRun(scope, thread_id, run_id, parked, record["version_mismatch"], session, stored)

    @staticmethod
    def _own(run: RunRecord) -> tuple[MemoryRun, ThreadSession]:
        if not isinstance(run, MemoryRun) or run.session is None:
            raise TypeError("not a run record from this store")
        return run, run.session

    async def heartbeat(self, run: RunRecord) -> bool:
        """Refresh the record's ``heartbeat_at``, so a reader can tell running from stale. True
        when the record asks this run to stop, holds another run or is gone."""
        run, session = self._own(run)
        # A cancel mark bumps the record's version, so it arrives through this patch's conflict re-read.
        patched = await self._patch_run(run, session, heartbeat_at=_now())
        # None: the thread is gone or taken over. A run without an id has no mark to read.
        return patched is None or (run.run_id != "" and patched.cancel_run_id == run.run_id)

    async def request_cancel(self, scope: str, thread_id: str, run_id: str = "") -> bool:
        """Mark ``run_id`` (default: the run the record shows) to stop, if the record holds it
        and it is still ``running``. Checked on every read the mark is based on, so a run that
        replaced the target meanwhile is never marked."""
        session = await self._find(scope, thread_id)
        if session is None or not (target := run_id or session.run_id):  # no thread, or a run without an id
            return False

        def mark(current: ThreadSession) -> dict[str, Any]:
            if current.run_id != target or run_status(current) != "running":
                raise _Unchanged(current)  # another run, or that run is over
            return {"cancel_run_id": target}

        try:
            await cas_patch(session, lambda: self._find(scope, thread_id), mark)
        except _Unchanged, DRMemoryNotFoundError:  # not that run, or the thread was deleted meanwhile
            return False
        return True

    async def finish_run(self, run: RunRecord, status: str, error_type: str = "") -> None:
        """End the record without a history save: ``error``, ``cancelled``, or a finished run
        whose save failed. ``error_type`` is an exception type or error code, never a message."""
        run, session = self._own(run)
        fields: dict[str, Any] = {"status": status, "error_type": error_type, "finished_at": _now()}
        # A save that failed left the interrupts of an earlier, answered pause.
        clear = {"interrupt_ids": [], "interrupt": None} if status in ("completed", "paused") else {}
        await self._patch_run(run, session, while_running=clear, **fields)

    async def append_events(self, run: RunRecord, events: list[dict[str, Any]]) -> None:
        run, _ = self._own(run)
        if not events:
            return
        if run.log is None:
            space = await self._memory.space()
            run.log, created = await create_or_adopt(
                RunLog,
                space,
                thread_key=thread_key(run.scope, run.thread_id),
                log_key=_log_key(run.scope, run.thread_id, run.run_id),
            )
            if created:
                await self._drop_logs(run.scope, run.thread_id, keep=run.log.log_key)
        await post_records(RunEvent, run.log, events, lambda _: stamp(run.thread_id, run.run_id, run.scope))

    async def read_events(
        self, scope: str, thread_id: str, run_id: str, after: int = 0
    ) -> tuple[list[dict[str, Any]], int]:
        """The cursor is a sequence id in the run's log, past the last whole event read."""
        space = await self._memory.space()
        log = await find(RunLog, space, log_key=_log_key(scope, thread_id, run_id))
        if log is None:
            return [], after
        events = sorted([e async for e in iter_events(RunEvent, log, offset=after)], key=lambda e: e.sequence_id)
        out: list[dict[str, Any]] = []
        for event, end in _join(events):
            out.append(event)
            after = end
        return out, after

    async def _drop_logs(self, scope: str, thread_id: str, keep: str = "") -> None:
        """Delete the thread's run logs except ``keep``: only the latest run keeps its log."""
        space = await self._memory.space()
        logs = cast(list[RunLog], await RunLog.list(space, thread_key=thread_key(scope, thread_id)))
        for log in logs:
            if log.log_key != keep:
                try:
                    await log.delete()
                except DRMemoryNotFoundError:  # another writer got there first
                    pass

    async def run_record(self, scope: str, thread_id: str) -> dict[str, Any] | None:
        session = await self._find(scope, thread_id)
        if session is None:
            return None
        live = run_status(session) == "running"  # then it is polled, and its interrupts are being answered
        return run_view(session, None if live else await self._interrupts(session))

    async def save(
        self,
        scope: str,
        thread_id: str,
        messages: list[dict[str, Any]],
        interrupt: list[dict[str, Any]] | None,
        *,
        new_thread: bool = False,
        run: RunRecord | None = None,
    ) -> None:
        """Mirror a run's final AG-UI messages (wire format) and pending interrupts.

        ``run`` is the record ``start_run`` wrote: its session is reused (no lookup), and the
        record is finished in the same patch, as ``paused`` when interrupts are pending and
        ``completed`` otherwise.

        ``new_thread`` is a hint that no session exists yet (this run created the thread's
        checkpoint log): skip the lookup and create the session. If the session existed
        after all (e.g. created through the threads API), it is adopted and updated as usual.
        """
        order = [str(m.get("id") or f"idx-{i}") for i, m in enumerate(messages)]
        finish: dict[str, Any] = {}
        session: ThreadSession | None
        if run is not None:
            finish = {"status": "paused" if interrupt else "completed", "finished_at": _now()}
            run, session = self._own(run)
        else:
            session = None if new_thread else await self._find(scope, thread_id)
        run_id = run.run_id if run is not None else ""
        mark = stamp(thread_id, run_id, scope)
        stored = run.stored if run is not None else None
        if session is None:
            session, created = await self._create(scope, thread_id)
            stored = {} if created else None
        if stored is None:
            events = await all_events(ThreadMessage, session)
            stored = {e.message_id: e for e in events if e.message.get("role") != PAUSE}

        to_post: list[dict[str, Any]] = []
        to_patch: list[tuple[Any, dict[str, Any]]] = []
        for message_id, message in zip(order, messages, strict=True):
            existing = stored.get(message_id)
            if existing is None:
                to_post.append(_new_event(message_id, message, mark))
            elif json.dumps(existing.message, sort_keys=True) != json.dumps(message, sort_keys=True):
                to_patch.append((existing, {"content": _preview(message), "message": message, **mark}))

        for chunk in batched(to_post):
            await ThreadMessage.post_batch(session=session, events=chunk)
        for chunk in batched(to_patch):
            await ThreadMessage.patch_batch(session=session, updates=chunk)
        for message_id in set(stored) - set(order):
            if "subagent" in (stored[message_id].message or {}):
                # An attributed subagent's message from an earlier run (see AgentRunner._run):
                # later snapshots no longer carry it, but the tool call it answers is still
                # in the thread. Kept, unlisted; history() returns it after the listed ones.
                continue
            try:
                await stored[message_id].delete()
            except DRMemoryNotFoundError:  # already gone, e.g. a retried DELETE that had applied
                pass
        # TODO(ALIFE-3556): write the messages, the pause and the record in one transaction.
        if interrupt:  # on its own: a pause too large for an event must not take the messages with it
            pause = _new_event("", {"role": PAUSE, PAUSE: interrupt}, mark)
            await ThreadMessage.post_batch(session=session, events=[pause])

        fields: dict[str, Any] = {"message_order": order, "interrupt_ids": _ids(interrupt), "updated_at": _now()}
        fields |= {"interrupt": None, **finish}  # clears a pause of layout 0
        if run is not None:
            patched = await self._patch_run(run, session, **fields)
        else:
            patched = await self._patch(scope, thread_id, session, **fields)
        # From the patched record: a run that lost the thread must not title it. A rename made meanwhile is kept.
        if patched and _untitled(patched) and (title := _title_from(messages)):
            try:
                await self._add_title(scope, patched, title, run_id)
            except Exception as exc:  # the next save writes it
                logger.warning("Title of thread %s not written: %s", thread_id, type(exc).__name__)
        logger.debug(
            "Saved thread %s: %d posted, %d patched, %d messages total",
            thread_id,
            len(to_post),
            len(to_patch),
            len(order),
        )

    async def history(self, scope: str, thread_id: str) -> dict[str, Any]:
        session = await self._find(scope, thread_id)
        if session is None:
            return {"messages": [], "interrupt": None, "state": None}
        events = await all_events(ThreadMessage, session)
        by_id = {e.message_id: e.message for e in events if e.message.get("role") != PAUSE}
        ordered = [by_id.pop(mid) for mid in session.message_order if mid in by_id]
        # Unlisted stragglers, once each (a retried batch POST can store a message twice).
        ordered += [by_id.pop(e.message_id) for e in events if e.message_id in by_id]
        return {"messages": ordered, "interrupt": _pending(session, events), "state": None}

    async def delete(self, scope: str, thread_id: str) -> bool:
        session = await self._find(scope, thread_id)
        if session is None:
            return False
        try:
            await session.delete()
        except DRMemoryNotFoundError:  # a retried DELETE whose first attempt had applied
            pass
        await self._drop_title(scope, session)  # after the record: a thread still listed keeps its title
        await self._drop_logs(scope, thread_id)
        return True

    async def list_threads(self, scope: str) -> list[dict[str, Any]]:
        space = await self._memory.space()
        # The base class's list() is typed as returning DRSession; on ThreadSession it returns ThreadSessions.
        sessions = cast(list[ThreadSession], await ThreadSession.list(space, scope_key=scope_key(scope)))
        titles = await self._docs.list(TITLE, scope)
        threads = [
            {
                "thread_id": s.thread_id,
                "title": _shown_title(s, titles.get(s.id)),
                "updated_at": s.updated_at or s.created_at,
                "pending_interrupt": bool(s.interrupt_ids or s.interrupt),
                "status": run_status(s),
            }
            for s in sessions
        ]
        return sorted(threads, key=lambda t: t["updated_at"], reverse=True)

    async def rename(self, scope: str, thread_id: str, title: str) -> bool:
        session = await self._find(scope, thread_id)
        if session is None:
            return False
        space = await self._memory.space()
        try:
            await self._docs.put(TITLE, scope, session.id, content(session.thread_id, "", scope, title=title))
        except DRMemoryNotFoundError:  # deleted meanwhile, its title too
            return False
        try:  # re-read by session id: a thread created again under this thread id isn't the one renamed
            fields = {"title": "", "titled": True, "updated_at": _now()}
            await cas_patch(session, lambda: find(ThreadSession, space, id=session.id), fields)
        except DRMemoryNotFoundError:  # deleted meanwhile
            await self._drop_title(scope, session)
            return False
        except Exception as exc:  # the title is stored, so the thread is renamed
            logger.warning("Rename of thread %s not marked on its record: %s", thread_id, type(exc).__name__)
        return True
