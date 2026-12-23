"""The storage interfaces. The runner and plugins reach storage only through these.

* ``CheckpointStore``: the agent's LangGraph state.
* ``DocStore``: small JSON documents for app features and plugins.
* ``ThreadStore``: a thread's run record, chat history and the latest run's event log.

``STORAGE`` picks the implementation; ``memory`` (the DataRobot Memory Service, in
``backend.platform``) is the only one. A new one passes
``tests/backend/platform/test_storage_contract.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver

# LangGraph's own interface, so its savers (Postgres among them) fit as they are. The graph
# compiles with it; the runner also calls ``adelete_thread``.
type CheckpointStore = BaseCheckpointSaver[str]


# The ``DocStore`` scope for documents not tied to a user; user scopes come from ``Caller.scope``.
APP_SCOPE = "app"

CONTENT = "content"  # the retention class of a content record: what a user or a tool wrote
LAYOUT_VERSION = 1  # a record without one reads as 0 and may hold content in its metadata


def stamp(thread_id: str, run_id: str, owner: str) -> dict[str, Any]:
    """The fields of every content record, next to its creation time."""
    return {
        "thread_id": thread_id,
        "run_id": run_id,
        "owner": owner,
        "retention_class": CONTENT,
        "layout_version": LAYOUT_VERSION,
    }


def content(thread_id: str, run_id: str, owner: str, **data: Any) -> dict[str, Any]:
    """``data`` as a content document. ``created_at`` is this write's: the service keeps a replaced one's first."""
    return {**stamp(thread_id, run_id, owner), "created_at": datetime.now(UTC).isoformat(), **data}


class DocStore(Protocol):
    """Small JSON documents by (namespace, scope, id), with compare-and-swap. ``patch`` is a
    JSON merge applied to a fresh read on every retry; ``take`` reads once: of concurrent
    callers, exactly one gets the document. ``backend.platform.doc_store.MemoryDocStore`` is
    the Memory Service one."""

    async def get(self, namespace: str, scope: str, doc_id: str) -> dict[str, Any] | None: ...
    async def put(self, namespace: str, scope: str, doc_id: str, data: dict[str, Any]) -> Any: ...
    async def delete(self, namespace: str, scope: str, doc_id: str) -> Any: ...
    async def patch(
        self,
        namespace: str,
        scope: str,
        doc_id: str,
        changes: dict[str, Any],
        *,
        finalize: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> dict[str, Any]: ...
    async def take(self, namespace: str, scope: str, doc_id: str) -> dict[str, Any] | None: ...
    async def list(self, namespace: str, scope: str) -> dict[str, dict[str, Any]]: ...


@dataclass
class Parked:
    """The paused record a resuming run replaced: why it waited, and for how long."""

    reasons: list[str]
    seconds: float | None  # None when the paused record has no usable finished_at
    trace_origin: str  # traceparent of the durable run's first segment, "" if unknown


@dataclass
class RunRecord:
    """A run's handle on its thread, from ``ThreadStore.start_run``. A store may subclass it
    to carry its own state between calls."""

    scope: str
    thread_id: str
    run_id: str
    parked: Parked | None = None  # set when the run resumes a paused thread
    version_mismatch: dict[str, str] | None = None  # {"from", "to"} agent versions


class VersionMismatch(Exception):
    """A run on a thread paused under another agent version, with ``RUN_VERSION_MISMATCH=refuse``."""

    def __init__(self, recorded: str, current: str) -> None:
        super().__init__(f"thread paused under agent version {recorded}, now {current}")
        self.recorded, self.current = recorded, current


class RunBusy(Exception):
    """A start on a thread whose latest run is still running, here or on another replica."""

    def __init__(self, thread_id: str) -> None:
        super().__init__(f"thread {thread_id} already has a run in progress")


class ThreadStore(Protocol):
    """Threads per user scope: the latest run's record, its event log, and the chat history as
    AG-UI messages.

    The record's statuses are ``running``, ``paused``, ``completed``, ``error``, ``cancelled``
    and ``interrupted`` (stopped by a shutdown); a ``running`` record whose heartbeat lapsed
    reads as ``stale``.
    """

    async def ensure_thread(self, scope: str, thread_id: str, title: str | None = None) -> dict[str, Any]:
        """Create the thread if missing, and title one that has no title. Returns ``{"thread_id", "title"}``."""
        ...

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
    ) -> RunRecord:
        """Record the run as ``running`` and store its new user message, before the agent
        starts. With ``refuse_mismatch``, raise ``VersionMismatch`` and write nothing.

        While the thread's record is ``running`` (not stale), raise ``RunBusy`` and write
        nothing: of concurrent starts on one thread, from any process, exactly one wins."""
        ...

    async def heartbeat(self, run: RunRecord) -> bool:
        """Refresh the record, so a reader can tell running from stale. True when the record
        asks this run to stop (``request_cancel``), holds another run or is gone (the thread was
        deleted). A run's writes (this, ``finish_run``, its ``save``) never touch a record that
        holds another run."""
        ...

    async def request_cancel(self, scope: str, thread_id: str, run_id: str = "") -> bool:
        """Ask the thread's run to stop, from any process: True when the record is ``running``
        (not stale) and holds ``run_id`` (default: the run it shows). False otherwise: no run yet,
        another run, or that run is over."""
        ...

    async def finish_run(self, run: RunRecord, status: str, error_type: str = "") -> None:
        """End the record without a history save. ``error_type`` is a type or code, never a message."""
        ...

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
        """Store the run's final messages and pending interrupts. With ``run``, also finish its
        record: ``paused`` if interrupts are pending, else ``completed``."""
        ...

    async def run_record(self, scope: str, thread_id: str) -> dict[str, Any] | None: ...

    async def append_events(self, run: RunRecord, events: list[dict[str, Any]]) -> None:
        """Append to the run's event log, in order. One writer per run. Events are AG-UI events
        as JSON, of any size. Only the thread's latest run keeps its log."""
        ...

    async def read_events(
        self, scope: str, thread_id: str, run_id: str, after: int = 0
    ) -> tuple[list[dict[str, Any]], int]:
        """The run's events from cursor ``after`` (0 is the start), and the cursor to read on from.
        Only whole events, even while an append is in flight; empty for an unknown run."""
        ...

    async def history(self, scope: str, thread_id: str) -> dict[str, Any]:
        """``{"messages", "interrupt", "state"}``; empty for a missing thread."""
        ...

    async def list_threads(self, scope: str) -> list[dict[str, Any]]:
        """Newest first: ``thread_id``, ``title``, ``updated_at``, ``pending_interrupt``, ``status``."""
        ...

    async def rename(self, scope: str, thread_id: str, title: str) -> bool: ...

    async def delete(self, scope: str, thread_id: str) -> bool: ...
