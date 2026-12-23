"""DataRobot Agentic Memory Service ("sessions API") models and helpers.

Layout inside one app-wide memory space:

* ``ThreadSession``     one session per (user scope, AG-UI thread): the chat history. Metadata
                        holds the message order, the ids of any pending interrupts, and the
                        record of the thread's latest run (see ``docs/concepts/runs.md``).
* ``ThreadMessage``     one ``message`` event per AG-UI message in that thread, and per pause.
* ``RunLog``            one session per run: the run's AG-UI events, ranged by its thread.
* ``RunEvent``          one ``status`` event per AG-UI event, split into parts when it is
                        over the 100k-character limit.
* ``CheckpointLog``     one session per LangGraph thread: the agent's durable state.
* ``CheckpointRecord``  append-only ``status`` events holding LangGraph checkpoints, channel
                        blobs and pending writes, split to fit the 100k-character limit.
"""

from __future__ import annotations

import hashlib
import http.cookiejar
import json
import re
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Annotated, Any, TypeVar, cast

import httpx
from datarobot.application_utils.persistence import (
    DRConcurrencyField,
    DRDeduplicationKey,
    DREvent,
    DRMemoryNotFoundError,
    DRMemoryServiceClient,
    DRMemorySpace,
    DRMemoryVersionConflictError,
    DRRangeKey,
    DRSession,
)

from core.storage import LAYOUT_VERSION

from ..config import Settings
from . import telemetry
from .resilience import RetryTransport

PAGE_SIZE = 100
BATCH_SIZE = 200
MAX_CONTENT_CHARS = 100_000
MAX_EVENT_FIELDS_BYTES = 65_536  # of JSON, non-ASCII escaped: an event's fields next to its content
# Limits ``post_records`` works within.
CHUNK_CHARS = MAX_CONTENT_CHARS - 1_000
BATCH_CHARS = 2_000_000
PATCH_RETRIES = 3


def short_hash(*parts: str, length: int = 32) -> str:
    """Stable lowercase hex key; safe for case-insensitive range keys and the 72-char dedup limit."""
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:length]


class ThreadSession(DRSession):
    __description_prefix__ = "da-thread"

    scope_key: Annotated[str, DRRangeKey]
    thread_key: Annotated[str, DRDeduplicationKey]
    rev: Annotated[int, DRConcurrencyField] = 0
    thread_id: str = ""
    title: str = ""  # layout 0 only, now a document (threads.TITLE)
    titled: bool = False  # its title document exists, so a save writes none
    updated_at: str = ""
    message_order: list[str] = []
    interrupt: list[dict[str, Any]] | None = None  # layout 0 only, now a ThreadMessage per pause
    interrupt_ids: list[str] = []
    nonce: str = ""  # see create_or_adopt
    layout_version: int = 0
    # The run record: the thread's latest run, written at submission and kept current.
    status: str = ""  # running | completed | paused | error | cancelled | interrupted
    run_id: str = ""
    owner: str = ""  # the caller scope that owns the run
    started_at: str = ""
    heartbeat_at: str = ""
    finished_at: str = ""
    error_type: str = ""  # the exception type only, never its message
    resumed: list[dict[str, Any]] | None = None  # a resume's answers: interruptId and status
    agent_version: str = ""  # the agent version the run started under (backend.server.run_version)
    version_mismatch: dict[str, str] | None = None  # {"from", "to"}: resumed under another version
    # W3C traceparent of the durable run's first segment, kept across pauses.
    trace_origin: str = ""
    cancel_run_id: str = ""  # the run a cancel from any replica asked to stop (request_cancel)


class ContentEvent(DREvent):
    """An event that holds content, with its ``stamp``."""

    thread_id: str = ""
    run_id: str = ""
    owner: str = ""
    retention_class: str = ""
    layout_version: int = 0


class ThreadMessage(ContentEvent, session=ThreadSession):
    __event_type__ = "message"

    message_id: str = ""
    message: dict[str, Any] = {}


class RunLog(DRSession):
    __description_prefix__ = "da-runlog"

    thread_key: Annotated[str, DRRangeKey]
    log_key: Annotated[str, DRDeduplicationKey]
    nonce: str = ""  # see create_or_adopt
    layout_version: int = 0


class RunEvent(ContentEvent, session=RunLog):
    __event_type__ = "status"

    record_id: str = ""  # groups the parts of one AG-UI event
    part: int = 0
    parts: int = 1


class CheckpointLog(DRSession):
    __description_prefix__ = "da-ckpt"

    log_key: Annotated[str, DRDeduplicationKey]
    nonce: str = ""  # see create_or_adopt
    layout_version: int = 0


class CheckpointRecord(ContentEvent, session=CheckpointLog):
    __event_type__ = "status"

    kind: str = ""  # "checkpoint" | "blob" | "write"
    record_id: str = ""  # groups the parts of one record
    part: int = 0
    parts: int = 1


# ── Shared ORM mechanics (ThreadStore, the checkpointer and MemoryDocStore all use these) ──

S = TypeVar("S", bound=DRSession)
E = TypeVar("E", bound=DREvent)


async def find(cls: type[S], space: DRMemorySpace, **key: Any) -> S | None:
    """Look a session up by its dedup key (one list call) or its ``id`` (one GET); ``None`` when there is none."""
    try:
        return cast(S, await cls.get(space, **key))  # the SDK's get() returns the base class
    except DRMemoryNotFoundError:
        return None


async def create_or_adopt(cls: type[S], space: DRMemorySpace, **fields: Any) -> tuple[S, bool]:
    """``cls.post`` (create, or adopt on a dedup conflict) that also says whether it created.

    The SDK hides the difference; a fresh nonce only survives in the response when this
    call's body was the one stored. Callers use it to skip lookups for brand-new sessions.
    ``cls`` must declare the metadata fields ``nonce: str`` and ``layout_version: int``.
    """
    nonce = uuid.uuid4().hex
    # The SDK's post() returns the base class.
    session = cast(S, await cls.post(space, nonce=nonce, layout_version=LAYOUT_VERSION, **fields))
    stored: str = getattr(session, "nonce")  # raises if ``cls`` lacks the field
    return session, stored == nonce


async def cas_patch(
    session: S,
    refetch: Callable[[], Awaitable[S | None]],
    update: Mapping[str, Any] | Callable[[S], Mapping[str, Any]],
    *,
    retries: int = PATCH_RETRIES,
) -> S:
    """Patch ``session`` under its ``If-Match`` version, re-reading and retrying on a conflict.

    ``update`` is either the fields to set, or a function of the current session that returns
    them; a function is re-run against every fresh read (including the first attempt), so a
    merge never overwrites a concurrent writer's change. The SDK resends every metadata field
    on each PATCH, which is why a stale session can't simply be retried as is.

    Returns the session that was patched, which is a new object after a conflict.
    Raises ``DRMemoryVersionConflictError`` after ``retries`` conflicts, and
    ``DRMemoryNotFoundError`` if the session disappears in between.
    """
    for attempt in range(retries):
        fields = update if isinstance(update, Mapping) else update(session)
        try:
            await session.patch(**fields)
            return session
        except DRMemoryVersionConflictError:
            if attempt == retries - 1:
                raise
            fresh = await refetch()
            if fresh is None:
                raise DRMemoryNotFoundError(
                    f"Session {session.id} disappeared during a patch", status_code=404
                ) from None
            session = fresh
    raise AssertionError("unreachable")


async def iter_events(event_cls: type[E], session: DRSession, offset: int = 0) -> AsyncIterator[E]:
    """Walk every event in a session from ``offset`` (the API caps pages at 100)."""
    while True:
        # The SDK's list() is typed as returning the base class; it returns ``event_cls`` instances.
        page = cast("list[E]", await event_cls.list(session=session, offset=offset, limit=PAGE_SIZE))
        for event in page:
            yield event
        if len(page) < PAGE_SIZE:
            return
        offset += len(page)


async def all_events(event_cls: type[E], session: DRSession, offset: int = 0) -> list[E]:
    events = [e async for e in iter_events(event_cls, session, offset)]
    events.sort(key=lambda e: e.sequence_id)
    return events


async def post_records(
    event_cls: type[E],
    session: DRSession,
    records: list[Any],
    fields: Callable[[Any], dict[str, Any]] | None = None,
) -> list[list[E]]:
    """Append JSON records to a session's events, in order; returns the posted events per batch.

    An event holds at most MAX_CONTENT_CHARS, so a larger record is split into parts of
    CHUNK_CHARS that share a ``record_id`` and carry ``part`` and ``parts``. A batch POST takes
    at most BATCH_SIZE events and BATCH_CHARS characters. ``fields`` adds event fields per record.
    """
    events: list[dict[str, Any]] = []
    for record in records:
        content = json.dumps(record, separators=(",", ":"))
        chunks = [content[i : i + CHUNK_CHARS] for i in range(0, len(content), CHUNK_CHARS)]
        shared = {"emitter_type": "agent", "record_id": uuid.uuid4().hex, "parts": len(chunks)}
        if fields is not None:
            shared.update(fields(record))
        events += [{**shared, "content": chunk, "part": i} for i, chunk in enumerate(chunks)]
    posted: list[list[E]] = []
    batch: list[dict[str, Any]] = []
    size = 0
    for event in [*events, None]:
        if batch and (event is None or len(batch) == BATCH_SIZE or size + len(event["content"]) > BATCH_CHARS):
            # Typed as the base class; post_batch returns ``event_cls`` instances.
            posted.append(cast("list[E]", await event_cls.post_batch(session=session, events=batch)))
            batch, size = [], 0
        if event is not None:
            batch.append(event)
            size += len(event["content"])
    return posted


def batched(items: list[Any], size: int = BATCH_SIZE) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


_ID_SEGMENT = re.compile(r"^([0-9a-fA-F]{24}|[0-9a-fA-F-]{36}|\d+)$")


def endpoint_key(method: str, path: str) -> str:
    """``"GET /api/v2/memory/<space>/sessions/<id>/"`` → ``"GET /api/v2/memory/{id}/sessions/{id}/"``."""
    return method + " " + "/".join("{id}" if _ID_SEGMENT.match(s) else s for s in path.split("/"))


class CallCounter(Counter[str]):
    """Memory Service requests by method + normalised path (a debug/test aid, off by default)."""

    async def record(self, request: httpx.Request) -> None:
        self[endpoint_key(request.method, request.url.path)] += 1

    def snapshot(self) -> dict[str, Any]:
        return {"total": self.total(), "by_endpoint": dict(sorted(self.items()))}


def _app_token_hook(settings: Settings) -> Callable[[httpx.Request], Awaitable[None]]:
    """Sets ``Settings.app_token`` on each request, over the token the SDK client was made with.
    A request hook, not ``httpx.Auth``: the SDK sends every request with ``auth=None``, which
    turns client auth off."""

    async def hook(request: httpx.Request) -> None:
        request.headers["Authorization"] = f"Bearer {settings.app_token}"

    return hook


class MemoryContext:
    """Owns the Memory Service client and the app's memory space for the process lifetime."""

    def __init__(self, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._settings = settings
        # One pool for the process, refusing cookies (the service authenticates by header;
        # httpx would otherwise parse every response into a shared jar). A bounded idle
        # pool also keeps httpcore's per-request scan of idle connections short.
        # ``transport`` is for tests (an in-memory fake of the service).
        # MEMORY_CALL_COUNTS=true: count requests per endpoint (local load checks, tests),
        # every attempt including retries.
        self.calls: CallCounter | None = CallCounter() if settings.memory_call_counts else None
        limits = httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=30.0)
        self._http = httpx.AsyncClient(
            event_hooks={"request": [_app_token_hook(settings)]},
            timeout=30.0,
            cookies=http.cookiejar.CookieJar(policy=http.cookiejar.DefaultCookiePolicy(allowed_domains=[])),
            transport=RetryTransport(
                transport or httpx.AsyncHTTPTransport(limits=limits),
                retries=settings.memory_retries,
                backoff_base=settings.memory_backoff_base,
                backoff_max=settings.memory_backoff_max,
                retry_after_max=settings.memory_retry_after_max,
                budget=settings.memory_retry_budget,
                on_attempt=self.calls.record if self.calls is not None else None,
                on_retry=telemetry.retry_recorder("memory"),
            ),
        )
        self.client = DRMemoryServiceClient(
            endpoint=settings.enclave_endpoint, api_token=settings.app_token, http_client=self._http
        )
        self._space: DRMemorySpace | None = None

    async def space(self) -> DRMemorySpace:
        """The app's memory space. The app start-up calls it, so a missing id fails the start."""
        if self._space is None:
            if not self._settings.memory_space_id:
                raise RuntimeError(
                    "MEMORY_SPACE_ID is not set. Pulumi creates the memory space: run `task start` for "
                    "local runs, `task deploy` for a workload (docs/concepts/resources.md)."
                )
            self._space = await DRMemorySpace.get(self.client, self._settings.memory_space_id)
        return self._space

    async def aclose(self) -> None:
        await self.client.aclose()
        await self._http.aclose()  # injected, so the SDK client leaves it open
