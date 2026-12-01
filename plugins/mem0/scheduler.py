"""``BackgroundScheduler``: fire-and-forget work (mem0 extraction) off the response path.

Each job runs as its own task, under a timeout, in a fresh ``contextvars.Context``: it does
not inherit the run's LangGraph config, which has ended by the time it runs. Its span
(``label``) is a child of the span that scheduled it, so it shows in the run's trace and may
end after the run's root span.
Failures and timeouts are logged at WARNING by type (and HTTP status), never by message or
repr, so nothing from a request (headers, the token) reaches the log; they never raise.

Tasks are held until done (asyncio keeps only weak references). ``drain`` waits for them,
then cancels what is left: the app calls it at shutdown, tests to observe the work.

Bounded: at most ``max_running`` jobs run at once (the extraction pool's size, so jobs wait
here rather than inside the HTTP pool); later ones queue, in order, and their timeout starts
when they run. Beyond ``max_queued`` waiting jobs a new one is dropped (logged at WARNING,
counted in ``dropped``): under sustained overload, losing some extraction beats unbounded
memory and a backlog that outlives its usefulness.

Mechanics: imports nothing from ``backend.*``.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import NonRecordingSpan, SpanContext, SpanKind, Status, StatusCode

logger = logging.getLogger(__name__)
_tracer = trace.get_tracer("agent-app.mem0")


def describe_error(exc: BaseException) -> str:
    """``TypeName`` or ``TypeName (HTTP 503)``: safe to log (no message, no request)."""
    name = type(exc).__name__
    seen: BaseException | None = exc
    for _ in range(4):
        if seen is None:
            break
        response = getattr(seen, "response", None)
        status = getattr(response, "status_code", None) or getattr(seen, "status_code", None)
        if isinstance(status, int):
            return f"{name} (HTTP {status})"
        seen = seen.__cause__ or seen.__context__
    return name


def current_parent() -> SpanContext | None:
    """The current span's context, if there is one: the parent for a job that outlives it."""
    context = trace.get_current_span().get_span_context()
    return context if context.is_valid else None


class BackgroundScheduler:
    def __init__(self, timeout: float, *, max_running: int = 8, max_queued: int = 256) -> None:
        self.timeout = timeout
        self.max_running = max_running
        self.max_queued = max_queued
        self.tasks: set[asyncio.Task[None]] = set()
        self.dropped = 0
        self._slots = asyncio.Semaphore(max_running)

    def schedule(
        self,
        job: Callable[[], Awaitable[Any]],
        label: str,
        *,
        parent: SpanContext | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> asyncio.Task[None] | None:
        """Run ``job`` in the background; ``None`` (dropped) when the queue is full."""
        if len(self.tasks) >= self.max_running + self.max_queued:
            self.dropped += 1
            logger.warning("%s dropped: %d background jobs already running or queued", label, len(self.tasks))
            return None
        task = asyncio.get_running_loop().create_task(
            self._run(job, label, parent, attributes or {}), name=label, context=contextvars.Context()
        )
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def _run(
        self, job: Callable[[], Awaitable[Any]], label: str, parent: SpanContext | None, attributes: dict[str, Any]
    ) -> None:
        async with self._slots:
            await self._timed(job, label, parent, attributes)

    async def _timed(
        self, job: Callable[[], Awaitable[Any]], label: str, parent: SpanContext | None, attributes: dict[str, Any]
    ) -> None:
        context = trace.set_span_in_context(NonRecordingSpan(parent)) if parent else None
        with _tracer.start_as_current_span(label, context=context, kind=SpanKind.CLIENT, attributes=attributes) as span:
            try:
                await asyncio.wait_for(job(), self.timeout)
            except TimeoutError:
                span.set_status(Status(StatusCode.ERROR, "timeout"))
                logger.warning("%s timed out after %.1fs", label, self.timeout)
            except Exception as exc:  # noqa: BLE001 - background work must never raise
                span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                logger.warning("%s failed: %s", label, describe_error(exc))

    async def drain(self, grace: float) -> None:
        """Wait up to ``grace`` seconds for scheduled jobs, then cancel the rest."""
        if not self.tasks:
            return
        _, pending = await asyncio.wait(set(self.tasks), timeout=grace)
        for task in pending:
            task.cancel()
        if pending:
            logger.warning("Cancelled %d background job(s) still running after %.1fs", len(pending), grace)
            await asyncio.gather(*pending, return_exceptions=True)
