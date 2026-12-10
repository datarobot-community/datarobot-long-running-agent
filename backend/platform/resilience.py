"""Retry mechanics: ``RetryTransport`` for outbound HTTP clients, and the LLM first-chunk watchdog.

It handles two failure modes (see ``docs/concepts/architecture.md``, "Resilience"):

* ``RetryTransport``: transient errors (nginx 502, Envoy "upstream connect error ...
  reset" 503, dropped connections) would fail the call. This httpx transport, sync or async,
  retries them with bounded, jittered exponential backoff, honours ``Retry-After`` on 429,
  and stops starting new attempts once a total time budget is spent. Everything else
  (other 4xx, 500) comes back unchanged, so callers keep their error semantics.
* ``first_chunk_watchdog`` / ``ResilientChatOpenAI``: an LLM Gateway call can hang after
  the request with no tokens. The watchdog cancels a streaming call that has
  produced no content within a time limit and starts it again, but only while nothing of
  that call has been yielded, so the client never sees duplicated text.

No app imports: this module is mechanics; ``memory.py``, ``graph.py`` and the factory (as
``context.retry_transport``) wire it in.
"""

from __future__ import annotations

import asyncio
import email.utils
import logging
import random
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from typing import Any, TypeVar, cast, override

import httpx
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI
from opentelemetry import context as otel_context
from opentelemetry import trace
from pydantic import Field

from . import tracing

logger = logging.getLogger(__name__)

T = TypeVar("T")

RETRY_STATUSES = frozenset({429, 502, 503, 504})
# PoolTimeout is deliberately absent: retrying a full local pool only adds load.
RETRY_ERRORS: dict[type[Exception], str] = {
    httpx.ConnectError: "connect",
    httpx.ConnectTimeout: "connect_timeout",
    httpx.ReadTimeout: "read_timeout",
    httpx.ReadError: "read_error",
    httpx.RemoteProtocolError: "protocol",
    httpx.ProxyError: "proxy",  # the proxy refused the tunnel: nothing reached the server
}
CONNECT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.ProxyError)


def retry_after_seconds(value: str | None) -> float | None:
    """``Retry-After`` as seconds: either a number or an HTTP date."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        return max(0.0, email.utils.parsedate_to_datetime(value).timestamp() - time.time())
    except TypeError, ValueError, OverflowError:
        return None


class RetryTransport(httpx.AsyncBaseTransport, httpx.BaseTransport):
    """Retries transient failures of ``inner``.

    Retried: connect errors and timeouts, read timeouts and errors, protocol errors, and
    429/502/503/504. Delay before retry ``n`` (from 0) is full jitter,
    ``uniform(0, min(backoff_max, backoff_base * 2**n))``; on a 429 it is at least the
    ``Retry-After`` value, capped at ``retry_after_max``. No retry starts once ``budget``
    seconds have passed since the first attempt, so a call takes at most about
    ``budget + retry_after_max + one attempt``. When retries run out the last response is
    returned (or the last error raised) as is.

    Every HTTP method is retried: callers must keep retried writes harmless (see docs/concepts/architecture.md, "Resilience"),
    or pass ``connect_only`` to retry only ``CONNECT_ERRORS``, after which nothing reached the server.
    ``on_attempt`` runs before every attempt (request counting); ``on_retry(reason, attempt)``
    before every retry (metrics). ``sleep`` and ``clock`` are for tests. A sync ``inner`` sleeps with
    ``time.sleep``; ``on_attempt`` and ``sleep`` are async only.
    """

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport | httpx.BaseTransport,
        *,
        retries: int = 3,
        backoff_base: float = 0.2,
        backoff_max: float = 2.0,
        retry_after_max: float = 10.0,
        budget: float | None = 10.0,
        on_attempt: Callable[[httpx.Request], Awaitable[None]] | None = None,
        on_retry: Callable[[str, int], None] | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        connect_only: bool = False,
    ) -> None:
        self.inner = inner
        self.retries = retries
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.retry_after_max = retry_after_max
        self.budget = budget
        self._on_attempt = on_attempt
        self._on_retry = on_retry
        self._sleep = sleep
        self._clock = clock
        self.connect_only = connect_only

    def _backoff(self, attempt: int) -> float:
        return random.uniform(0, min(self.backoff_max, self.backoff_base * 2**attempt))

    def _reason(
        self, attempt: int, started: float, response: httpx.Response | None, error: Exception | None
    ) -> str | None:
        """Why this outcome is retried, or None to return the response (or raise the error) as is."""
        if error is not None:
            if self.connect_only and not isinstance(error, CONNECT_ERRORS):
                return None
            reason = next(r for cls, r in RETRY_ERRORS.items() if isinstance(error, cls))
        elif self.connect_only or response is None or response.status_code not in RETRY_STATUSES:
            return None
        else:
            reason = str(response.status_code)
        if attempt >= self.retries or (self.budget is not None and self._clock() - started >= self.budget):
            return None
        return reason

    def _delay(self, request: httpx.Request, attempt: int, response: httpx.Response | None, reason: str) -> float:
        """Seconds before the retry, logged and reported to ``on_retry``."""
        delay = self._backoff(attempt)
        if (
            response is not None
            and response.status_code == 429
            and (after := retry_after_seconds(response.headers.get("retry-after"))) is not None
        ):
            delay = min(max(after, delay), self.retry_after_max)
        logger.warning(
            "Retrying %s %s%s after %s (retry %d/%d, in %.2fs)",
            request.method,
            request.url.host,
            request.url.path,
            reason,
            attempt + 1,
            self.retries,
            delay,
        )
        if self._on_retry is not None:
            self._on_retry(reason, attempt + 1)
        return delay

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()  # a replayable body
        started = self._clock()
        attempt = 0
        while True:
            if self._on_attempt is not None:
                await self._on_attempt(request)
            response: httpx.Response | None = None
            error: Exception | None = None
            try:
                response = await cast(httpx.AsyncBaseTransport, self.inner).handle_async_request(request)
            except tuple(RETRY_ERRORS) as exc:
                error = exc
            if (reason := self._reason(attempt, started, response, error)) is None:
                if error is not None:
                    raise error
                assert response is not None  # no error, so the request returned a response
                return response
            delay = self._delay(request, attempt, response, reason)
            if response is not None:
                await response.aclose()
            attempt += 1
            await self._sleep(delay)

    @override
    def handle_request(self, request: httpx.Request) -> httpx.Response:
        request.read()  # a replayable body
        started = self._clock()
        attempt = 0
        while True:
            response: httpx.Response | None = None
            error: Exception | None = None
            try:
                response = cast(httpx.BaseTransport, self.inner).handle_request(request)
            except tuple(RETRY_ERRORS) as exc:
                error = exc
            if (reason := self._reason(attempt, started, response, error)) is None:
                if error is not None:
                    raise error
                assert response is not None  # no error, so the request returned a response
                return response
            delay = self._delay(request, attempt, response, reason)
            if response is not None:
                response.close()
            attempt += 1
            time.sleep(delay)

    @override
    async def aclose(self) -> None:
        await cast(httpx.AsyncBaseTransport, self.inner).aclose()

    @override
    def close(self) -> None:
        # httpx's BaseTransport.close does nothing, so the inner pool would never close.
        cast(httpx.BaseTransport, self.inner).close()


class FirstTokenTimeout(TimeoutError):
    """A streaming model call produced no content within its time limit on every attempt."""


async def _aclose(stream: AsyncIterator[Any]) -> None:
    """Close the stream: ``open_stream`` returns an async generator (``_astream``), typed as ``AsyncIterator``."""
    await cast(AsyncGenerator[Any], stream).aclose()


async def first_chunk_watchdog(
    open_stream: Callable[[], AsyncIterator[T]],
    *,
    timeout: float,
    retries: int,
    is_content: Callable[[T], bool],
    on_retry: Callable[[str, int], None] | None = None,
) -> AsyncIterator[T]:
    """Yield from ``open_stream()``, restarting it if no content arrives within ``timeout``.

    Items before the first content item (role-only or usage-only chunks) are held back, so
    a restarted attempt leaves no trace downstream. Only a timeout before the first content
    item is retried, including a stall timeout raised by the stream itself (any
    ``TimeoutError``); errors after it propagate. A cancellation from outside (e.g. a client
    disconnect) propagates and is never retried. Raises ``FirstTokenTimeout`` after
    ``retries + 1`` timed-out attempts.
    """
    for attempt in range(retries + 1):
        stream = open_stream()
        held: list[T] = []
        try:
            async with asyncio.timeout(timeout):
                async for item in stream:
                    held.append(item)
                    if is_content(item):
                        break
        except TimeoutError as exc:
            await _aclose(stream)
            logger.warning(
                "No first token within %.1fs (attempt %d/%d)%s",
                timeout,
                attempt + 1,
                retries + 1,
                "" if type(exc) is TimeoutError else f": {exc}",
            )
            if attempt < retries and on_retry is not None:
                on_retry("ttft", attempt + 1)
            continue
        except BaseException:
            await _aclose(stream)
            raise
        try:
            for item in held:
                yield item
            async for item in stream:
                yield item
        finally:
            await _aclose(stream)
        return
    raise FirstTokenTimeout(f"No first token within {timeout}s on {retries + 1} attempts")


_REASONING_KEYS = ("reasoning_content", "reasoning", "thinking", "function_call", "tool_calls")


def chunk_has_content(chunk: ChatGenerationChunk) -> bool:
    """Whether a chunk carries anything the client would render: text or content blocks,
    tool call chunks (valid or not), or reasoning. Role-only and usage-only chunks don't."""
    message = chunk.message
    if message.content:
        return True
    if getattr(message, "tool_call_chunks", None) or getattr(message, "invalid_tool_calls", None):
        return True
    return any(message.additional_kwargs.get(key) for key in _REASONING_KEYS)


class ResilientChatOpenAI(ChatOpenAI):
    """``ChatOpenAI`` whose streaming calls run under ``first_chunk_watchdog``.

    Requests made per call: at most ``(ttft_retries + 1) * (max_retries + 1)``. Time to the
    first token: at most about ``(ttft_retries + 1) * ttft_timeout``; after it, each gap
    between chunks is bounded by ``stream_chunk_timeout`` (a stall there fails the call).
    """

    ttft_timeout: float | None = Field(default=None, exclude=True)
    ttft_retries: int = Field(default=1, exclude=True)
    on_retry: Callable[[str, int], None] | None = Field(default=None, exclude=True)

    @override
    async def _astream(
        self, messages: Any, stop: list[str] | None = None, run_manager: Any = None, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        # astream calls _astream without run_manager and fires the token callbacks itself
        # for what is yielded; the v2 events path does pass one. Never pass it down to the
        # parent, so nothing reaches callbacks (and the UI) before the watchdog lets it
        # through.
        parent = super()._astream
        if not self.ttft_timeout:
            stream = parent(messages, stop, None, **kwargs)
        else:
            stream = first_chunk_watchdog(
                lambda: parent(messages, stop, None, **kwargs),
                timeout=self.ttft_timeout,
                retries=self.ttft_retries,
                is_content=chunk_has_content,
                on_retry=self.on_retry,
            )
        # The call's chat span is current while the SDK builds and reads the request, so an
        # SDK-level hook (tensile's capture) links what it records to this call's span.
        if (span := tracing.current_chat_span()) is not None:
            stream = tracing.bind(span, stream)
        async for chunk in stream:
            yield chunk

    @override
    async def _agenerate(
        self, messages: Any, stop: list[str] | None = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        if (span := tracing.current_chat_span()) is None:
            return await super()._agenerate(messages, stop, run_manager, **kwargs)
        token = otel_context.attach(trace.set_span_in_context(span))
        try:
            return await super()._agenerate(messages, stop, run_manager, **kwargs)
        finally:
            otel_context.detach(token)
