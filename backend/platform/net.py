"""HTTP client tuning for the LLM Gateway and the Memory Service (found by profiling).

* ``gateway_http_client``: openai>=3 stops reading a stream at ``data: [DONE]`` and closes
  the response before the chunked terminator arrives, so httpcore can't return the
  connection to the pool: every LLM call paid a new TCP + TLS handshake (and truststore
  reloads the CA store for each). The transport drains those last bytes on close.
* ``patch_httpcore``: httpcore checks every idle pooled connection with
  ``get_extra_info("is_readable")`` on each request and response close; for TLS streams
  anyio rebuilds the whole TLS ``extra_attributes`` dict just to return the raw socket.
  Caching the socket per stream removes most of that scan cost. Monkeypatch, pending an
  upstream fix (same code in httpcore and httpcore2).
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import AsyncIterator
from typing import cast, override

import anyio
import httpx2  # what openai>=3 is built on

logger = logging.getLogger(__name__)

_DRAIN_BYTES = 16 * 1024
_DRAIN_SECONDS = 0.5


class _DrainOnClose(httpx2.AsyncByteStream):
    def __init__(self, stream: httpx2.AsyncByteStream) -> None:
        self._stream = stream
        self._iter: AsyncIterator[bytes] | None = None
        self._tail = b""

    @override
    async def __aiter__(self):
        self._iter = self._stream.__aiter__()
        async for chunk in self._iter:
            self._tail = (self._tail + chunk)[-64:]
            yield chunk

    @override
    async def aclose(self) -> None:
        try:
            # Only a finished SSE stream: an abandoned generation still closes at once.
            if self._iter is not None and b"[DONE]" in self._tail:
                drained = 0
                with anyio.move_on_after(_DRAIN_SECONDS):
                    async for chunk in self._iter:
                        drained += len(chunk)
                        if drained > _DRAIN_BYTES:
                            break
        except Exception:
            logger.debug("Draining LLM response failed; closing the connection", exc_info=True)
        finally:
            await self._stream.aclose()


class _DrainingTransport(httpx2.AsyncBaseTransport):
    def __init__(self, inner: httpx2.AsyncBaseTransport) -> None:
        self._inner = inner

    @override
    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        response = await self._inner.handle_async_request(request)
        response.stream = _DrainOnClose(cast(httpx2.AsyncByteStream, response.stream))  # an async transport's stream
        return response

    @override
    async def aclose(self) -> None:
        await self._inner.aclose()


def gateway_http_client() -> httpx2.AsyncClient:
    import openai

    limits = httpx2.Limits(max_connections=1000, max_keepalive_connections=100, keepalive_expiry=30.0)
    return openai.DefaultAsyncHttpxClient(transport=_DrainingTransport(httpx2.AsyncHTTPTransport(limits=limits)))


def patch_httpcore() -> None:
    for package in ("httpcore", "httpcore2"):
        try:
            backend = importlib.import_module(f"{package}._backends.anyio")
            is_socket_readable = importlib.import_module(f"{package}._utils").is_socket_readable
        except ImportError:
            continue
        stream_cls = backend.AnyIOStream
        if getattr(stream_cls, "_socket_cached", False):
            continue
        original = stream_cls.get_extra_info

        def get_extra_info(self, info, _original=original, _readable=is_socket_readable):
            if info == "is_readable":
                try:
                    sock = self._raw_socket
                except AttributeError:
                    sock = self._raw_socket = self._stream.extra(anyio.abc.SocketAttribute.raw_socket, None)
                return _readable(sock)
            return _original(self, info)

        stream_cls.get_extra_info = get_extra_info
        stream_cls._socket_cached = True
