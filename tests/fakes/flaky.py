"""A transport, async or sync, that fails once, then passes requests on: the retry tests' "503, then the real answer"."""

from __future__ import annotations

from collections.abc import Callable

import httpx


class FailFirst(httpx.AsyncBaseTransport, httpx.BaseTransport):
    """Answers the first request ``when`` matches (any, by default) with a 503 (or raises ``error``), then
    hands every request to ``inner``."""

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        when: Callable[[httpx.Request], bool] = lambda _: True,
        error: type[httpx.TransportError] | None = None,
    ) -> None:
        self.inner, self.when, self.error, self.failed = inner, when, error, 0

    def _failure(self, request: httpx.Request) -> httpx.Response | None:
        if self.failed or not self.when(request):
            return None
        self.failed += 1
        if self.error is not None:
            raise self.error("refused", request=request)
        return httpx.Response(503)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return self._failure(request) or await self.inner.handle_async_request(request)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._failure(request) or self.inner.handle_request(request)

    async def aclose(self) -> None:
        await self.inner.aclose()
