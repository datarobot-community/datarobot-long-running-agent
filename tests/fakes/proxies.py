"""Proxy variables for one test (``proxy_env``), and the route an httpx client sends a request through."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from backend.platform.resilience import RetryTransport

PROXY = "http://proxy.test:3128"


@pytest.fixture
def proxy_env(monkeypatch):
    """Set proxy variables (the environment wins over the machine's system proxy)."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)

    def set_env(**values: str) -> None:
        for name, value in values.items():
            monkeypatch.setenv(name, value)

    return set_env


def proxy_of(transport: Any) -> bytes | None:
    """The host of the proxy an httpx transport's pool connects through, or None."""
    url = getattr(transport._pool, "_proxy_url", None)
    return None if url is None else url.host


def proxied_route(client: httpx.AsyncClient) -> RetryTransport:
    """The ``RetryTransport`` mount ``client`` sends an https request through."""
    route = client._transport_for_url(httpx.URL("https://api.test/a"))
    assert isinstance(route, RetryTransport) and route is not client._transport
    return route
