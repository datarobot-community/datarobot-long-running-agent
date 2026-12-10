"""Which MCP requests retry, against the stub server: the listing retries transient errors, a tool call
only a connect error (a repeated call could do the work twice)."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from backend.platform.resilience import RetryTransport
from plugins.mcp import client
from tests.fakes.flaky import FailFirst
from tests.fakes.proxies import PROXY, proxied_route, proxy_of

QUERY = "catalog_query_datastore"


async def no_headers(ctx: object) -> dict[str, str]:
    return {}


async def test_the_listing_retries_a_503_and_a_tool_call_only_a_connect_error(stub_server):
    first: list[FailFirst] = []

    def retry(inner: httpx.AsyncBaseTransport, connect_only: bool = False) -> RetryTransport:
        method, error = (b'"tools/call"', httpx.ConnectError) if connect_only else (b'"tools/list"', None)
        first.append(FailFirst(inner, when=lambda r: method in r.content, error=error))
        return RetryTransport(first[-1], backoff_base=0, connect_only=connect_only)

    tools = await client.discover(
        [client.McpServer("stub", stub_server.url)], {"stub": no_headers}, None, retry_transport=retry
    )
    tool = next(t for t in tools if t.name == QUERY)
    args = {"datastore_id": "ds-1", "sql": "select 1", "runtime": SimpleNamespace(context=object())}
    assert "ACME" in str(await tool.ainvoke(args))
    stub_server.recorder.call_status = 503
    with pytest.raises(ExceptionGroup) as failed:
        await tool.ainvoke(args)
    assert failed.group_contains(httpx.HTTPStatusError, match="503")
    assert (sum(f.failed for f in first), len(stub_server.calls(QUERY))) == (3, 2)


async def test_the_listing_and_tool_call_clients_go_through_the_proxy(proxy_env):
    proxy_env(HTTPS_PROXY=PROXY)
    async with (
        client._retrying(RetryTransport)() as listing,
        client._retrying(RetryTransport, connect_only=True)() as calls,
    ):
        for http, connect_only in ((listing, False), (calls, True)):
            route = proxied_route(http)
            assert proxy_of(route.inner) == b"proxy.test" and route.connect_only is connect_only
