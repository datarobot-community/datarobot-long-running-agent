"""Env proxies on clients given their own transport (``core.proxies``): httpx ignores them for such a
client, so these pin that each keeps routing as a default client would."""

from __future__ import annotations

import httpx

from backend.platform.credentials.platform_oauth import oauth_component
from backend.platform.resilience import RetryTransport
from core.proxies import transports
from tests.fakes.proxies import PROXY, proxied_route, proxy_of


def test_a_proxied_host_goes_through_its_wrapped_mount_and_a_no_proxy_host_direct(proxy_env):
    proxy_env(HTTP_PROXY=PROXY, HTTPS_PROXY=PROXY, NO_PROXY="internal.test")
    client = httpx.AsyncClient(**transports(RetryTransport))
    for url in ("https://api.test/a", "http://api.test/a"):
        route = client._transport_for_url(httpx.URL(url))
        assert isinstance(route, RetryTransport) and proxy_of(route.inner) == b"proxy.test"
    direct = client._transport_for_url(httpx.URL("https://internal.test/a"))
    assert direct is client._transport and isinstance(direct, RetryTransport) and proxy_of(direct.inner) is None


async def test_the_platform_oauth_client_goes_through_the_proxy(proxy_env):
    proxy_env(HTTPS_PROXY=PROXY)
    oauth = oauth_component(["prov-1"], "https://dr.test/api/v2", "t", retry_transport=RetryTransport)
    assert proxy_of(proxied_route(oauth._http_client).inner) == b"proxy.test"
    await oauth.close()
