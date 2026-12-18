"""OAuthConnections (the plugin's mechanics) over a fake component and the in-memory Memory Service."""

from __future__ import annotations

import logging

import httpx
import pytest
from datarobot.auth.oauth import OAuthToken

import tests.plugins.oauth.mock_server as mock
from backend.platform.credentials import CredentialNeeded, CredentialSpec, PlatformOAuth
from backend.platform.credentials.platform_oauth import NAMESPACE, oauth_component
from backend.platform.doc_store import APP_SCOPE, MemoryDocStore
from backend.platform.identity import Caller
from plugins.oauth.connections import (
    FLOW_NAMESPACE,
    FLOW_TTL,
    DisplayNames,
    FlowClient,
    OAuthConnections,
    OAuthFlowRejected,
    _flow_id,
)
from tests.fakes.oauth import PROVIDER_ID, FakeAsyncOAuth, fake_service

A, B = "user:a", "user:b"
GITHUB = CredentialSpec("token", "github")
REDIRECT = "https://app.example/api/oauth/callback"


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


class Ctx:
    def __init__(self, scope):
        self.caller = Caller(scope, scope)


@pytest.fixture
def setup(memory):
    store = MemoryDocStore(memory)
    component = FakeAsyncOAuth([PROVIDER_ID])
    platform = PlatformOAuth(component, {"github": PROVIDER_ID}, store)
    clock = Clock()
    conns = OAuthConnections(platform, store, DisplayNames(), clock, service=fake_service(lambda: component))
    return conns, component, store, clock


def params_for(url: str, **extra) -> dict:
    state = url.rsplit("state=", 1)[1]
    return {"code": "c0de", "state": state, **extra}


async def test_start_stores_the_flow_app_wide_with_the_user_inside(setup):
    conns, component, store, clock = setup
    url = (await conns.start(A, "github", REDIRECT)).url
    assert component.redirect_uris == [REDIRECT]
    flow = await store.get(FLOW_NAMESPACE, APP_SCOPE, _flow_id("st-1"))
    assert flow["scope"] == A and flow["provider"] == "github" and flow["created_at"] == clock.now
    assert flow["session"] == {
        "provider_id": PROVIDER_ID,
        "authorization_url": url,
        "redirect_uri": REDIRECT,
        "state": "st-1",
    }


async def test_finish_stores_only_the_authorization_and_display_fields(setup):
    conns, _, store, _ = setup
    url = (await conns.start(A, "github", REDIRECT)).url
    assert await conns.finish(A, params_for(url)) == "github"
    doc = await store.get(NAMESPACE, A, "github")
    assert set(doc) == {"authorization_id", "account", "connected_at"}
    assert doc["authorization_id"] == "auth-2" and doc["account"] == "mona@example.com"
    assert await store.get(FLOW_NAMESPACE, APP_SCOPE, _flow_id("st-1")) is None  # taken


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("cancelled", "cancelled"),
        ("other-user", "different user"),
        ("expired", "expired"),
        ("unknown-state", "already used"),
        ("no-state", "already used"),
    ],
)
async def test_rejections_write_nothing(setup, case, message):
    conns, _, store, clock = setup
    url = (await conns.start(A, "github", REDIRECT)).url
    params, scope = params_for(url), A
    if case == "cancelled":
        params = {"error": "access_denied", "state": params["state"]}
    elif case == "other-user":
        scope = B
    elif case == "expired":
        clock.now += FLOW_TTL + 1
    elif case == "unknown-state":
        params["state"] = "forged"
    elif case == "no-state":
        params = {"error": "access_denied"}
    with pytest.raises(OAuthFlowRejected, match=message):
        await conns.finish(scope, params)
    assert await store.get(NAMESPACE, A, "github") is None
    assert await store.get(NAMESPACE, B, "github") is None
    if case not in ("unknown-state", "no-state"):  # the flow was burned
        assert await store.get(FLOW_NAMESPACE, APP_SCOPE, _flow_id("st-1")) is None


@pytest.mark.parametrize("first", ["success", "cancelled", "other-user"])
async def test_replayed_state_is_rejected(setup, first):
    conns, _, _, _ = setup
    url = (await conns.start(A, "github", REDIRECT)).url
    params = params_for(url)
    if first == "success":
        await conns.finish(A, params)
    else:
        with pytest.raises(OAuthFlowRejected):
            await conns.finish(
                B if first == "other-user" else A,
                {**params, **({"error": "access_denied"} if first == "cancelled" else {})},
            )
    with pytest.raises(OAuthFlowRejected, match="already used"):
        await conns.finish(A, params)


async def test_a_token_from_the_exchange_is_never_stored(setup, caplog):
    conns, component, store, _ = setup
    component.exchange_token = OAuthToken(access_token="s3cret-gh-exchange")
    caplog.set_level(logging.DEBUG)
    url = (await conns.start(A, "github", REDIRECT)).url
    await conns.finish(A, params_for(url))
    assert "s3cret-gh-exchange" not in str(await store.list(NAMESPACE, A)) + caplog.text


async def test_status_and_display_names(setup):
    conns, component, _, _ = setup
    (before,) = await conns.status(A)
    assert before == {
        "name": "github",
        "display_name": "GitHub (DR)",
        "connected": False,
        "account": None,
        "connected_at": None,
    }
    url = (await conns.start(A, "github", REDIRECT)).url
    await conns.finish(A, params_for(url))
    (after,) = await conns.status(A)
    assert after["connected"] and after["account"] == "mona@example.com"
    assert (await conns.status(B))[0]["connected"] is False


async def test_display_names_configured_or_fallback(setup, caplog):
    conns, component, _, _ = setup
    component.providers_fail = True
    assert await DisplayNames().get(conns.platform) == {"github": "github"}
    assert "s3cret" not in caplog.text
    assert await DisplayNames({"github": "GitHub"}).get(conns.platform) == {"github": "GitHub"}


async def test_disconnect_deletes_and_forgets(setup):
    conns, component, store, _ = setup
    url = (await conns.start(A, "github", REDIRECT)).url
    await conns.finish(A, params_for(url))
    await conns.platform.resolve(GITHUB, Ctx(A))
    assert conns.platform._cache  # warm
    assert await conns.disconnect(A, "github") is True
    assert conns.platform._cache == {}  # forget() ran, not just the id check
    with pytest.raises(CredentialNeeded) as exc:
        await conns.platform.resolve(GITHUB, Ctx(A))
    assert exc.value.acquire == {"method": "oauth", "provider": "github"}
    assert await conns.disconnect(A, "github") is False


async def test_reconnect_drops_the_cached_token(setup):
    """Fails without forget(): the cache entry for the old authorization would stay behind."""
    conns, _, store, _ = setup
    url = (await conns.start(A, "github", REDIRECT)).url
    await conns.finish(A, params_for(url))
    first = await conns.platform.resolve(GITHUB, Ctx(A))
    assert conns.platform._cache
    url = (await conns.start(A, "github", REDIRECT)).url
    await conns.finish(A, params_for(url))
    assert (A, "github", PROVIDER_ID) not in conns.platform._cache
    second = await conns.platform.resolve(GITHUB, Ctx(A))
    assert second.token != first.token


async def approve(url: str) -> dict:
    """Consent at the mock service: the callback's query."""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mock.app), base_url="http://mock") as browser:
        decision = await browser.get("/authorize/decision", params={**httpx.URL(url).params, "allow": "1"})
    return dict(httpx.URL(decision.headers["location"]).params)


async def test_overlapping_connects_each_send_their_own_service_cookie(memory):
    """The service keeps a sign-in in a cookie per provider. On one shared client the second start
    replaces the first's, and the first callback, failing, deletes it: both connects fail."""
    seen: list[httpx.Request] = []

    async def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return await httpx.ASGITransport(app=mock.app).handle_async_request(request)

    store, endpoint, transport = MemoryDocStore(memory), "http://mock/api/v2", httpx.MockTransport(record)
    shared = oauth_component([mock.PROVIDER_ID], endpoint, "t", transport=transport)
    platform = PlatformOAuth(shared, {"github": mock.PROVIDER_ID}, store)
    conns = OAuthConnections(platform, store, DisplayNames(), service=FlowClient(endpoint, "t", transport=transport))
    params = [await approve((await conns.start(A, "github", REDIRECT)).url) for _ in range(2)]
    assert [await conns.finish(A, p) for p in params] == ["github", "github"]
    cookies = [r.headers.get("cookie") for r in seen if r.url.path.endswith("/providers/callback/")]
    assert cookies == [f"{mock.SESSION_COOKIE}={p['state']}" for p in params]
