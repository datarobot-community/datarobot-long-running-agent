"""/api/oauth/*: authorize, callback (and its rejections), providers, disconnect, through
create_app with OAuthPlugin, a fake AsyncOAuth and the in-memory Memory Service."""

from __future__ import annotations

import pytest

from backend.platform.credentials import CredentialNeeded, CredentialSpec, PlatformOAuth
from backend.platform.credentials.platform_oauth import NAMESPACE
from backend.platform.identity import Caller, scope_for
from core.storage import APP_SCOPE
from plugins.oauth.connections import FLOW_NAMESPACE, FLOW_TTL, _flow_id
from tests.fakes.oauth import PROVIDER_ID, SCOPE_U, oauth_app_fixture  # noqa: F401 - the oauth_app fixture

GITHUB = CredentialSpec("token", "github")


class Ctx:
    def __init__(self, scope):
        self.caller = Caller(scope, scope)


@pytest.fixture
def rig(oauth_app):
    return oauth_app()


def store(rig):
    return rig.services.store


async def test_plugin_store_is_the_store_platform_oauth_reads(rig):
    assert rig.platform.store is store(rig)


async def test_authorize_stores_the_flow_and_derives_the_redirect_uri(rig):
    headers = {
        "x-forwarded-proto": "https",
        "x-forwarded-host": "dr.example",
        "x-forwarded-prefix": "/api/v2/endpoints/workloads/w1",
    }
    response = await rig.call("POST", "/api/oauth/github/authorize", headers=headers)
    assert response.status_code == 200 and response.json()["redirect_url"].endswith("state=st-1")
    assert rig.component.redirect_uris == ["https://dr.example/api/v2/endpoints/workloads/w1/api/oauth/callback"]
    flow = await store(rig).get(FLOW_NAMESPACE, APP_SCOPE, _flow_id("st-1"))
    assert flow["scope"] == SCOPE_U and flow["provider"] == "github"


async def test_redirect_uri_setting_overrides(oauth_app):
    rig = oauth_app({"redirect_uri": "https://fixed.example/cb"})
    await rig.authorize()
    assert rig.component.redirect_uris == ["https://fixed.example/cb"]


async def test_callback_stores_the_authorization_only(rig):
    state = await rig.authorize()
    page = await rig.callback(state)
    assert page.status_code == 200 and '"ok": true' in page.text and "BroadcastChannel" in page.text
    assert "window.opener.postMessage(msg, window.location.origin)" in page.text
    assert page.headers["referrer-policy"] == "no-referrer"
    doc = await store(rig).get(NAMESPACE, SCOPE_U, "github")
    assert set(doc) == {"authorization_id", "account", "connected_at"} and doc["account"] == "mona@example.com"
    assert await store(rig).get(FLOW_NAMESPACE, APP_SCOPE, _flow_id(state)) is None


@pytest.mark.parametrize("case", ["cancelled", "replayed", "expired", "other-user", "unknown-state", "no-state"])
async def test_callback_rejections_are_400_pages_that_write_nothing(rig, case):
    state = await rig.authorize()
    who, params = "u", {}
    if case == "cancelled":
        params = {"error": "access_denied"}
    elif case == "replayed":
        assert (await rig.callback(state)).status_code == 200
        await store(rig).delete(NAMESPACE, SCOPE_U, "github")
    elif case == "expired":
        # The clock is injectable in OAuthConnections (unit tests); here the doc is backdated
        # through the same MemoryDocStore.put the route uses.
        flow = await store(rig).get(FLOW_NAMESPACE, APP_SCOPE, _flow_id(state))
        await store(rig).put(
            FLOW_NAMESPACE, APP_SCOPE, _flow_id(state), {**flow, "created_at": flow["created_at"] - FLOW_TTL - 1}
        )
    elif case == "other-user":
        who = "mallory"
    elif case == "unknown-state":
        state = "forged"
    page = await rig.callback(None if case == "no-state" else state, who, **params)
    assert page.status_code == 400 and '"ok": false' in page.text
    expected = {
        "cancelled": "cancelled",
        "replayed": "already used",
        "expired": "expired",
        "other-user": "different user",
        "unknown-state": "already used",
        "no-state": "already used",
    }[case]
    assert expected in page.text
    assert await store(rig).get(NAMESPACE, SCOPE_U, "github") is None
    assert await store(rig).get(NAMESPACE, scope_for("mallory"), "github") is None


async def test_cancel_then_replay_is_already_used(rig):
    state = await rig.authorize()
    assert (await rig.callback(state, error="access_denied")).status_code == 400
    page = await rig.callback(state)
    assert page.status_code == 400 and "already used" in page.text


async def test_exchange_failure_is_a_generic_400_with_no_detail(rig, caplog):
    state = await rig.authorize()

    async def broken(**_):
        raise RuntimeError("upstream said s3cret-gh-body")

    rig.component.exchange_code = broken
    page = await rig.callback(state)
    assert page.status_code == 400 and "The provider sign-in failed." in page.text
    assert "s3cret" not in page.text + caplog.text


async def test_unknown_provider_404(rig):
    assert (await rig.call("POST", "/api/oauth/gitlab/authorize")).status_code == 404
    assert (await rig.call("DELETE", "/api/oauth/gitlab")).status_code == 404


async def test_routes_503_when_platform_oauth_is_not_in_the_chain(oauth_app):
    rig = oauth_app(sections={"credentials": {"resolvers": ["env", "headers"]}})
    assert rig.platform is None
    assert (await rig.call("GET", "/api/oauth/providers")).status_code == 503


async def test_providers_shows_status_account_and_display_name(rig):
    before = (await rig.providers())["github"]
    assert before["connected"] is False and before["display_name"] == "GitHub (DR)"
    await rig.connect()
    after = (await rig.providers())["github"]
    assert after["connected"] is True and after["account"] == "mona@example.com" and after["connected_at"]
    assert (await rig.providers("someone-else"))["github"]["connected"] is False


async def test_forget_is_called_from_callback_and_disconnect(rig, monkeypatch):
    calls = []
    real = PlatformOAuth.forget
    monkeypatch.setattr(
        PlatformOAuth,
        "forget",
        lambda self, scope, provider: calls.append((scope, provider)) or real(self, scope, provider),
    )
    await rig.connect()
    assert calls == [(SCOPE_U, "github")]
    assert (await rig.call("DELETE", "/api/oauth/github")).json() == {"disconnected": True}
    assert calls == [(SCOPE_U, "github")] * 2


async def test_after_disconnect_resolve_asks_again_not_the_cached_token(rig):
    await rig.connect()
    await rig.platform.resolve(GITHUB, Ctx(SCOPE_U))
    assert (SCOPE_U, "github", PROVIDER_ID) in rig.platform._cache
    await rig.call("DELETE", "/api/oauth/github")
    assert (SCOPE_U, "github", PROVIDER_ID) not in rig.platform._cache  # forget() ran
    with pytest.raises(CredentialNeeded) as exc:
        await rig.services.runner.credentials.resolve(GITHUB, Ctx(SCOPE_U))
    assert exc.value.acquire == {"method": "oauth", "provider": "github"}
    assert (await rig.providers())["github"]["connected"] is False
