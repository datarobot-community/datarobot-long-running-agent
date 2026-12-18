"""The local mock speaks the /externalOAuth/ contract real ``AsyncOAuth`` calls (no servers:
AsyncOAuth's own HTTP client over ASGITransport into the mock app)."""

from __future__ import annotations

import httpx
import pytest
from datarobot.auth.datarobot.exceptions import OAuthAuthorizationExpired, OAuthAuthorizationNotFound
from datarobot.auth.datarobot.oauth import AsyncOAuth
from datarobot.auth.exceptions import OAuthFlowError

import tests.plugins.oauth.mock_server as mock

API_TOKEN = "dr-api-s3cret"
BASE = "http://mock"


@pytest.fixture
def client():
    for store in (mock.flows, mock.codes, mock.authorizations, mock.access_tokens):
        store.clear()
    mock.issued.clear()
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=mock.app), base_url=BASE)


def component(client: httpx.AsyncClient, token: str | None = API_TOKEN) -> AsyncOAuth:
    # AsyncOAuth sets the Bearer header only on a client it builds itself; do the same here.
    http = httpx.AsyncClient(transport=client._transport, headers={"Authorization": f"Bearer {token}"} if token else {})
    return AsyncOAuth(
        [mock.PROVIDER_ID], datarobot_endpoint=f"{BASE}/api/v2", datarobot_api_token="x", http_client=http
    )


async def consent(client, oauth, allow=True):
    sess = await oauth.get_authorization_url(provider_id=mock.PROVIDER_ID, redirect_uri="http://app/api/oauth/callback")
    query = dict(httpx.URL(sess.authorization_url).params)
    page = await client.get("/authorize", params=query)
    assert page.status_code == 200 and "Mock GitHub" in page.text
    decision = await client.get("/authorize/decision", params={**query, "allow": "1" if allow else "0"})
    assert decision.status_code == 302
    callback = httpx.URL(decision.headers["location"])
    assert str(callback).startswith("http://app/api/oauth/callback?")
    return sess, dict(callback.params)


async def test_full_flow_against_real_async_oauth(client):
    oauth = component(client)
    (provider,) = await oauth.get_providers()
    assert (provider.id, provider.name) == (mock.PROVIDER_ID, "GitHub (mock)")
    sess, params = await consent(client, oauth)
    assert params["state"] == sess.state and "code" in params
    data = await oauth.exchange_code(provider_id=mock.PROVIDER_ID, sess=sess, params=params)
    assert data.authorization_id and data.token_data is None  # platform OAuth never returns a token
    assert data.user_profile is not None and data.user_profile.email == "octocat@example.com"
    token = await oauth.refresh_access_token(provider_id=mock.PROVIDER_ID, identity_id=data.authorization_id)
    assert token.access_token in mock.issued and token.expires_at is not None
    repos = await client.get("/user/repos", headers={"Authorization": f"Bearer {token.access_token}"})
    assert "octocat/agent-demo" in [r["full_name"] for r in repos.json()]
    profile = await oauth.get_user_info(provider_id=mock.PROVIDER_ID, identity_id=data.authorization_id)
    assert profile.id == "mock-octocat"
    # A code is single use.
    with pytest.raises(Exception):
        await oauth.exchange_code(provider_id=mock.PROVIDER_ID, sess=sess, params=params)
    assert (await client.get("/admin/tokens")).json() == {"tokens": [token.access_token]}


@pytest.mark.parametrize(("status", "error"), [(410, OAuthAuthorizationExpired), (404, OAuthAuthorizationNotFound)])
async def test_revoke_maps_to_the_library_exceptions(client, status, error):
    oauth = component(client)
    sess, params = await consent(client, oauth)
    data = await oauth.exchange_code(provider_id=mock.PROVIDER_ID, sess=sess, params=params)
    token = await oauth.refresh_access_token(provider_id=mock.PROVIDER_ID, identity_id=data.authorization_id)
    (await client.post("/admin/revoke", params={"status": status})).raise_for_status()
    repos = await client.get("/user/repos", headers={"Authorization": f"Bearer {token.access_token}"})
    assert repos.status_code == 401
    with pytest.raises(error):
        await oauth.refresh_access_token(provider_id=mock.PROVIDER_ID, identity_id=data.authorization_id)


async def test_denied_consent_redirects_with_access_denied(client):
    oauth = component(client)
    sess, params = await consent(client, oauth, allow=False)
    assert params == {"error": "access_denied", "state": sess.state}
    with pytest.raises(OAuthFlowError):
        await oauth.exchange_code(provider_id=mock.PROVIDER_ID, sess=sess, params=params)


async def test_api_token_required_and_never_echoed(client):
    responses = []
    oauth = component(client)
    sess, params = await consent(client, oauth)
    for path in ("/api/v2/externalOAuth/providers/", "/api/v2/externalOAuth/authorizedProviders/nope/token/"):
        unauth = await client.request("GET" if path.endswith("providers/") else "POST", path)
        assert unauth.status_code == 401
        authed = await client.request(
            "GET" if path.endswith("providers/") else "POST", path, headers={"Authorization": f"Bearer {API_TOKEN}"}
        )
        responses += [unauth, authed]
    assert all(API_TOKEN not in r.text and API_TOKEN not in str(r.headers) for r in responses)
    assert (
        await client.post(
            "/api/v2/externalOAuth/providers/other/authorize/",
            params={"redirect_uri": "x"},
            headers={"Authorization": f"Bearer {API_TOKEN}"},
        )
    ).status_code == 404


class Flaky(httpx.AsyncBaseTransport):
    """A 503, then a redirect back to the same URL, then the mock."""

    def __init__(self) -> None:
        self.inner, self.seen = httpx.ASGITransport(app=mock.app), []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        if len(self.seen) == 1:
            return httpx.Response(503)
        if len(self.seen) == 2:
            return httpx.Response(307, headers={"location": str(request.url)})
        return await self.inner.handle_async_request(request)


async def test_the_platform_component_retries_and_follows_redirects_with_the_api_token():
    from backend.platform.credentials.platform_oauth import oauth_component
    from backend.platform.resilience import RetryTransport

    hook = Flaky()
    oauth = oauth_component(
        [mock.PROVIDER_ID], f"{BASE}/api/v2", API_TOKEN, retry_transport=RetryTransport, transport=hook
    )
    (provider,) = await oauth.get_providers()
    await oauth.close()
    assert provider.id == mock.PROVIDER_ID
    assert [r.headers["authorization"] for r in hook.seen] == [f"Bearer {API_TOKEN}"] * 3


async def test_each_flows_client_retries_and_follows_redirects_with_the_api_token():
    from backend.platform.resilience import RetryTransport
    from plugins.oauth.connections import FlowClient

    hook = Flaky()
    async with FlowClient(f"{BASE}/api/v2", API_TOKEN, RetryTransport, transport=hook)({}) as (oauth, cookies):
        sess = await oauth.get_authorization_url(provider_id=mock.PROVIDER_ID, redirect_uri="http://app/cb")
    assert cookies[mock.SESSION_COOKIE] == sess.state
    assert [r.headers["authorization"] for r in hook.seen] == [f"Bearer {API_TOKEN}"] * 3
    assert API_TOKEN not in repr(FlowClient(f"{BASE}/api/v2", API_TOKEN))
