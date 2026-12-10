"""The XAA exchange (``core.xaa``): settings, the agent key, the
caller's token, and both exchange implementations against a fake Okta. With the a2a tests: it
needs pyjwt and okta-client-python, which the a2a extra installs."""

from __future__ import annotations

import base64
import json
import time
from urllib.parse import parse_qsl

import httpx
import jwt
import pytest
from pydantic import ValidationError

from core.config import XAAConfig, XAATarget
from core.credentials import EXTERNAL_HEADER
from core.xaa import (
    AgentKey,
    FlowParams,
    RunTokens,
    SubjectTokenExpired,
    XAAError,
    exchange,
    idp_token,
    parse_jwk,
    step1_payload,
)
from tests.conftest import env_settings, fake_settings
from tests.fakes.idp import (
    AGENT_KEY,
    CUSTOM_AS,
    ISSUER,
    JWK,
    PARAMS,
    PRINCIPAL,
    XAA_SECTION,
    FakeIdP,
    assertion_claims,
    use_agent_key,
    user_token,
)

XAA = XAAConfig(
    trusted_issuer=ISSUER,
    exchange_audience=CUSTOM_AS,
    token_url=f"{CUSTOM_AS}/v1/token",
    token_audience="https://agent.test/aud",
    scopes=["read_data", "dr.impersonation"],
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("IDP_AGENT_ID", "IDP_AGENT_PRIVATE_KEY_JWK"):
        monkeypatch.delenv(name, raising=False)


# ── settings ──
def test_flow_params_from_config():
    assert FlowParams.from_config(None) is None
    assert FlowParams.from_config(XAA) == PARAMS
    assert FlowParams.from_config(XAAConfig(trusted_issuer=ISSUER)) is None  # outbound only: no card
    assert XAAConfig(trusted_issuer=ISSUER, exchange_audience=CUSTOM_AS, token_url="u").scopes == ["read_data"]


def test_xaa_section_is_validated():
    with pytest.raises(ValidationError, match="only private_key_jwt|private_key_jwt"):
        XAAConfig(trusted_issuer=ISSUER, token_endpoint_auth_method="client_secret_basic")
    with pytest.raises(ValidationError, match="exchange_audience and token_url together"):
        XAAConfig(trusted_issuer=ISSUER, exchange_audience=CUSTOM_AS)
    with pytest.raises(ValidationError, match="claim_validation needs token_audience"):
        XAAConfig(trusted_issuer=ISSUER, claim_validation=True)
    with pytest.raises(ValidationError, match="okta_sdk"):
        XAAConfig(trusted_issuer=ISSUER, token_exchange_impl="curl")


def test_flow_params_for_target():
    target = XAATarget(token_url="https://mcp.test/token", token_audience="api://mcp", scopes=["read"])
    params = FlowParams.for_target(XAA, target)
    assert (params.trusted_issuer, params.exchange_audience) == (ISSUER, CUSTOM_AS)
    assert (params.token_url, params.target_audience, params.scopes) == (
        "https://mcp.test/token",
        "api://mcp",
        ["read"],
    )
    other = XAATarget(exchange_audience="https://other-as.test", token_url="u")
    assert FlowParams.for_target(XAA, other).exchange_audience == "https://other-as.test"
    with pytest.raises(ValueError, match="exchange_audience"):
        FlowParams.for_target(XAAConfig(trusted_issuer=ISSUER), XAATarget(token_url="u"))


def test_agent_key_from_config():
    with pytest.raises(ValueError, match="IDP_AGENT_ID and IDP_AGENT_PRIVATE_KEY_JWK"):
        AgentKey.from_config(fake_settings(xaa=XAA.model_dump()))
    key = AgentKey.from_config(fake_settings(**AGENT_KEY, xaa=XAA.model_dump()))
    assert key.principal_id == PRINCIPAL and key.jwk == JWK
    assert (key.issuer, key.impl) == (ISSUER, "okta_sdk")
    assert AgentKey.from_config(fake_settings(**AGENT_KEY, xaa=XAA_SECTION)).impl == "http"
    assert "kid" not in repr(key) and JWK["d"] not in repr(key)
    with pytest.raises(ValueError, match="xaa section"):
        AgentKey.from_config(fake_settings(**AGENT_KEY))


def test_agent_key_from_env_strips_a_secret_file_newline(monkeypatch):
    use_agent_key(monkeypatch)
    monkeypatch.setenv("IDP_AGENT_ID", f"  {PRINCIPAL}\n")  # as read from a secret file
    assert AgentKey.from_config(env_settings(xaa=XAA.model_dump())).principal_id == PRINCIPAL


def test_parse_jwk():
    assert parse_jwk(json.dumps(JWK)) == parse_jwk(base64.b64encode(json.dumps(JWK).encode()).decode()) == JWK
    with pytest.raises(ValueError, match="base64-encoded JSON or raw JSON"):
        parse_jwk("not a key")


def test_invalid_jwk_raises_without_key_material():
    key = AgentKey(PRINCIPAL, {"kty": "RSA", "d": "secret-material"})
    with pytest.raises(ValueError, match="not an RSA private JWK") as info:
        key.assertion("https://idp.test/token")
    assert "secret-material" not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__


@pytest.mark.parametrize(
    ("headers", "token"),
    [
        ({EXTERNAL_HEADER: "abc"}, "abc"),
        ({"X-DataRobot-External-Access-Token": "Bearer abc"}, "abc"),
        ({EXTERNAL_HEADER: "  "}, None),
        ({}, None),
        ({"authorization": "Bearer dr-jwt"}, None),  # DataRobot's own credentials: never an IdP token
    ],
)
def test_idp_token_reads_only_the_external_header(headers, token):
    assert idp_token(headers) == token


# ── the exchange ──
async def test_exchange_sends_two_steps():
    idp = FakeIdP()
    key = AgentKey(PRINCIPAL, JWK, "http", ISSUER)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=idp.app())) as client:
        assert await exchange(PARAMS, "user-tok", key, client) == "final-for-id-jag-1"
    (url1, step1), (url2, step2) = idp.posts
    assert url1 == f"{ISSUER}/oauth2/v1/token" and url2 == PARAMS.token_url
    assert step1 == {
        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
        "subject_token": "user-tok",
        "subject_token_type": "urn:ietf:params:oauth:token-type:access_token",
        "requested_token_type": "urn:ietf:params:oauth:token-type:id-jag",
        "audience": CUSTOM_AS,
        "scope": "read_data dr.impersonation",
        "resource": "https://agent.test/aud",
        "client_assertion_type": "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
        "client_assertion": step1["client_assertion"],
    }
    assert step2 == {
        "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
        "assertion": "id-jag-1",
        "client_assertion_type": "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
        "client_assertion": step2["client_assertion"],
    }
    for url, form in idp.posts:  # each assertion is for its own token endpoint
        claims = assertion_claims(form)
        assert (claims["iss"], claims["sub"], claims["aud"]) == (PRINCIPAL, PRINCIPAL, url)
        assert claims["exp"] - claims["iat"] == 60 and claims["jti"]


def test_step1_has_no_resource_without_a_target_audience():
    params = FlowParams(ISSUER, CUSTOM_AS, PARAMS.token_url, target_audience=None)
    assert "resource" not in step1_payload(params, "t", "a")


@pytest.mark.parametrize("step", [1, 2])
async def test_exchange_failure_names_the_step_and_reason(step):
    idp = FakeIdP(fail_step=step)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=idp.app())) as client:
        with pytest.raises(XAAError, match=f"step {step} failed .*HTTP 400: step {step} says no") as info:
            await exchange(PARAMS, "user-tok", AgentKey(PRINCIPAL, JWK, "http", ISSUER), client)
    assert "user-tok" not in str(info.value)


@pytest.mark.parametrize(("age", "sent"), [(-60, True), (20, True), (120, False)])
async def test_expired_caller_token_is_not_sent(age, sent):
    """Past ``exp`` plus the leeway: ``SubjectTokenExpired`` before any request."""
    body = base64.urlsafe_b64encode(json.dumps({"exp": int(time.time()) - age}).encode()).decode().rstrip("=")
    token, idp = f"e30.{body}.sig", FakeIdP()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=idp.app())) as client:
        if sent:
            assert await exchange(PARAMS, token, AgentKey(PRINCIPAL, JWK, "http", ISSUER), client)
        else:
            with pytest.raises(SubjectTokenExpired, match="expired 1[12][0-9] s ago"):
                await exchange(PARAMS, token, AgentKey(PRINCIPAL, JWK, "http", ISSUER), client)
    assert bool(idp.posts) is sent


async def test_exchange_refuses_another_issuer():
    """A card or metadata naming another org AS gets nothing: the caller's token isn't sent."""
    idp = FakeIdP()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=idp.app())) as client:
        with pytest.raises(XAAError, match="is not xaa.trusted_issuer"):
            await exchange(PARAMS, "user-tok", AgentKey(PRINCIPAL, JWK, "http", "https://other.test"), client)
    assert idp.posts == []


# ── the okta_sdk exchange (the default xaa.token_exchange_impl) ──
class FakeOktaNetwork:
    """okta-client-python's ``NetworkInterface``: discovery and token endpoints of the org and
    custom authorization servers (``tests.fakes.idp``), recording each request."""

    def __init__(self) -> None:
        # The SDK parses the ID-JAG as a JWT.
        self.id_jag = jwt.encode({"sub": "ada@corp", "iss": ISSUER, "typ": "oauth-id-jag+jwt"}, "", algorithm="none")
        self.requests: list[tuple[str, str, dict[str, str]]] = []

    def send(self, request):
        from okta_client.authfoundation.networking import RawResponse

        method = getattr(request.method, "value", str(request.method))
        url = request.url.split("?")[0]
        self.requests.append((method, url, dict(parse_qsl((request.body or b"").decode()))))
        bodies = {
            f"{ISSUER}/.well-known/oauth-authorization-server": {
                "issuer": ISSUER,
                "authorization_endpoint": f"{ISSUER}/oauth2/v1/authorize",
                "token_endpoint": f"{ISSUER}/oauth2/v1/token",
                "jwks_uri": f"{ISSUER}/oauth2/v1/keys",
                "grant_types_supported": ["urn:ietf:params:oauth:grant-type:token-exchange"],
            },
            f"{CUSTOM_AS}/.well-known/oauth-authorization-server": {
                "issuer": CUSTOM_AS,
                "authorization_endpoint": f"{CUSTOM_AS}/v1/authorize",
                "token_endpoint": PARAMS.token_url,
                "jwks_uri": f"{CUSTOM_AS}/v1/keys",
                "grant_types_supported": ["urn:ietf:params:oauth:grant-type:jwt-bearer"],
            },
            f"{ISSUER}/oauth2/v1/keys": {"keys": []},
            f"{CUSTOM_AS}/v1/keys": {"keys": []},
            f"{ISSUER}/oauth2/v1/token": {
                "access_token": self.id_jag,
                "token_type": "N_A",
                "issued_token_type": "urn:ietf:params:oauth:token-type:id-jag",
                "expires_in": 300,
            },
            PARAMS.token_url: {"access_token": "final-from-sdk", "token_type": "Bearer", "expires_in": 3600},
        }
        if url not in bodies:
            raise ValueError(f"unexpected {method} {url}")
        body = json.dumps(bodies[url]).encode()
        return RawResponse(status_code=200, headers={"content-type": "application/json"}, body=body)

    def posts(self) -> list[tuple[str, dict[str, str]]]:
        return [(url, form) for method, url, form in self.requests if method == "POST"]


async def test_okta_sdk_exchange_sends_two_steps():
    network = FakeOktaNetwork()
    token = await exchange(PARAMS, "user-tok", AgentKey(PRINCIPAL, JWK, issuer=ISSUER), network=network)
    assert token == "final-from-sdk"
    (url1, step1), (url2, step2) = network.posts()
    assert url1 == f"{ISSUER}/oauth2/v1/token" and url2 == PARAMS.token_url
    assert {k: step1[k] for k in ("grant_type", "subject_token", "subject_token_type", "requested_token_type")} == {
        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
        "subject_token": "user-tok",
        "subject_token_type": "urn:ietf:params:oauth:token-type:access_token",
        "requested_token_type": "urn:ietf:params:oauth:token-type:id-jag",
    }
    assert (step1["audience"], step1["resource"]) == (CUSTOM_AS, "https://agent.test/aud")
    assert set(step1["scope"].split()) == {"read_data", "dr.impersonation"}
    assert (step2["grant_type"], step2["assertion"]) == ("urn:ietf:params:oauth:grant-type:jwt-bearer", network.id_jag)
    for url, form in network.posts():
        claims = assertion_claims(form)
        assert (claims["iss"], claims["sub"], claims["aud"]) == (PRINCIPAL, PRINCIPAL, url)


async def test_okta_sdk_exchange_goes_through_the_client_and_its_retries():
    """With a client, the SDK's requests use it: a 503 on the first one is retried."""
    from types import SimpleNamespace

    from backend.platform.resilience import RetryTransport

    fake, statuses = FakeOktaNetwork(), []

    def handler(request: httpx.Request) -> httpx.Response:
        if not statuses:
            statuses.append(503)
            return httpx.Response(503)
        sent = SimpleNamespace(method=request.method, url=str(request.url), body=request.content)
        raw = fake.send(sent)
        return httpx.Response(raw.status_code, headers=dict(raw.headers), content=raw.body)

    async def no_wait(_: float) -> None:
        return None

    transport = RetryTransport(httpx.MockTransport(handler), sleep=no_wait)
    async with httpx.AsyncClient(transport=transport) as client:
        token = await exchange(PARAMS, "user-tok", AgentKey(PRINCIPAL, JWK, issuer=ISSUER), client)
    assert token == "final-from-sdk" and statuses == [503]
    assert [url for url, _ in fake.posts()] == [f"{ISSUER}/oauth2/v1/token", PARAMS.token_url]


async def test_run_tokens_reuse_an_exchanged_token_for_at_most_max_age():
    """IDN-7: an exchanged token is reused for ``max_age`` seconds after the exchange, then the
    next call exchanges again. A token without a readable ``exp`` is never reused."""
    now = [100.0]
    made: list[str] = []

    def maker(token: str):
        async def make() -> str:
            made.append(token)
            return token

        return make

    valid = jwt.encode({"exp": int(time.time()) + 600}, "k" * 32, algorithm="HS256")

    class Key:  # the cache holds the run's ``credentials`` object weakly
        pass

    class Run:
        credentials = Key()

    run, caller = Run(), user_token(exp=int(time.time()) + 600)
    tokens = RunTokens(max_age=60, clock=lambda: now[0])
    assert await tokens.get(run, "t", caller, maker(valid)) == valid
    now[0] += 59
    await tokens.get(run, "t", caller, maker(valid))
    assert len(made) == 1
    now[0] += 2
    await tokens.get(run, "t", caller, maker(valid))
    assert len(made) == 2
    await tokens.get(run, "opaque", caller, maker("not-a-jwt"))
    await tokens.get(run, "opaque", caller, maker("not-a-jwt"))
    assert len(made) == 4
    off = RunTokens(max_age=0)
    await off.get(run, "t", caller, maker(valid))
    await off.get(run, "t", caller, maker(valid))
    assert len(made) == 6
    with pytest.raises(SubjectTokenExpired):  # checked before reuse
        await tokens.get(run, "t", user_token(exp=int(time.time()) - 120), maker(valid))
