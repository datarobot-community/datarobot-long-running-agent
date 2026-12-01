"""XAA on the A2A server side: the agent card's auth blocks and
the inbound audience check."""

from __future__ import annotations

import json
import logging

import httpx
import pytest
from a2a.client.card_resolver import parse_agent_card

from core.credentials import EXTERNAL_HEADER
from core.xaa import FlowParams
from plugins.a2a.server import CardConfig, agent_card, card_json
from plugins.a2a.xaa import BEARER_DESCRIPTION, OAUTH2_DESCRIPTION, XAA_DESCRIPTION
from tests.conftest import fake_settings
from tests.fakes.idp import (
    CUSTOM_AS,
    ISSUER,
    PARAMS,
    user_token,
)
from tests.plugins.a2a.test_a2a_server import assert_registrable, gateway, make  # noqa: F401 - fixtures

XAA_ENV = {
    "XAA_TRUSTED_ISSUER": ISSUER,
    "XAA_EXCHANGE_AUDIENCE": CUSTOM_AS,
    "XAA_TOKEN_URL": f"{CUSTOM_AS}/v1/token",
    "XAA_TOKEN_AUDIENCE": "https://agent.test/aud",
    "XAA_SCOPES": "read_data,dr.impersonation",
}
CARD = "/a2a/.well-known/agent-card.json"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (*XAA_ENV, "XAA_CLAIM_VALIDATION", "A2A_EXTERNAL_ID", "A2A_PUBLIC_CARD", "A2A_PUBLIC_CARD_SKILLS"):
        monkeypatch.delenv(name, raising=False)


def served(xaa: FlowParams | None = None, external_id: str | None = None, workload_id: str | None = None) -> dict:
    config = CardConfig("n", "d", [{"id": "chat"}], xaa=xaa, external_id=external_id, workload_id=workload_id)
    return card_json(agent_card(config, "https://a/"))


# ── the agent card ──
def test_xaa_card():
    card = served(PARAMS)
    assert_registrable(card)
    assert card["securitySchemes"] == {
        "oauth2": {
            "type": "oauth2",
            "description": OAUTH2_DESCRIPTION,
            "flows": {
                "clientCredentials": {
                    "tokenUrl": PARAMS.token_url,
                    "scopes": {
                        "read_data": "Permission: read_data",
                        "dr.impersonation": "Permission: dr.impersonation",
                    },
                }
            },
        }
    }
    assert card["security"] == [{"oauth2": ["read_data", "dr.impersonation"]}]
    (ext,) = card["capabilities"]["extensions"]
    assert ext == {
        "uri": "urn:ietf:params:oauth:grant-type:jwt-bearer",
        "description": XAA_DESCRIPTION,
        "required": False,  # the A2A default
        "params": {
            "ref": {"scheme": "oauth2", "flow": "clientCredentials"},
            "tokenEndpointAuthMethod": "private_key_jwt",
            "tokenExchange": {
                "grantType": "urn:ietf:params:oauth:grant-type:token-exchange",
                "requestedTokenType": "urn:ietf:params:oauth:token-type:id-jag",
                "trustedIssuer": ISSUER,
                "audience": CUSTOM_AS,
            },
            "tokenRequest": {
                "grantType": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                "audience": "https://agent.test/aud",
            },
        },
    }


def test_default_card_offers_a_datarobot_bearer_token():
    card = served()
    assert card["securitySchemes"] == {
        "bearerAuth": {"type": "http", "scheme": "bearer", "description": BEARER_DESCRIPTION}
    }
    assert card["security"] == [{"bearerAuth": []}]
    assert "extensions" not in card["capabilities"]


def test_identity_extensions():
    by_uri = {
        e["uri"]: e for e in served(PARAMS, external_id="catalog-1", workload_id="wl-1")["capabilities"]["extensions"]
    }
    assert by_uri["urn:datarobot:agent:identity:internal"]["params"] == {"workload_id": "wl-1"}
    assert by_uri["urn:datarobot:agent:identity:internal"]["required"] is True
    assert by_uri["urn:datarobot:agent:identity:external"]["params"] == {"id": "catalog-1"}
    assert by_uri["urn:datarobot:agent:identity:external"]["required"] is False
    assert list(by_uri)[0] == "urn:ietf:params:oauth:grant-type:jwt-bearer"
    assert "urn:datarobot:agent:identity:internal" not in json.dumps(served(PARAMS))  # local: no workload


async def test_served_card_from_env(make, monkeypatch):  # noqa: F811
    for name, value in XAA_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("A2A_EXTERNAL_ID", "catalog-1")
    monkeypatch.setenv("A2A_PUBLIC_URL", "https://agents.example/a2a/")
    card = (await make().client.get(CARD)).json()
    assert_registrable(card)
    assert card["url"] == "https://agents.example/a2a/"
    assert card["securitySchemes"]["oauth2"]["flows"]["clientCredentials"]["tokenUrl"] == PARAMS.token_url
    assert parse_agent_card(card).name  # a2a-sdk clients still read it
    by_uri = {e["uri"]: e["params"] for e in card["capabilities"]["extensions"]}
    assert by_uri["urn:datarobot:agent:identity:external"] == {"id": "catalog-1"}


# ── who sees which card ──
IDENTITY_URIS = {"urn:datarobot:agent:identity:internal", "urn:datarobot:agent:identity:external"}


def anonymous(b) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=b.app), base_url="http://b.test")


@pytest.fixture
def with_card(make, monkeypatch):  # noqa: F811
    # An anonymous caller falls back to get_settings().default_user, which reads the environment.
    monkeypatch.setattr("backend.platform.identity.get_settings", lambda: fake_settings())

    def build(**env):
        for name, value in {**XAA_ENV, "A2A_EXTERNAL_ID": "catalog-1", **env}.items():
            monkeypatch.setenv(name, value)
        return make(workload_id="wl-1")

    return build


async def test_card_with_identity_is_full(with_card):
    card = (await with_card().client.get(CARD)).json()
    assert {e["uri"] for e in card["capabilities"]["extensions"]} >= IDENTITY_URIS
    assert card["skills"] and card["supportsAuthenticatedExtendedCard"] is True


async def test_card_without_identity_is_not_found_by_default(with_card, caplog):
    async with anonymous(with_card()) as client:
        with caplog.at_level(logging.INFO):
            response = await client.get(CARD)
    assert (response.status_code, response.json()) == (404, {"detail": "Not Found"})
    assert "A2A_PUBLIC_CARD is off" in caplog.text


@pytest.mark.parametrize("skills", ["false", "true"])
async def test_public_card_is_redacted(with_card, skills):
    async with anonymous(with_card(A2A_PUBLIC_CARD="true", A2A_PUBLIC_CARD_SKILLS=skills)) as client:
        card = (await client.get(CARD)).json()
    assert_registrable(card)
    uris = {e["uri"] for e in card["capabilities"]["extensions"]}
    assert not uris & IDENTITY_URIS and "urn:ietf:params:oauth:grant-type:jwt-bearer" in uris
    assert "oauth2" in card["securitySchemes"]
    assert bool(card["skills"]) is (skills == "true")


EXTENDED = {"jsonrpc": "2.0", "id": 1, "method": "agent/getAuthenticatedExtendedCard"}


async def test_email_header_is_not_identity_for_the_card(with_card):
    """Only x-datarobot-user-id counts: an email header can be set by anyone."""
    async with anonymous(with_card()) as client:
        response = await client.get(CARD, headers={"x-user-email": "eve@example.com"})
    assert response.status_code == 404


async def test_extended_card_needs_identity(with_card):
    b = with_card(A2A_PUBLIC_CARD="true")
    card = (await b.client.post("/a2a/", json=EXTENDED)).json()["result"]
    assert {e["uri"] for e in card["capabilities"]["extensions"]} >= IDENTITY_URIS and card["skills"]
    async with anonymous(b) as client:
        assert "error" in (await client.post("/a2a/", json=EXTENDED)).json()


# ── the inbound audience check ──
@pytest.fixture
def checked(make, monkeypatch):  # noqa: F811
    for name, value in XAA_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("XAA_CLAIM_VALIDATION", "true")
    return make()


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({}, 200),  # no IdP token: a DataRobot API token, or the gateway's business
        ({EXTERNAL_HEADER: user_token()}, 200),
        ({EXTERNAL_HEADER: f"Bearer {user_token()}"}, 200),
        ({EXTERNAL_HEADER: user_token(["other", "https://agent.test/aud"])}, 200),
        ({EXTERNAL_HEADER: user_token("https://other.test/aud")}, 401),
        ({EXTERNAL_HEADER: user_token("https://agent.test/au")}, 401),  # near miss, not a substring match
        ({EXTERNAL_HEADER: user_token("https://agent.test/aud/")}, 401),
        ({EXTERNAL_HEADER: user_token(None)}, 401),
        ({EXTERNAL_HEADER: user_token([])}, 401),
        ({EXTERNAL_HEADER: user_token(42)}, 401),
        ({EXTERNAL_HEADER: "not-a-jwt"}, 422),
        ({"authorization": f"Bearer {user_token('https://other.test/aud')}"}, 200),  # never read
        ({"authorization": "Basic dXNlcjpwdw=="}, 200),
    ],
)
@pytest.mark.parametrize("path", [CARD, "/api/threads", "/.well-known/agent-card.json"])
async def test_audience_check_on_every_route(checked, headers, status, path):
    response = await checked.client.get(path, headers=headers)
    assert response.status_code == status
    if status != 200:
        assert "aud" not in response.text.replace("audience", "") and "eyJ" not in response.text


async def test_audience_check_covers_a2a_rpc(checked):
    body = {"jsonrpc": "2.0", "id": 1, "method": "tasks/get", "params": {"id": "x"}}
    headers = {EXTERNAL_HEADER: user_token("https://other.test/aud")}
    assert (await checked.client.post("/a2a/", json=body, headers=headers)).status_code == 401


async def test_audience_check_reads_the_token_the_run_uses(checked):
    # IdentityMiddleware keeps the first of duplicate headers; the check must look at the same one.
    headers = [(EXTERNAL_HEADER, user_token("https://other.test/aud")), (EXTERNAL_HEADER, user_token())]
    assert (await checked.client.get(CARD, headers=headers)).status_code == 401


async def test_rejection_log_has_no_token(checked, caplog):
    token = user_token("https://other.test/aud")
    with caplog.at_level(logging.WARNING):
        await checked.client.get(CARD, headers={EXTERNAL_HEADER: token})
    assert "audience mismatch" in caplog.text and "https://other.test/aud" in caplog.text
    assert token not in caplog.text


def test_audience_check_needs_an_audience(make, monkeypatch):  # noqa: F811
    monkeypatch.setenv("XAA_CLAIM_VALIDATION", "true")
    with pytest.raises(ValueError, match="XAA_TOKEN_AUDIENCE"):
        make()
