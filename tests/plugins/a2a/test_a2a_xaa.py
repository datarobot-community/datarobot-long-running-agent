"""Outbound XAA over A2A: reading a remote card's settings, and
delegations that exchange the caller's token (from the request, or stored with the thread)."""

from __future__ import annotations

import json
import logging
import uuid

import httpx
import pytest
from a2a.client.card_resolver import parse_agent_card

from core.credentials import EXTERNAL_HEADER, Caller, Credential, CredentialSpec
from core.xaa import AgentKey, FlowParams
from plugins.a2a.client import RemoteAgent, RemoteAgentSpec
from plugins.a2a.server import CardConfig, agent_card, card_json
from plugins.a2a.xaa import card_params
from tests.backend.platform.test_credentials_run import raw
from tests.fakes.a2a import StubA2AServer
from tests.fakes.gateway import ok
from tests.fakes.idp import (
    AGENT_KEY,
    CUSTOM_AS,
    ISSUER,
    JWK,
    PARAMS,
    PRINCIPAL,
    XAA_SECTION,
    FakeIdP,
    user_token,
)
from tests.fakes.runner_rig import CALLER, run
from tests.plugins.a2a.test_a2a_client import APPROVAL, Hosts, delegate, gateway, services, sync_hosts  # noqa: F401 - fixtures


def served(xaa: FlowParams | None = None, external_id: str | None = None, workload_id: str | None = None) -> dict:
    config = CardConfig("n", "d", [{"id": "chat"}], xaa=xaa, external_id=external_id, workload_id=workload_id)
    return card_json(agent_card(config, "https://a/"))


# ── reading a remote card ──
def test_card_params_round_trip_and_snake_case():
    assert card_params(parse_agent_card(served(PARAMS))) == PARAMS
    card = served(PARAMS)
    ext = card["capabilities"]["extensions"][0]["params"]
    ext["token_exchange"] = {"trusted_issuer": ISSUER, "audience": CUSTOM_AS}
    ext["token_request"] = {"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer"}
    ext["token_endpoint_auth_method"] = ext.pop("tokenEndpointAuthMethod")
    del ext["tokenExchange"], ext["tokenRequest"]
    params = card_params(parse_agent_card(card))
    assert (params.trusted_issuer, params.exchange_audience, params.target_audience) == (ISSUER, CUSTOM_AS, None)


def test_card_params_errors():
    with pytest.raises(ValueError, match="no 'oauth2' security scheme"):
        card_params(parse_agent_card(served()))
    card = served(PARAMS)
    card["capabilities"]["extensions"] = []
    with pytest.raises(ValueError, match="no XAA extension"):
        card_params(parse_agent_card(card))
    card = served(PARAMS)
    del card["capabilities"]["extensions"][0]["params"]["tokenExchange"]["trustedIssuer"]
    with pytest.raises(ValueError, match=r"missing tokenExchange\.trustedIssuer"):
        card_params(parse_agent_card(card))


# ── outbound ──
async def test_delegation_exchanges_the_callers_token(services, gateway, monkeypatch, caplog):  # noqa: F811
    stub, idp = StubA2AServer(xaa=PARAMS), FakeIdP()
    s = services(
        {"remote": stub},
        agents={"remote": {"url": "http://remote.test/a2a", "auth": "xaa"}},
        sections={"xaa": XAA_SECTION},
        **AGENT_KEY,
    )
    s.rpc.transports["idp.test"] = httpx.ASGITransport(app=idp.app())
    token = user_token()
    gateway.script(delegate("remote"), ok("Done."))
    with caplog.at_level(logging.DEBUG):
        result = await run(
            s, str(uuid.uuid4()), "go", caller=Caller("ada", "user:ada", headers={EXTERNAL_HEADER: token})
        )
    assert result.finished
    assert stub.auth == ["Bearer final-for-id-jag-1"]
    assert idp.posts[0][1]["subject_token"] == token
    assert token not in caplog.text and "final-for-id-jag-1" not in caplog.text


@pytest.mark.parametrize("card_auth", [None, "Bearer user-tok"])
async def test_card_fetched_on_first_use_with_the_idp_token(card_auth):
    """A card not fetched at startup is fetched from the configured URL with the caller's raw IdP
    token, as v1 does, so a remote whose card needs the caller's identity works."""
    stub, idp = StubA2AServer(xaa=PARAMS, card_auth=card_auth), FakeIdP()
    hosts = Hosts({"remote.test": stub.app("http://remote.test"), "idp.test": idp.app()})
    from plugins.a2a.client import Pool

    remote = RemoteAgent(
        RemoteAgentSpec("remote", "http://remote.test/a2a/.well-known/agent-card.json", auth="xaa"),
        None,
        Pool(timeout=5, transport=hosts),
        key=AgentKey(PRINCIPAL, JWK, "http", ISSUER),
    )

    class Ctx:
        async def credential(self, spec):
            assert spec == CredentialSpec("token", "external")
            return Credential({"access_token": "user-tok"})

    assert await remote.xaa_headers(Ctx()) == {"Authorization": "Bearer final-for-id-jag-1"}
    assert stub.card_hits == ["Bearer user-tok"]


async def test_delegation_without_an_idp_token_pauses_for_sign_in(services, gateway, monkeypatch):  # noqa: F811
    """No IdP token on the request or stored: the run pauses (``credential_required``, method
    ``signin``). The answer is a new request; with the token on it, the delegation goes on."""
    stub, idp = StubA2AServer(xaa=PARAMS), FakeIdP()
    s = services(
        {"remote": stub},
        agents={"remote": {"url": "http://remote.test/a2a", "auth": "xaa"}},
        sections={"xaa": XAA_SECTION},
        **AGENT_KEY,
    )
    s.rpc.transports["idp.test"] = httpx.ASGITransport(app=idp.app())
    thread = str(uuid.uuid4())
    gateway.script(delegate("remote"), ok("Done."))
    (interrupt,) = (await run(s, thread, "go")).interrupts()
    assert interrupt.reason == "credential_required" and stub.auth == []
    assert raw(interrupt)["acquire"] == {"method": "signin", "provider": "external"}
    answer = [
        {
            "interruptId": interrupt.id,
            "status": "resolved",
            "payload": {"acquired": True, "credential": raw(interrupt)["credential"]},
        }
    ]
    signed_in = Caller(CALLER.user, CALLER.scope, headers={EXTERNAL_HEADER: user_token()})
    assert (await run(s, thread, resume=answer, caller=signed_in)).finished
    assert stub.auth == ["Bearer final-for-id-jag-1"]


async def test_sign_in_answered_without_a_token_is_an_error_result(services, gateway, monkeypatch):  # noqa: F811
    """Asked once: an answer that still brings no token ends the call with an error, not a loop."""
    stub = StubA2AServer(xaa=PARAMS)
    s = services(
        {"remote": stub},
        agents={"remote": {"url": "http://remote.test/a2a", "auth": "xaa"}},
        sections={"xaa": XAA_SECTION},
        **AGENT_KEY,
    )
    thread = str(uuid.uuid4())
    gateway.script(delegate("remote"), ok("Done."))
    (interrupt,) = (await run(s, thread, "go")).interrupts()
    payload = {"acquired": True, "credential": raw(interrupt)["credential"]}
    second = await run(s, thread, resume=[{"interruptId": interrupt.id, "status": "resolved", "payload": payload}])
    assert second.finished and not second.interrupts() and stub.auth == []


def test_xaa_agent_needs_the_agent_key_and_section(services, monkeypatch):  # noqa: F811
    agents = {"remote": {"url": "http://remote.test/a2a", "auth": "xaa"}}
    with pytest.raises(ValueError, match="IDP_AGENT_ID"):
        services({"remote": StubA2AServer()}, agents=agents, sections={"xaa": XAA_SECTION})
    with pytest.raises(ValueError, match="the xaa section"):
        services({"remote": StubA2AServer()}, agents=agents, **AGENT_KEY)


async def test_approval_without_the_token_uses_the_stored_one(services, gateway, monkeypatch):  # noqa: F811
    """Started over A2A with the user's IdP token, paused by the remote, approved from the browser
    (no IdP token): the resume exchanges the token stored with the thread. Gone once it completes."""
    stub, idp = StubA2AServer(xaa=PARAMS, script=[("input-required", [APPROVAL]), ("completed", "Sent.")]), FakeIdP()
    s = services(
        {"remote": stub},
        agents={"remote": {"url": "http://remote.test/a2a", "auth": "xaa"}},
        sections={"xaa": XAA_SECTION},
        session_secret_key="s" * 32,
        **AGENT_KEY,
    )
    s.rpc.transports["idp.test"] = httpx.ASGITransport(app=idp.app())
    token, thread = user_token(), str(uuid.uuid4())
    gateway.script(delegate("remote"), ok("Done."))
    first = await run(s, thread, "send", caller=Caller("ada", "user:ada", headers={EXTERNAL_HEADER: token}))
    (interrupt,) = first.interrupts()
    answer = [{"interruptId": interrupt.id, "status": "resolved", "payload": {"approved": True}}]
    second = await run(s, thread, resume=answer, caller=Caller("ada", "user:ada"))
    assert second.finished
    assert [form["subject_token"] for _, form in idp.posts if "subject_token" in form] == [token, token]
    assert stub.auth == ["Bearer final-for-id-jag-1", "Bearer final-for-id-jag-3"]
    assert await s.store.get("request_tokens", "user:ada", thread) is None  # dropped when the run completed


async def test_a_rejected_token_is_dropped_and_the_next_delegation_exchanges_again(services, gateway, monkeypatch):  # noqa: F811
    stub, idp = StubA2AServer(xaa=PARAMS, reject_rpc=1), FakeIdP()
    idp.expires_in = 600
    s = services(
        {"remote": stub},
        agents={"remote": {"url": "http://remote.test/a2a", "auth": "xaa"}},
        sections={"xaa": XAA_SECTION},
        **AGENT_KEY,
    )
    s.rpc.transports["idp.test"] = httpx.ASGITransport(app=idp.app())
    caller = Caller("ada", "user:ada", headers={EXTERNAL_HEADER: user_token()})
    gateway.script(delegate("remote", "c1"), delegate("remote", "c2"), ok("Done."))
    assert (await run(s, str(uuid.uuid4()), "go", caller=caller)).finished
    assert "rejected and dropped" in json.dumps(gateway.requests[1]["messages"])
    assert len(stub.auth) == 1 and len(idp.posts) == 4  # exchanged again for the second delegation
