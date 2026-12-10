"""Cross-application access (XAA) to MCP servers: the settings from the server's protected-resource metadata or
its ``xaa`` in workflow.yaml, and each call carrying the caller's exchanged token."""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest

from backend.platform.identity import Caller
from core.config import XAAConfig, XAATarget
from core.credentials import EXTERNAL_HEADER
from core.xaa import FlowParams
from plugins.mcp.client import McpServer, discover
from plugins.mcp.xaa import RETRY_AFTER, lazy_params, metadata_url, params_from_metadata
from tests.backend.platform.test_credentials_run import raw
from tests.fakes.flaky import FailFirst
from tests.fakes.gateway import ok
from tests.fakes.idp import AGENT_KEY, CUSTOM_AS, ISSUER, PARAMS, XAA_SECTION, FakeIdP, user_token
from tests.fakes.runner_rig import run
from tests.plugins.mcp.test_mcp_run import QUERY, plugin, query, rig, started, stub, tool_results  # noqa: F401 - fixtures

BLOCK = {
    "token_exchange": {"trusted_issuer": ISSUER, "audience": CUSTOM_AS},
    "token_request": {
        "token_url": PARAMS.token_url,
        "audience": "https://agent.test/aud",
        "scopes": ["dr.impersonation"],
    },
}
DOC = {"cross_application_access": BLOCK, "scopes_supported": ["read_data", "dr.impersonation"]}
PINNED = {
    "exchange_audience": CUSTOM_AS,
    "token_url": PARAMS.token_url,
    "token_audience": "https://agent.test/aud",
    "scopes": ["read_data", "dr.impersonation"],
}


@pytest.mark.parametrize(
    ("url", "path"),
    [
        ("https://foo:8081/bar/mcp", "/bar"),
        ("https://foo:8081/bar/mcp/", "/bar"),
        ("https://foo:8081/bar", "/bar"),
        ("https://foo:8081/bar/mcp-workload-1/mcp", "/bar/mcp-workload-1"),  # not cut early
    ],
)
def test_metadata_url(url, path):
    assert metadata_url(url) == f"https://foo:8081{path}/.well-known/oauth-protected-resource"


def test_params_from_metadata_ask_for_the_published_scopes():
    """``scopes_supported``, not the block's own ``token_request.scopes``: that alone opens no tool."""
    assert params_from_metadata(DOC) == PARAMS


@pytest.mark.parametrize("scopes", [None, [], ["", "  ", 3]])
def test_unprescribed_scopes_ask_for_none(scopes):
    doc = {"cross_application_access": BLOCK, "scopes_supported": scopes}
    assert params_from_metadata(doc).scopes == []


def test_optional_fields_default():
    block = {**BLOCK, "token_request": {"token_url": PARAMS.token_url}}
    params = params_from_metadata({"cross_application_access": block})
    assert params.target_audience is None and params.token_endpoint_auth_method == "private_key_jwt"


@pytest.mark.parametrize("key", ["x_cross_application_access", "urn:datarobot:nat_mcp_xaa_client", "xaa_metadata"])
def test_only_the_unprefixed_block_is_read(key):
    with pytest.raises(ValueError, match="no 'cross_application_access' block"):
        params_from_metadata({key: BLOCK})


@pytest.mark.parametrize("missing", ["token_exchange", "token_request"])
def test_incomplete_block(missing):
    block = {k: v for k, v in BLOCK.items() if k != missing}
    with pytest.raises(ValueError, match=f"missing {missing}"):
        params_from_metadata({"cross_application_access": block})


class World:
    """The IdP and the MCP server's metadata, behind one transport."""

    def __init__(self, doc: dict | None = DOC) -> None:
        self.idp = FakeIdP()
        self.doc = doc
        self.metadata_hits: list[str] = []
        idp = httpx.ASGITransport(app=self.idp.app())

        async def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/.well-known/oauth-protected-resource"):
                self.metadata_hits.append(str(request.url))
                return httpx.Response(200, json=self.doc) if self.doc else httpx.Response(404)
            return await idp.handle_async_request(request)

        self.transport = httpx.MockTransport(handle)


def ada(token: str | None = None) -> Caller:
    return Caller("ada", "user:ada", headers={EXTERNAL_HEADER: token or user_token()})


def xaa_started(rig, world: World | None = None, mcp=None, agent_xaa=XAA_SECTION, key=True, **server):  # noqa: F811
    """The stub as an ``auth: xaa`` server (``server``: its other keys), with ``agent_xaa`` as the
    top-level ``xaa`` section and, with ``key``, the agent's key."""
    mcp = mcp or plugin(rig, xaa_transport=world and world.transport)
    keys = AGENT_KEY if key else {}
    return started(rig, mcp=mcp, servers=stub(rig, auth="xaa", **server), xaa=agent_xaa, **keys)


async def test_listing_and_calls_carry_the_exchanged_token(rig, monkeypatch, caplog):  # noqa: F811
    world, token = World(), user_token()
    async with xaa_started(rig, world) as services:
        assert world.metadata_hits == [] and rig.stub.requests == []  # nothing is read at startup
        rig.gateway.script(query(), ok("done"))
        with caplog.at_level(logging.DEBUG):
            assert (await run(services, "t1", "q", caller=ada(token))).finished
        assert world.metadata_hits == [metadata_url(rig.stub.url)]
    sent = rig.stub.requests
    assert {"tools/list", "tools/call"} <= {r["method"] for r in sent}
    assert all(r["headers"]["authorization"].startswith("Bearer final-for-id-jag-") for r in sent)
    assert all("x-datarobot-authorization-context" not in r["headers"] for r in sent)
    assert {form["subject_token"] for _, form in world.idp.posts if "subject_token" in form} == {token}
    assert world.idp.posts[0][1]["scope"] == "read_data dr.impersonation"
    assert token not in caplog.text


async def test_the_xaa_requests_retry_a_503(rig, monkeypatch):  # noqa: F811
    world = World()
    flaky = FailFirst(world.transport)  # the metadata read gets the 503
    async with xaa_started(rig, mcp=plugin(rig, xaa_transport=flaky)) as services:
        rig.gateway.script(query(), ok("done"))
        assert (await run(services, "t1", "q", caller=ada())).finished
    assert flaky.failed == 1 and world.metadata_hits == [metadata_url(rig.stub.url)]
    assert all(r["headers"]["authorization"].startswith("Bearer final-for-id-jag-") for r in rig.stub.requests)


@pytest.mark.parametrize("forward", [False, True])
async def test_inbound_headers_are_forwarded_only_when_on(rig, monkeypatch, forward):  # noqa: F811
    world, token = World(), user_token()
    caller = Caller(
        "ada",
        "user:ada",
        headers={EXTERNAL_HEADER: token, "x-datarobot-user-id": "u-1", "x-user-email": "ada@example.com"},
    )
    async with xaa_started(rig, world, forward_inbound_headers=forward) as services:
        rig.gateway.script(query(), ok("done"))
        assert (await run(services, "t1", "q", caller=caller)).finished
    for r in rig.stub.requests:
        assert r["headers"].get("x-datarobot-user-id") == ("u-1" if forward else None)
        assert EXTERNAL_HEADER not in r["headers"] and "x-user-email" not in r["headers"]
        assert r["headers"]["authorization"].startswith("Bearer final-for-id-jag-")


@pytest.mark.parametrize(("expires_in", "exchanges"), [(600, 1), (30, 3)])
async def test_a_run_exchanges_once_while_the_token_is_valid(rig, monkeypatch, expires_in, exchanges):  # noqa: F811
    """Listing and two tool calls: one exchange; a token inside the expiry margin is not reused."""
    world = World()
    world.idp.expires_in = expires_in
    async with xaa_started(rig, world) as services:
        rig.gateway.script(query(call_id="c1"), query(call_id="c2"), ok("done"))
        assert (await run(services, "t1", "q", caller=ada())).finished
    assert len(rig.stub.calls(QUERY)) == 2
    assert len(world.idp.posts) == 2 * exchanges


async def test_a_rejected_token_is_dropped_and_the_next_call_exchanges_again(rig, monkeypatch):  # noqa: F811
    world = World()
    world.idp.expires_in = 600
    async with xaa_started(rig, world) as services:
        rig.stub.recorder.call_status = 401

        def recover(request):  # the server takes the next token
            rig.stub.recorder.call_status = 0
            return query(call_id="c2")(request)

        rig.gateway.script(query(call_id="c1"), recover, ok("done"))
        assert (await run(services, "t1", "q", caller=ada())).finished
    first, second = (m["content"] for m in tool_results(rig))
    assert "rejected (401) and dropped" in first and "ACME" in second
    assert len(world.idp.posts) == 4  # the listing's exchange, then one more after the drop


async def test_pinned_settings_skip_the_metadata(rig, monkeypatch):  # noqa: F811
    world = World(doc=None)
    async with xaa_started(rig, world, xaa=PINNED) as services:
        rig.gateway.script(query(), ok("done"))
        assert (await run(services, "t1", "q", caller=ada())).finished
    assert world.metadata_hits == []
    assert FlowParams.for_target(XAAConfig(**XAA_SECTION), XAATarget(**PINNED)) == PARAMS
    assert rig.stub.calls(QUERY)


def test_pinned_exchange_audience_defaults_to_the_agents():
    agent = XAAConfig(**XAA_SECTION, exchange_audience=CUSTOM_AS, token_url=f"{ISSUER}/own/token")
    target = XAATarget(**{k: v for k, v in PINNED.items() if k != "exchange_audience"})
    assert FlowParams.for_target(agent, target) == PARAMS


async def test_pinned_settings_need_an_exchange_audience(rig, monkeypatch):  # noqa: F811
    target = {k: v for k, v in PINNED.items() if k != "exchange_audience"}
    with pytest.raises(ValueError, match="exchange_audience"):
        async with xaa_started(rig, World(doc=None), xaa=target):
            pass


async def test_no_idp_token_pauses_the_listing_for_sign_in(rig, monkeypatch):  # noqa: F811
    """Listing needs the caller's IdP token: without one the run pauses before the model sees any
    tool. Resumed by a request with the token, it lists and calls. Resumed without, no tools."""
    world = World()
    async with xaa_started(rig, world) as services:
        for thread, resumed_by, tools in (("t1", ada(), True), ("t2", Caller("ada", "user:ada"), False)):
            rig.gateway.requests.clear()
            rig.stub.recorder.reset()
            (interrupt,) = (await run(services, thread, "hello", caller=Caller("ada", "user:ada"))).interrupts()
            assert interrupt.reason == "credential_required" and raw(interrupt)["acquire"]["method"] == "signin"
            assert rig.stub.requests == [] and rig.gateway.requests == []
            payload = {"acquired": True, "credential": raw(interrupt)["credential"]}
            answer = [{"interruptId": interrupt.id, "status": "resolved", "payload": payload}]
            rig.gateway.script(ok("hi"))
            second = await run(services, thread, resume=answer, caller=resumed_by)
            assert second.finished and not second.interrupts()
            assert (QUERY in json.dumps(rig.gateway.requests[0].get("tools", []))) is tools


async def test_failed_exchange_on_a_call_is_a_tool_error(rig, monkeypatch):  # noqa: F811
    world = World()
    world.idp.fail_step, world.idp.fail_after = 1, 1  # the listing's exchange works, the call's fails
    async with xaa_started(rig, world) as services:
        rig.gateway.script(query(), ok("done"))
        assert (await run(services, "t1", "q", caller=ada())).finished
    assert not rig.stub.calls(QUERY)
    (message,) = tool_results(rig)
    assert "temporarily unavailable" in message["content"]


async def test_no_metadata_leaves_the_server_out(rig, monkeypatch, caplog):  # noqa: F811
    world = World(doc={"resource": "x"})
    with caplog.at_level(logging.WARNING):
        async with xaa_started(rig, world) as services:
            rig.gateway.script(ok("hi"))
            assert (await run(services, "t1", "hello", caller=ada())).finished
    assert "no 'cross_application_access' block" in caplog.text
    assert QUERY not in json.dumps(rig.gateway.requests[0].get("tools", []))


async def test_xaa_needs_the_xaa_section(rig, monkeypatch):  # noqa: F811
    with pytest.raises(ValueError, match="xaa section"):
        async with xaa_started(rig, agent_xaa=None):
            pass


async def test_xaa_needs_the_agent_key(rig):  # noqa: F811
    with pytest.raises(ValueError, match="IDP_AGENT_ID"):
        async with xaa_started(rig, key=False):
            pass


async def test_a_slow_exchange_doesnt_use_the_listing_timeout(rig):  # noqa: F811
    async def slow(ctx):  # an exchange slower than the listing budget
        await asyncio.sleep(1.2)
        return {}

    tools = await discover([McpServer("stub", rig.stub.url)], {"stub": slow}, None, timeout=1.0)
    assert tools and {(t.metadata or {}).get("mcp_server") for t in tools} == {"stub"}


async def test_a_rejection_drops_only_that_servers_token(rig, monkeypatch):  # noqa: F811
    world = World()
    mcp = plugin(rig, xaa_transport=world.transport)
    async with xaa_started(rig, mcp=mcp):
        assert mcp.toolset.refresh is not None
        assert mcp.toolset.refresh(object(), "global") is False  # not an XAA server


async def test_metadata_is_read_once_and_a_failure_is_retried_later():
    """Read on first use and kept. A failure is kept ``RETRY_AFTER`` seconds, then tried again."""
    hits, now = [], [0.0]
    good = {"cross_application_access": {"token_exchange": {"trusted_issuer": ISSUER, "audience": CUSTOM_AS},
                                         "token_request": {"token_url": f"{CUSTOM_AS}/v1/token"}}}  # fmt: skip

    def handler(request):
        hits.append(request.url.path)
        return httpx.Response(503 if len(hits) == 1 else 200, json=good)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        load = lazy_params("s", "http://mcp.test/mcp", client, timeout=1, clock=lambda: now[0])
        for _ in range(2):  # the failure is remembered: one request
            with pytest.raises(httpx.HTTPStatusError):
                await load()
        now[0] = RETRY_AFTER
        assert (await load()).trusted_issuer == ISSUER
        assert (await load()).trusted_issuer == ISSUER  # kept
    assert len(hits) == 2
