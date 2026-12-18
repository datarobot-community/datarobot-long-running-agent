"""The Global MCP plugin end to end: AgentRunner.run with the fake Gateway and Memory Service,
against the stub MCP server (tests/plugins/mcp/mock_server.py) on a real port."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx2
import jwt
import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain_core.tools import tool
from starlette.testclient import TestClient

import backend.graph
from backend.extensions import hookimpl
from backend.loader import Profile
from backend.platform.credentials import Credential, CredentialNeeded, CredentialSpec, requires_credential
from backend.platform.identity import Caller
from backend.server.factory import build_services, create_app
from plugins.mcp import MCPPlugin
from plugins.mcp.auth_context import HEADER
from plugins.mcp.middleware import CREDENTIAL_HINT
from tests.backend.platform.test_credentials_run import _decoded
from tests.backend.test_plugin_host import PLUGIN_ENV
from tests.conftest import fake_settings
from tests.fakes.gateway import FakeGateway, ok, tool_call, tool_calls
from tests.fakes.runner_rig import FAST, Rig, install, run
from tests.plugins.mcp.server import SECRET, closed_port_url

CATALOG = {"catalog_list_datastores", "catalog_browse_datastore", "catalog_query_datastore"}
QUERY = "catalog_query_datastore"
DR = CredentialSpec("token", "datarobot")


@pytest.fixture
async def rig(fake, monkeypatch, stub_server, spans):  # noqa: F811
    for name in (*PLUGIN_ENV, "SESSION_SECRET_KEY", "MCP_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    rig = Rig(gateway, fake, {"agent_profile": "bare"})
    rig.stub = stub_server
    yield rig
    await rig.aclose()


def plugin(rig, **kwargs) -> MCPPlugin:
    return MCPPlugin(**kwargs)


def stub(rig, **fields: Any) -> dict[str, Any]:
    """The stub's entry in ``mcp.servers``."""
    return {"stub": {"url": rig.stub.url, **fields}}


@asynccontextmanager
async def started(
    rig,
    *extra,
    mcp: MCPPlugin | None = None,
    servers: dict[str, Any] | None = None,
    header_providers: tuple[str, ...] = (),
    xaa: dict[str, Any] | None = None,
    timeout: float | None = None,
    **overrides,
):
    """The app's services with ``servers`` (default: the stub) as workflow.yaml's ``mcp.servers``."""
    plugins = (*extra, mcp or plugin(rig))
    sections: dict[str, Any] = {"mcp": {"servers": servers or stub(rig), **({"timeout": timeout} if timeout else {})}}
    sections["credentials"] = {"header_providers": list(header_providers)}
    if xaa is not None:
        sections["xaa"] = xaa
    values = {**FAST, "session_secret_key": SECRET, **rig.overrides, **overrides, **sections}
    settings = fake_settings(plugins, **values)
    services = build_services(settings, plugins)
    rig.built.append(services)
    async with services.extensions.lifespan():
        yield services


def model_tools(request: dict[str, Any]) -> dict[str, dict]:
    return {t["function"]["name"]: t["function"] for t in request.get("tools", [])}


def tool_results(rig, call: int = -1) -> list[dict]:
    return [m for m in rig.gateway.requests[call]["messages"] if m["role"] == "tool"]


def query(ds: str = "ds-1", call_id: str = "call_q"):
    return tool_call(QUERY, {"datastore_id": ds, "sql": "select * from orders"}, call_id)


def claims(request: dict) -> dict:
    return jwt.decode(request["headers"][HEADER.lower()], SECRET, algorithms=["HS256"])


async def test_discovered_tools_and_schemas_reach_the_model(rig):
    async with started(rig) as services:
        rig.gateway.script(ok("hi"))
        assert (await run(services, "t1", "hello")).finished
    tools = model_tools(rig.gateway.requests[0])
    assert CATALOG <= set(tools)
    params = tools[QUERY]["parameters"]
    assert set(params["properties"]) == {"datastore_id", "sql", "offset", "limit"}
    assert set(params["required"]) == {"datastore_id", "sql"}
    assert "main agent" in tools[QUERY]["description"]
    (listing,) = [r for r in rig.stub.requests if r["method"] == "tools/list"]
    assert listing["headers"]["authorization"] == "Bearer t"  # the run's headers: the app token fallback here
    assert HEADER.lower() in listing["headers"]  # the caller's signed context, as on calls


async def test_query_rows_reach_the_model(rig):
    async with started(rig) as services:
        rig.gateway.script(query(), ok("ACME leads."))
        result = await run(services, "t1", "top customers?")
    assert result.finished and not result.failed
    (message,) = tool_results(rig)
    assert "ACME" in message["content"] and message["tool_call_id"] == "call_q"
    (call,) = rig.stub.calls(QUERY)
    assert call["arguments"] == {"datastore_id": "ds-1", "sql": "select * from orders"}


async def test_every_call_request_carries_bearer_and_signed_context(rig):
    caller = Caller("u", "user:u", headers={"x-datarobot-user-id": "uid-1", "x-user-email": "u@example.com"})
    async with started(rig) as services:
        discovery = len(rig.stub.requests)
        rig.gateway.script(query(), ok("done"))
        assert (await run(services, "t1", "q", caller=caller)).finished
    per_call = rig.stub.requests[discovery:]
    assert {r["method"] for r in per_call} >= {"initialize", "notifications/initialized", "tools/call"}
    for request in per_call:
        assert request["headers"]["authorization"] == "Bearer t"  # fake_settings' token, via the fallback
        assert claims(request)["user"] == {"id": "uid-1", "email": "u@example.com"}


class WhoResolver:
    """The caller's own DR token, by user (as a forwarded or OAuth-resolved token would be)."""

    name = "who"

    async def resolve(self, spec, ctx):
        if spec == DR and ctx.caller.user in {"alice", "bob"}:
            return Credential({"access_token": f"tok-{ctx.caller.user}"}, source=self.name)
        return None


@dataclass
class ResolverPlugin:
    resolver: Any
    name: str = "resolver-probe"

    @hookimpl
    def app_credential_resolvers(self, context):
        return {self.resolver.name: self.resolver}


def per_caller_step(request: httpx2.Request):
    """Order-independent for concurrent runs: query the caller's datastore, then answer."""
    body = json.loads(request.content)
    messages = body["messages"]
    if messages[-1]["role"] == "tool":
        return ok("done")(request)
    who = next(m["content"] for m in reversed(messages) if m["role"] == "user")
    return query(f"{who}-ds", f"call_{who}")(request)


@pytest.mark.parametrize("source", ["resolver", "forwarded-header"])
async def test_concurrent_callers_send_their_own_headers(rig, source):
    rig.gateway.default = per_caller_step
    alice, bob = Caller("alice", "user:a"), Caller("bob", "user:b")
    extra: tuple = (ResolverPlugin(WhoResolver()),)
    overrides: dict[str, Any] = {}
    if source == "forwarded-header":
        extra, overrides = (), {"header_providers": ("datarobot",)}
        alice = Caller("alice", "user:a", headers={"x-datarobot-datarobot-access-token": "tok-alice"})
        bob = Caller("bob", "user:b", headers={"x-datarobot-datarobot-access-token": "tok-bob"})
    async with started(rig, *extra, **overrides) as services:
        results = await asyncio.gather(
            *(run(services, f"t-{c.user}-{i}", c.user, caller=c) for c in (alice, bob) for i in range(2))
        )
    assert all(r.finished for r in results)
    calls = rig.stub.calls(QUERY)
    assert len(calls) == 4
    for call in calls:
        who = call["arguments"]["datastore_id"].removesuffix("-ds")
        assert call["headers"]["authorization"] == f"Bearer tok-{who}"
        assert claims(call)["user"]["id"] == who


async def test_parallel_calls_in_one_turn_each_carry_the_callers_headers(rig):
    async with started(rig, ResolverPlugin(WhoResolver())) as services:
        rig.gateway.script(
            tool_calls((QUERY, {"datastore_id": "ds-1", "sql": "a"}, "c1"), ("catalog_list_datastores", {}, "c2")),
            ok("ok"),
        )
        assert (await run(services, "t1", "both", caller=Caller("alice", "user:a"))).finished
    calls = rig.stub.calls()
    assert {c["tool"] for c in calls} == {QUERY, "catalog_list_datastores"}
    assert {c["headers"]["authorization"] for c in calls} == {"Bearer tok-alice"}


async def test_provider_tokens_are_forwarded_only_when_opted_in(rig):
    caller = Caller("u", "user:u", headers={"x-datarobot-probe-access-token": "probe-tok"})
    for forward, expected in (("probe", "probe-tok"), ("", None)):
        rig.stub.recorder.reset()
        servers = stub(rig, forward_providers=[forward] if forward else [])
        async with started(rig, servers=servers, header_providers=("probe",)) as services:
            rig.gateway.script(query(), ok("done"))
            assert (await run(services, f"t-{forward}", "q", caller=caller)).finished
        (call,) = rig.stub.calls(QUERY)
        assert call["headers"].get("x-datarobot-probe-access-token") == expected
    # Opted in at the plugin but readable by no resolver: a dead configuration, refused at startup.
    with pytest.raises(ValueError, match="MCP server 'stub' forward_providers 'probe' needs the 'probe' token"):
        async with started(rig, servers=stub(rig, forward_providers=["probe"])):
            pass


async def test_forwarded_provider_the_request_lacks_is_left_out(rig):
    """Readable by the chain (header provider) but not on this request: nothing to forward."""
    async with started(rig, servers=stub(rig, forward_providers=["probe"]), header_providers=("probe",)) as services:
        rig.gateway.script(query(), ok("done"))
        await run(services, "t-x", "q")
    assert "x-datarobot-probe-access-token" not in rig.stub.calls(QUERY)[0]["headers"]


async def test_missing_credential_is_a_readable_tool_error_not_a_run_error(rig, spans):
    async with started(rig) as services:
        rig.gateway.script(query("ds-nocred"), ok("You need a credential."))
        result = await run(services, "t1", "q")
    assert result.finished and not result.failed and "RUN_ERROR" not in result.types()
    (message,) = tool_results(rig)
    assert "default credentials were not found" in message["content"]  # the server's own text
    assert CREDENTIAL_HINT in message["content"]
    snapshot = [e for e in result.events if e.type.value == "MESSAGES_SNAPSHOT"][-1]
    assert [m for m in snapshot.messages if m.role == "tool"][0].error  # status=error reached AG-UI
    (span,) = [s for s in spans.get_finished_spans() if s.name == f"execute_tool {QUERY}"]
    assert span.attributes["error.type"] == "tool_error"


async def test_unreachable_server_leaves_the_tools_out(rig, caplog):
    caplog.set_level(logging.WARNING)
    async with started(rig, servers={"down": {"url": closed_port_url()}}) as services:
        rig.gateway.script(ok("hi"))
        assert (await run(services, "t1", "hello")).finished
    assert not CATALOG & set(model_tools(rig.gateway.requests[0]))
    assert "MCP server down: listing failed (ConnectError)" in caplog.text


def test_unreachable_server_does_not_stop_app_startup(rig, monkeypatch):
    mcp = plugin(rig)
    settings = fake_settings([mcp], agent_profile="bare", mcp={"servers": {"down": {"url": closed_port_url()}}})
    with TestClient(create_app(settings, [mcp])) as client:
        assert client.get("/api/health").status_code in (200, 404)


async def test_listing_is_bounded_in_total(rig, monkeypatch):
    import plugins.mcp.client as client

    async def hang(server, headers):
        await asyncio.sleep(30)

    monkeypatch.setattr(client, "_list_tools", hang)
    servers = {"a": stub(rig)["stub"], "b": stub(rig)["stub"]}
    loop = asyncio.get_running_loop()
    began = loop.time()
    async with started(rig, servers=servers, timeout=0.3) as services:
        rig.gateway.script(ok("hi"))
        assert (await run(services, "t1", "hello")).finished
    assert loop.time() - began < 1.5
    assert not CATALOG & set(model_tools(rig.gateway.requests[0]))


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (503, "temporarily unavailable"),
        (500, "temporarily unavailable"),
        (401, "rejected the credential"),
        (403, "rejected the credential"),
    ],
)
async def test_failing_server_after_listing_is_a_tool_error(rig, status, expected):
    async with started(rig) as services:
        rig.stub.recorder.call_status = status
        rig.gateway.script(query(), ok("Sorry."))
        result = await run(services, "t1", "q")
    assert result.finished and not result.failed
    (message,) = tool_results(rig)
    assert expected in message["content"] and "ACME" not in message["content"]


async def test_server_gone_after_listing_is_a_tool_error(rig):
    """The tools were listed, then the server went away (its tool now points at a closed port)."""
    import plugins.mcp.client as client

    mcp = plugin(rig)
    async with started(rig, mcp=mcp) as services:
        listed = await client._list_tools(client.McpServer("stub", rig.stub.url), {})
        gone = client.convert_mcp_tool_to_langchain_tool(
            None,
            next(t for t in listed if t.name == QUERY),
            server_name="stub",
            connection=client._connection(client.McpServer("stub", closed_port_url(), 2)),
            tool_interceptors=[client.CallerHeaders(lambda ctx: _app_headers())],
        )
        listed_by = mcp.toolset.lister
        assert listed_by is not None

        async def lister(ctx, ask):
            return [gone if t.name == QUERY else t for t in await listed_by(ctx, ask)]

        mcp.toolset.lister = lister
        rig.gateway.script(query(), ok("Sorry."))
        result = await run(services, "t1", "q")
    assert result.finished and not result.failed
    assert "temporarily unavailable (ConnectError)" in tool_results(rig)[0]["content"]


async def _app_headers() -> dict[str, str]:
    return {"Authorization": "Bearer t"}


async def test_a_call_that_hangs_is_cut_off(rig, monkeypatch):
    monkeypatch.setenv("MOCK_SLOW_SECONDS", "3")
    async with started(rig, timeout=0.5) as services:
        rig.gateway.script(query("ds-slow"), ok("Slow."))
        result = await run(services, "t1", "q")
    assert result.finished and result.elapsed < 5
    assert "temporarily unavailable (TimeoutError)" in tool_results(rig)[0]["content"]


async def test_mcp_tool_calls_get_execute_tool_spans(rig, spans):
    async with started(rig) as services:
        rig.gateway.script(query(), ok("done"))
        assert (await run(services, "t1", "q")).finished
    finished = spans.get_finished_spans()
    (agent,) = [s for s in finished if s.name.startswith("invoke_agent")]
    (span,) = [s for s in finished if s.name == f"execute_tool {QUERY}"]
    assert span.attributes["gen_ai.tool.name"] == QUERY and span.attributes["gen_ai.tool.call.id"] == "call_q"
    assert "error.type" not in span.attributes
    assert span.context.trace_id == agent.context.trace_id


@tool
async def catalog_list_datastores() -> str:
    """The app's own tool, with the same name as a Global MCP tool."""
    return "local-datastores"


async def test_registered_tools_win_over_mcp_tools_of_the_same_name(rig, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    monkeypatch.setitem(backend.graph.PROFILES, "mcp-shadow", lambda: Profile("You help.", [catalog_list_datastores]))
    async with started(rig, agent_profile="mcp-shadow") as services:
        rig.gateway.script(tool_call("catalog_list_datastores", {}, "c1"), ok("done"))
        assert (await run(services, "t1", "q")).finished
    names = [t["function"]["name"] for t in rig.gateway.requests[0]["tools"]]
    assert names.count("catalog_list_datastores") == 1 and QUERY in names
    assert tool_results(rig)[0]["content"] == "local-datastores"
    assert rig.stub.calls() == []
    assert "MCP tool catalog_list_datastores not offered" in caplog.text


class AsksForDR:
    """A resolver that can only ask the user for the DR token (credential_required)."""

    name = "asks"

    async def resolve(self, spec, ctx):
        if spec == DR:
            raise CredentialNeeded(spec, {"method": "test", "provider": "datarobot"})
        return None


@requires_credential(DR)
@tool
async def dr_report() -> str:
    """Needs the caller's own DataRobot token."""
    return "report"


async def test_app_token_fallback_does_not_silence_other_tools_credential_prompt(rig, monkeypatch):
    monkeypatch.setitem(backend.graph.PROFILES, "mcp-dr", lambda: Profile("You help.", [dr_report]))
    async with started(rig, ResolverPlugin(AsksForDR()), agent_profile="mcp-dr") as services:
        assert services.extensions.credential_resolvers.keys() == {"asks"}  # the plugin adds none
        rig.gateway.script(tool_call("dr_report", {}, "c1"))
        result = await run(services, "t1", "report")
        assert [i.reason for i in result.interrupts()] == ["credential_required"]
        # The MCP tool, same spec: falls back to the app token without prompting.
        rig.gateway.script(query(), ok("done"))
        assert (await run(services, "t2", "q")).finished
    assert rig.stub.calls(QUERY)[0]["headers"]["authorization"] == "Bearer t"


async def test_strict_identity_drops_the_app_token_fallback(rig, monkeypatch):
    # A per-user DataRobot source (header) passes the startup check; this request doesn't carry it.
    async with started(rig, strict_identity=True, header_providers=("datarobot",)) as services:
        rig.gateway.script(query(), ok("done"))
        await run(services, "t1", "q")
    # No caller token: nothing is listed with the app's, so the model is offered no MCP tool.
    assert not [r for r in rig.stub.requests if r["method"] == "tools/list"]
    assert not CATALOG & set(model_tools(rig.gateway.requests[0]))
    assert rig.stub.calls(QUERY) == []


async def test_strict_identity_without_a_user_datarobot_source_fails_at_startup(rig):
    with pytest.raises(ValueError, match="MCP tool calls needs the 'datarobot' token"):
        async with started(rig, strict_identity=True):
            pass


async def test_approval_gated_mcp_tool_pauses_then_runs(rig, monkeypatch):
    monkeypatch.setitem(backend.graph.PROFILES, "mcp-hitl", lambda: Profile("You help.", [], {QUERY: True}))
    async with started(rig, agent_profile="mcp-hitl") as services:
        rig.gateway.script(query())
        first = await run(services, "t1", "q")
        (interrupt,) = first.interrupts()
        assert interrupt.reason == "tool_approval" and rig.stub.calls() == []
        rig.gateway.script(ok("ACME."))
        resumed = await run(
            services, "t1", resume=[{"interruptId": interrupt.id, "status": "resolved", "payload": {"approved": True}}]
        )
    assert resumed.finished and len(rig.stub.calls(QUERY)) == 1
    assert "ACME" in tool_results(rig)[0]["content"]


class SeesTools(AgentMiddleware):
    name = "SeesTools"

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[set[str]] = []

    async def awrap_model_call(self, request, handler):
        self.seen.append({getattr(t, "name", None) or t.get("name") for t in request.tools})
        return await handler(request)


async def test_profile_middleware_after_the_plugin_sees_mcp_tools(rig, monkeypatch):
    sees = SeesTools()

    @dataclass(frozen=True)
    class WithMiddleware(Profile):
        @property
        def middleware(self):
            return [sees]

    monkeypatch.setitem(backend.graph.PROFILES, "mcp-sees", lambda: WithMiddleware("You help."))
    async with started(rig, agent_profile="mcp-sees") as services:
        rig.gateway.script(ok("hi"))
        assert (await run(services, "t1", "hi")).finished
    assert CATALOG <= sees.seen[0]


@pytest.mark.parametrize("capture", [False, True], ids=["content-off", "content-on"])
async def test_no_token_or_signed_context_anywhere(rig, fake, caplog, spans, capture):
    for name in (
        "",
        "backend",
        "plugins",
        "httpx",
        "httpcore",
        "mcp",
        "mcp.client.streamable_http",
        "langchain_mcp_adapters",
    ):
        caplog.set_level(logging.DEBUG, logger=name or None)
    resolver = WhoResolver()
    secret_caller = Caller("alice", "user:a", headers={"x-datarobot-probe-access-token": "probe-s3cret-tok"})
    async with started(
        rig,
        ResolverPlugin(resolver),
        servers=stub(rig, forward_providers=["probe"]),
        header_providers=("probe",),
        otel_capture_message_content=capture,
    ) as services:
        rig.gateway.script(query(), ok("ACME."))
        ok_run = await run(services, "t1", "q", caller=secret_caller)
        rig.gateway.script(query("ds-nocred"), ok("Missing."))
        nocred_run = await run(services, "t2", "q", caller=secret_caller)
    issued = {c["headers"][HEADER.lower()] for c in rig.stub.calls()}
    assert issued and all(t.startswith("eyJ") for t in issued)
    assert {c["headers"]["x-datarobot-probe-access-token"] for c in rig.stub.calls()} == {"probe-s3cret-tok"}
    secrets = [*issued, "tok-alice", "probe-s3cret-tok", SECRET]
    haystack: list[str] = [caplog.text]
    for result in (ok_run, nocred_run):
        haystack += [e.model_dump_json() for e in result.events]
    for session in fake.sessions.values():
        haystack += _decoded(session.wire()) + _decoded(session.events)
    for thread in ("t1", "t2"):
        haystack += _decoded(await services.threads.history("user:a", thread))
    haystack += _decoded(rig.gateway.requests)
    for span in spans.get_finished_spans():
        haystack += _decoded(dict(span.attributes or {})) + [str(e.attributes) for e in span.events]
    text = "\n".join(haystack)
    # Positive controls: the haystack sees tool output and the outgoing header names.
    assert "ACME" in text and "default credentials were not found" in text
    assert (
        "MCP call headers: ['Authorization', 'X-DataRobot-Authorization-Context', 'x-datarobot-probe-access-token']"
        in caplog.text
    )
    for value in secrets:
        assert value not in text, value[:12]
    # The outgoing headers' names may be logged, never a name: value pair.
    for name in ("authorization", HEADER.lower(), "x-datarobot-probe-access-token"):
        assert f"'{name}': 'B" not in text.lower() and f"{name}: e" not in text.lower()
