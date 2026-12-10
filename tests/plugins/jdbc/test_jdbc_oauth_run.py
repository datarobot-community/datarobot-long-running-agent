"""JDBC sources on the credential seam, end to end over HTTP (oauth_app): an oauth source with no
grant pauses with credential_required and resumes once; a write asks for the credential first,
then approval; rejected logins (static and oauth). The datarobot backend talks to the fake JDBC
routes, which accept only tokens the fake platform issued (or the configured static password)."""

from __future__ import annotations

import pytest

from plugins.jdbc import JdbcPlugin
from tests.fakes.gateway import ok, tool_call
from tests.fakes.jdbc import EXECUTE, PREVIEW, FakeJdbcRoutes
from tests.fakes.oauth import answer, interrupts, oauth_app_fixture, raw, tool_messages  # noqa: F401 - fixture

IDENTITY = {"kind": "token", "provider": "github", "target": "gh", "scopes": [], "fields": []}
GH = {
    "display_name": "GitHub warehouse",
    "url": "jdbc:snowflake://acme.snowflakecomputing.com/?db=SALES",
    "credentials": {"kind": "oauth", "provider": "github"},
    "parameters": {"authenticator": "oauth", "token": "{credential.access_token}"},
}
STATIC = {
    "url": "jdbc:postgresql://db.example/sales",
    "credentials": {"kind": "static", "name": "sales_pg"},
    "parameters": {"user": "{credential.user}", "password": "{credential.password}"},
}
QUERY = tool_call("sql_query", {"source": "gh", "sql": "SELECT id, name, active FROM users"}, "call_q")
WRITE = tool_call(
    "sql_execute", {"source": "gh", "sql": "DELETE FROM users WHERE active = ?", "bind": [False]}, "call_w"
)


@pytest.fixture
def jdbc(oauth_app, monkeypatch):
    def make(sources=None):
        routes = FakeJdbcRoutes(rows=2)
        rig = oauth_app(
            extra_plugins=(JdbcPlugin(transport=routes.transport),),
            sections={"jdbc": {"sources": sources or {"gh": GH}}},
        )
        routes.accept = lambda p: p.get("token") in rig.component.issued or p.get("password") == "pw-ok"
        rig.routes = routes
        return rig

    return make


async def test_oauth_source_without_grant_pauses_then_runs_once_with_the_issued_token(jdbc):
    rig = jdbc()
    rig.gateway.script(QUERY)
    (found,) = interrupts(await rig.run("t1", "users?"))
    assert found["reason"] == "credential_required" and found["toolCallId"] == "call_q"
    assert raw(found)["credential"] == IDENTITY and raw(found)["acquire"] == {"method": "oauth", "provider": "github"}
    assert raw(found)["source"] == "gh" and rig.routes.requests == []
    await rig.connect()
    rig.gateway.script(ok("Two users."))
    events = await rig.run("t1", resume=answer([found]))
    assert interrupts(events) == []
    (call,) = rig.routes.calls(PREVIEW)
    assert call["body"]["parameters"] == {"authenticator": "oauth", "token": rig.component.issued[-1]}
    assert '"name-1"' in tool_messages(events)[0]["content"]


async def test_write_asks_for_the_credential_first_then_approval_and_never_twice(jdbc):
    rig = jdbc({"gh": {**GH, "write": {"approval": "impact"}}})
    order: list[list[str]] = []
    rig.gateway.script(WRITE)
    first = interrupts(await rig.run("t1", "delete inactive"))
    order.append([i["reason"] for i in first])
    await rig.connect()
    second = interrupts(await rig.run("t1", resume=answer(first)))
    order.append([i["reason"] for i in second])
    assert order == [["credential_required"], ["tool_approval"]]
    assert "Estimated rows affected: 7" in second[0]["message"]  # the COUNT ran with the new token
    assert rig.routes.calls(EXECUTE) == []
    count_calls = len(rig.routes.calls(PREVIEW))
    rig.gateway.script(ok("Deleted."))
    third = await rig.run(
        "t1", resume=[{"interruptId": second[0]["id"], "status": "resolved", "payload": {"approved": True}}]
    )
    assert interrupts(third) == []
    (execute,) = rig.routes.calls(EXECUTE)
    assert execute["body"]["bindParams"] == [False]
    assert execute["body"]["parameters"]["token"] in rig.component.issued
    assert len(rig.routes.calls(PREVIEW)) == count_calls + 1  # the impact COUNT replays; nothing is asked again
    assert tool_messages(third)[0]["content"].startswith("Executed on GitHub warehouse")


async def test_static_source_rejected_twice_is_a_readable_error(jdbc, monkeypatch):
    monkeypatch.setenv("SALES_PG_USER", "svc")
    monkeypatch.setenv("SALES_PG_PASSWORD", "pw-wrong")
    rig = jdbc({"sales": STATIC})
    rig.gateway.script(tool_call("sql_query", {"source": "sales", "sql": "SELECT 1 AS a"}, "call_s"), ok("Failed."))
    events = await rig.run("t1", "x")
    assert interrupts(events) == []
    assert len(rig.routes.calls(PREVIEW)) == 2  # one re-resolve
    (message,) = tool_messages(events)
    assert "rejected the login for source sales (mapped properties: password, user)" in message["content"]
    assert "pw-wrong" not in message["content"]


async def test_static_source_resolves_from_env(jdbc, monkeypatch):
    monkeypatch.setenv("SALES_PG_USER", "svc")
    monkeypatch.setenv("SALES_PG_PASSWORD", "pw-ok")
    rig = jdbc({"sales": STATIC})
    rig.gateway.script(tool_call("sql_query", {"source": "sales", "sql": "SELECT 1 AS a"}, "call_s"), ok("ok"))
    events = await rig.run("t1", "x")
    (call,) = rig.routes.calls(PREVIEW)
    assert call["body"]["parameters"] == {"user": "svc", "password": "pw-ok"}
    assert tool_messages(events)[0]["content"].startswith('{"source": "sales"')


async def test_oauth_source_with_a_stored_grant_rejected_twice_asks_again(jdbc):
    rig = jdbc()
    await rig.connect()
    rig.gateway.script(QUERY, ok("ok"))
    assert interrupts(await rig.run("t0", "users?")) == []
    rig.routes.accept = lambda p: False
    rig.gateway.script(QUERY)
    found = interrupts(await rig.run("t1", "users?"))
    assert [i["reason"] for i in found] == ["credential_required"]
    assert raw(found[0])["credential"] == IDENTITY
    assert (await rig.providers())["github"]["connected"] is False  # the grant was dropped


async def test_oauth_source_just_connected_then_rejected_is_an_error_after_one_call(jdbc):
    rig = jdbc()
    rig.gateway.script(QUERY)
    found = interrupts(await rig.run("t1", "users?"))
    await rig.connect()
    rig.routes.accept = lambda p: False
    rig.gateway.script(ok("Rejected."))
    events = await rig.run("t1", resume=answer(found))
    assert interrupts(events) == []
    assert len(rig.routes.calls(PREVIEW)) == 1
    assert "connected github, but the service rejected it" in tool_messages(events)[0]["content"]


async def test_list_sources_reports_connected_without_pausing(jdbc):
    import json

    rig = jdbc({"gh": GH, "demo": {"backend": "duckdb", "url": ":memory:"}})
    rig.gateway.script(tool_call("list_sources", {}, "call_l"), ok("listed"))
    events = await rig.run("t1", "sources?")
    assert interrupts(events) == []
    listed = {s["name"]: s["connected"] for s in json.loads(tool_messages(events)[0]["content"])}
    assert listed == {"gh": False, "demo": True}
    await rig.connect()
    rig.gateway.script(tool_call("list_sources", {}, "call_l2"), ok("listed"))
    events = await rig.run("t2", "sources?")
    assert {s["name"]: s["connected"] for s in json.loads(tool_messages(events)[0]["content"])}["gh"] is True


async def test_two_sources_on_one_provider_share_the_grant(jdbc):
    """Each source's spec has its own target (shown in the prompt), so a prompt names the source
    it came from; the grant is the provider's, so connecting once serves both sources."""
    rig = jdbc({"gh": GH, "gh2": {**GH, "display_name": "Second"}})
    rig.gateway.script(QUERY)
    found = interrupts(await rig.run("t1", "users?"))
    assert raw(found[0])["source"] == "gh"
    await rig.connect()
    rig.gateway.script(ok("ok"))
    await rig.run("t1", resume=answer(found))
    rig.gateway.script(tool_call("sql_query", {"source": "gh2", "sql": "SELECT 1 AS a"}, "call_2"), ok("ok"))
    assert interrupts(await rig.run("t2", "again")) == []
    assert len(rig.routes.calls(PREVIEW)) == 2


@pytest.mark.parametrize("capture", [False, True], ids=["content-off", "content-on"])
async def test_issued_tokens_reach_only_the_jdbc_route(oauth_app, fake, caplog, spans, capture):
    import logging

    from tests.backend.platform.test_credentials_run import _decoded

    caplog.set_level(logging.DEBUG)
    routes = FakeJdbcRoutes(rows=2)
    rig = oauth_app(
        extra_plugins=(JdbcPlugin(transport=routes.transport),),
        sections={"jdbc": {"sources": {"gh": {**GH, "write": True}}}},
        otel_capture_message_content=capture,
    )
    routes.accept = lambda p: p.get("token") in rig.component.issued
    rig.gateway.script(WRITE)
    first = interrupts(await rig.run("t1", "delete inactive"))
    await rig.connect()
    second = interrupts(await rig.run("t1", resume=answer(first)))
    rig.gateway.script(ok("Deleted."))
    await rig.run("t1", resume=[{"interruptId": second[0]["id"], "status": "resolved", "payload": {"approved": True}}])
    tokens = list(rig.component.issued)
    assert tokens and any(r["body"]["parameters"]["token"] in tokens for r in routes.requests)  # positive control
    haystack = [caplog.text, *_decoded(rig.payloads), *rig.bodies, *_decoded(rig.gateway.requests)]
    for session in fake.sessions.values():
        haystack += _decoded(session.wire()) + _decoded(session.events)
    for span in spans.get_finished_spans():
        haystack += _decoded(dict(span.attributes or {})) + [str(e.attributes) for e in span.events]
    text = "\n".join(haystack)
    assert "Executed on GitHub warehouse" in text
    for token in tokens:
        assert token not in text, token
