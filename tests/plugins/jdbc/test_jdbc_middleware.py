"""JdbcMiddleware called directly with fake requests (no graph): source checks, the approval
request it raises, decisions, error mapping, fail-closed and the sync path."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain.agents.middleware import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.errors import GraphInterrupt

import plugins.jdbc.middleware as mw
from backend.platform.credentials import Credential, CredentialNeeded, CredentialRejected, CredentialSpec
from plugins.jdbc.backends import JdbcError, build_backends
from plugins.jdbc.middleware import JdbcMiddleware
from plugins.jdbc.sources import parse_sources
from plugins.jdbc.tools import JdbcToolkit
from tests.plugins.jdbc.test_jdbc_tools import CONFIG, Ctx, Runtime

CONFIG = {
    **CONFIG,
    "sqlonly": {**CONFIG["demo"], "write": {"approval": "sql"}},
    "auto": {**CONFIG["demo"], "write": {"approval": "none"}},
    "pgw": {"url": "jdbc:postgresql://h/d", "credentials": {"kind": "static"}, "write": True},
}


@pytest.fixture
async def middleware():
    sources = parse_sources(CONFIG)
    kit = JdbcToolkit(
        sources, build_backends(sources, endpoint="https://dr.example", token="t"), write_file=lambda p, c: None
    )
    yield JdbcMiddleware(kit)
    await kit.aclose()


@pytest.fixture
def asked(monkeypatch):
    """Every approval request raised; answered from ``asked.answers`` (default: approve)."""

    class Asked(list):
        answers: list[Any]

    requests = Asked()

    def fake_interrupt(value):
        requests.append(value)
        return requests.answers.pop(0) if requests.answers else {"decisions": [{"type": "approve"}]}

    requests.answers = []
    monkeypatch.setattr(mw, "interrupt", fake_interrupt)
    return requests


def request(middleware, name, args, ctx=None, call_id="call_1"):
    tool = {t.name: t for t in middleware.tools}[name]
    call = {"name": name, "args": args, "id": call_id, "type": "tool_call"}
    return ToolCallRequest(tool_call=call, tool=tool, state={}, runtime=Runtime(ctx or Ctx(), call_id))


async def run(middleware, req):
    async def handler(r):
        result = await r.tool.coroutine(runtime=r.runtime, **r.tool_call["args"])
        return ToolMessage(content=result, tool_call_id=r.tool_call["id"], name=r.tool_call["name"])

    return await middleware.awrap_tool_call(req, handler)


async def count(middleware, source="demo"):
    msg = await run(
        middleware, request(middleware, "sql_query", {"source": source, "sql": "SELECT count(*) AS n FROM orders"})
    )
    return json.loads(msg.content)["rows"][0][0]


async def test_impact_approval_request_shape_and_approve(middleware, asked):
    sql = "UPDATE orders SET status = ? WHERE status = ?"
    msg = await run(
        middleware, request(middleware, "sql_execute", {"source": "demo", "sql": sql, "bind": ["held", "pending"]})
    )
    assert msg.status != "error" and msg.content == "Executed on Demo: 30 rows affected."
    (value,) = asked
    (action,) = value["action_requests"]
    assert value["review_configs"] == [{"action_name": "sql_execute", "allowed_decisions": ["approve", "reject"]}]
    assert action["name"] == "sql_execute"
    assert action["args"] == {
        "source": "demo",
        "sql": sql,
        "bind": ["held", "pending"],
        "impact": {"statement": "UPDATE", "objects": ["orders"], "rows": 30, "estimate": True},
    }
    assert action["description"].splitlines() == [
        "Run this write on Demo (demo)?",
        "Estimated rows affected: 30 (an estimate: no transaction spans the count and the write)",
        "",
        sql,
        'Binds: ["held", "pending"]',
    ]


async def test_reject_leaves_data_unchanged(middleware, asked):
    asked.answers.append({"decisions": [{"type": "reject", "message": "not today"}]})
    msg = await run(middleware, request(middleware, "sql_execute", {"source": "demo", "sql": "DELETE FROM orders"}))
    assert msg.status == "error"
    assert msg.content == "The user rejected this write: not today. Nothing was executed. Don't retry unless they ask."
    assert await count(middleware) == "120"


async def test_sql_policy_shows_sql_only_and_none_skips_the_prompt(middleware, asked):
    await run(
        middleware, request(middleware, "sql_execute", {"source": "sqlonly", "sql": "DELETE FROM orders WHERE id = 1"})
    )
    (value,) = asked
    assert "impact" not in value["action_requests"][0]["args"]
    assert (
        value["action_requests"][0]["description"]
        == "Run this write on Demo (sqlonly)?\n\nDELETE FROM orders WHERE id = 1"
    )
    msg = await run(
        middleware, request(middleware, "sql_execute", {"source": "auto", "sql": "DELETE FROM orders WHERE id = 1"})
    )
    assert len(asked) == 1 and msg.content == "Executed on Demo: 1 rows affected."


@pytest.mark.parametrize(
    ("sql", "line"),
    [
        (
            "INSERT INTO orders VALUES (500, 1, 1.0, 'new', DATE '2026-01-01'), (501, 1, 1.0, 'new', DATE '2026-01-01')",
            "Rows affected: 2 (rows in the statement)",
        ),
        (
            "INSERT INTO orders SELECT id + 1000, customer_id, amount, status, ordered_on FROM orders WHERE id < 4",
            "Estimated rows affected: 3",
        ),
        (
            "MERGE INTO orders USING customers ON orders.id = customers.id WHEN MATCHED THEN DELETE",
            "impact unknown: MERGE",
        ),
        ("DROP TABLE customers", "impact unknown: DDL (DROP TABLE customers)"),
        ("DELETE FROM orders WHERE nope = 1", "impact unknown: count failed (DuckDB error"),
    ],
)
async def test_impact_lines(middleware, asked, sql, line):
    asked.answers.append({"decisions": [{"type": "reject"}]})
    await run(middleware, request(middleware, "sql_execute", {"source": "demo", "sql": sql}))
    assert line in asked[0]["action_requests"][0]["description"]


async def test_read_only_or_unknown_source_is_refused_before_approval_or_execute(middleware, asked):
    for source, text in (("ro", "is read-only"), ("nope", "Unknown source 'nope'")):
        msg = await run(middleware, request(middleware, "sql_execute", {"source": source, "sql": "DELETE FROM orders"}))
        assert msg.status == "error" and text in msg.content
    assert asked == [] and await count(middleware, "ro") == "120"


async def test_credential_first_then_approval(middleware, asked):
    spec = CredentialSpec("basic", "pgw", target="pgw")
    needed = CredentialNeeded(spec, {"method": "form"})
    with pytest.raises(CredentialNeeded):
        await run(
            middleware,
            request(middleware, "sql_execute", {"source": "pgw", "sql": "DELETE FROM t"}, Ctx({"pgw": needed})),
        )
    assert asked == []


async def test_errors_become_tool_messages_but_credential_errors_and_interrupts_propagate(middleware, asked):
    msg = await run(middleware, request(middleware, "sql_query", {"source": "demo", "sql": "SELECT nope FROM orders"}))
    assert msg.status == "error" and msg.content.startswith("DuckDB error")
    spec = CredentialSpec("basic", "pg", target="pg")

    async def raising(exc):
        async def handler(_r):
            raise exc

        return handler

    read = request(
        middleware,
        "sql_query",
        {"source": "pg", "sql": "SELECT 1"},
        Ctx({"pg": Credential({"user": "u", "password": "p"})}),
    )
    with pytest.raises(CredentialRejected):
        await middleware.awrap_tool_call(read, await raising(CredentialRejected(spec)))
    with pytest.raises(GraphInterrupt):
        await middleware.awrap_tool_call(read, await raising(GraphInterrupt(())))
    msg = await middleware.awrap_tool_call(read, await raising(RuntimeError("s3cret")))
    assert (
        msg.status == "error"
        and msg.content.startswith("sql_query failed (RuntimeError)")
        and "s3cret" not in msg.content
    )
    msg = await middleware.awrap_tool_call(read, await raising(JdbcError("readable")))
    assert msg.content == "readable"
    write = request(middleware, "sql_execute", {"source": "auto", "sql": "DELETE FROM orders WHERE id = 2"})
    msg = await middleware.awrap_tool_call(write, await raising(CredentialRejected(spec, "rejected")))
    assert msg.status == "error" and "write did not run" in msg.content  # a write is never retried


def test_sync_path_refuses_jdbc_tools_and_passes_others(middleware):
    req = request(middleware, "sql_query", {"source": "demo", "sql": "SELECT 1"})
    msg = middleware.wrap_tool_call(req, lambda r: pytest.fail("handler must not run"))
    assert msg.status == "error" and "async path" in msg.content
    other = ToolCallRequest(
        tool_call={"name": "x", "args": {}, "id": "c", "type": "tool_call"}, tool=None, state={}, runtime=None
    )
    assert middleware.wrap_tool_call(other, lambda r: "passed") == "passed"


def test_tools_carried_and_write_tools_optional(middleware):
    assert [t.name for t in middleware.tools] == [
        "list_sources",
        "list_tables",
        "describe_table",
        "sql_query",
        "sql_execute",
    ]
    read_only = JdbcMiddleware(middleware.toolkit, include_write=False)
    assert "sql_execute" not in [t.name for t in read_only.tools]
