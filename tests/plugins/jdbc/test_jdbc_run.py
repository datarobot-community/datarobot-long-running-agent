"""The JDBC plugin end to end: AgentRunner.run with the fake Gateway and Memory Service, a seeded
DuckDB source (plugins/jdbc/demo.sql) and, for the static-credential case, the fake DataRobot
JDBC routes (tests/fakes/jdbc.py)."""

from __future__ import annotations

import json
import logging
from typing import Any, cast

import httpx
import pytest

from backend.server.factory import build_services
from plugins.jdbc import DEMO_SEED, JdbcPlugin
from plugins.jdbc.backends import JdbcError
from tests.backend.platform.test_credentials_run import _decoded
from tests.backend.test_plugin_host import PLUGIN_ENV
from tests.conftest import fake_settings
from tests.fakes.gateway import FakeGateway, ok, tool_call, tool_calls
from tests.fakes.jdbc import PREVIEW, FakeJdbcRoutes
from tests.fakes.runner_rig import CALLER, FAST, Rig, install, run

SEED = str(DEMO_SEED)
JDBC_TOOLS = {"list_sources", "list_tables", "describe_table", "sql_query", "sql_execute"}
UPDATE = "UPDATE orders SET status = ? WHERE status = ?"


def demo(approval: str | None = "impact", **extra: Any) -> dict[str, Any]:
    source: dict[str, Any] = {
        "display_name": "Demo",
        "backend": "duckdb",
        "url": ":memory:",
        "seed": SEED,
        "max_rows": 500,
        "description": "Demo orders",
        **extra,
    }
    if approval is not None:
        source["write"] = {"approval": approval}
    return source


@pytest.fixture
async def rig(fake, monkeypatch):
    for name in PLUGIN_ENV:
        monkeypatch.delenv(name, raising=False)
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    rig = Rig(gateway, fake, {"agent_profile": "bare"})
    yield rig
    await rig.aclose()


class Started:
    """Services with a JdbcPlugin; ``executes`` counts backend writes per source."""

    def __init__(self, rig: Rig, sources: dict[str, Any], **overrides: Any) -> None:
        self.plugin = JdbcPlugin(transport=overrides.pop("transport", None))
        values = {**FAST, **rig.overrides, **overrides, "jdbc": {"sources": sources}}
        self.services = build_services(fake_settings([self.plugin], **values), [self.plugin])
        rig.built.append(self.services)
        kit = self.plugin._toolkit
        assert kit is not None
        self.kit = kit
        self.executes: list[str] = []
        for name, backend in self.kit.backends.items():
            original = backend.execute

            async def counted(conn, sql, bind, _original=original, _name=name):
                self.executes.append(_name)
                return await _original(conn, sql, bind)

            setattr(backend, "execute", counted)  # count each execute, then run it

    async def scalar(self, sql: str, source: str = "demo") -> str:
        result = await self.kit.backends[source].query(cast(Any, None), sql, None, 1)  # the fake ignores conn
        value = result.rows[0][0]
        assert value is not None
        return value

    async def aclose(self) -> None:
        await self.kit.aclose()


@pytest.fixture
async def started(rig):
    made: list[Started] = []

    def make(sources: dict[str, Any] | None = None, **overrides: Any) -> Started:
        made.append(s := Started(rig, sources or {"demo": demo()}, **overrides))
        return s

    yield make
    for s in made:
        await s.aclose()


def tool_messages(rig, call: int = -1) -> list[dict]:
    return [m for m in rig.gateway.requests[call]["messages"] if m["role"] == "tool"]


def model_tools(request: dict[str, Any]) -> set[str]:
    return {t["function"]["name"] for t in request.get("tools", [])}


def approve(interrupts, *answers: bool, reason: str | None = None) -> list[dict]:
    answers = answers or (True,) * len(interrupts)
    return [
        {
            "interruptId": i.id,
            "status": "resolved",
            "payload": {"approved": a, **({"reason": reason} if reason and not a else {})},
        }
        for i, a in zip(interrupts, answers, strict=True)
    ]


def execute(sql: str = UPDATE, bind: list | None = None, call_id: str = "call_x", source: str = "demo"):
    return tool_call(
        "sql_execute", {"source": source, "sql": sql, "bind": ["held", "pending"] if bind is None else bind}, call_id
    )


async def test_sql_query_rows_reach_the_model(rig, started):
    s = started()
    rig.gateway.script(
        tool_call("sql_query", {"source": "demo", "sql": "SELECT id, name FROM customers ORDER BY id"}, "call_q"),
        ok("Acme is first."),
    )
    result = await run(s.services, "t1", "customers?")
    assert result.finished and not result.failed
    assert JDBC_TOOLS <= model_tools(rig.gateway.requests[0])
    (message,) = tool_messages(rig)
    out = json.loads(message["content"])
    assert out["rows"][0] == ["1", "Acme"] and out["columns"][1] == {"name": "name", "type": "VARCHAR"}


async def test_large_result_is_a_results_file_the_agent_can_read(rig, started):
    s = started()
    rig.gateway.script(
        tool_call("sql_query", {"source": "demo", "sql": "SELECT * FROM orders ORDER BY id"}, "call_q"),
        tool_call("read_file", {"file_path": "/results/call_q.csv", "limit": 5}, "call_r"),
        ok("Read it."),
    )
    result = await run(s.services, "t1", "all orders")
    assert result.finished and not result.failed
    query, read = tool_messages(rig)
    out = json.loads(query["content"])
    assert out["file"] == "/results/call_q.csv" and out["file_rows"] == 120 and len(out["rows"]) == 50
    assert "id,customer_id,amount,status,ordered_on" in read["content"]
    # The tool card gets its result (the tool returns a plain string; the file is a state write).
    results = {e.tool_call_id for e in result.events if e.type.value == "TOOL_CALL_RESULT"}
    assert {"call_q", "call_r"} <= results


async def test_results_file_checkpoint_budget(rig, started, fake):
    """On record: a 120-row result (about 4 KB of CSV) checkpointed through the Memory Service."""
    s = started()
    rig.gateway.script(ok("warm"))
    assert (await run(s.services, "t-warm", "warm up")).finished  # first-run lookups (space, sessions)
    rig.gateway.script(tool_call("sql_query", {"source": "demo", "sql": "SELECT * FROM customers"}, "c1"), ok("small"))
    fake.reset_calls()
    assert (await run(s.services, "t-small", "small")).finished
    small = fake.total()
    rig.gateway.script(tool_call("sql_query", {"source": "demo", "sql": "SELECT * FROM orders"}, "c2"), ok("big"))
    fake.reset_calls()
    assert (await run(s.services, "t-big", "big")).finished
    big = fake.total()
    assert big == small, (small, big)  # the file rides in the same checkpoint writes: no extra calls


async def test_impact_approval_then_approve_executes_once(rig, started):
    s = started()
    rig.gateway.script(execute())
    first = await run(s.services, "t1", "hold pending orders")
    assert first.finished
    (interrupt,) = first.interrupts()
    assert interrupt.reason == "tool_approval"
    assert UPDATE in interrupt.message and "Estimated rows affected: 30" in interrupt.message
    action = interrupt.metadata["action"]
    assert action["name"] == "sql_execute"
    assert action["args"]["sql"] == UPDATE and action["args"]["bind"] == ["held", "pending"]
    assert action["args"]["impact"]["rows"] == 30
    assert interrupt.metadata["allowed_decisions"] == ["approve", "reject"]
    assert s.executes == [] and await s.scalar("SELECT count(*) FROM orders WHERE status = 'held'") == "0"
    rig.gateway.script(ok("Held 30 orders."))
    second = await run(s.services, "t1", resume=approve(first.interrupts()))
    assert second.finished and second.interrupts() == []
    assert s.executes == ["demo"]
    assert await s.scalar("SELECT count(*) FROM orders WHERE status = 'held'") == "30"
    (message,) = tool_messages(rig)
    assert message["content"] == "Executed on Demo: 30 rows affected."


async def test_deny_leaves_data_unchanged(rig, started):
    s = started()
    rig.gateway.script(execute("DELETE FROM orders", []))
    first = await run(s.services, "t1", "delete everything")
    assert "Estimated rows affected: 120" in first.interrupts()[0].message
    rig.gateway.script(ok("Okay, nothing deleted."))
    second = await run(s.services, "t1", resume=approve(first.interrupts(), False, reason="too much"))
    assert second.finished and second.interrupts() == [] and s.executes == []
    assert await s.scalar("SELECT count(*) FROM orders") == "120"
    (message,) = tool_messages(rig)
    assert message["content"].startswith("The user rejected this write: too much. Nothing was executed.")


async def test_sql_policy_shows_only_sql_and_none_skips_the_prompt(rig, started):
    s = started({"demo": demo("sql"), "auto": demo("none")})
    rig.gateway.script(execute())
    (interrupt,) = (await run(s.services, "t1", "x")).interrupts()
    assert "impact" not in interrupt.metadata["action"]["args"] and "Estimated" not in interrupt.message
    assert UPDATE in interrupt.message
    rig.gateway.script(execute(source="auto"), ok("done"))
    result = await run(s.services, "t2", "y")
    assert result.finished and result.interrupts() == [] and s.executes == ["auto"]


@pytest.mark.parametrize(
    ("sql", "line"),
    [
        ("INSERT INTO customers VALUES (9, 'New', 'south'), (10, 'Newer', 'south')", "Rows affected: 2"),
        (
            "INSERT INTO customers SELECT id + 100, name, region FROM customers WHERE region = 'west'",
            "Estimated rows affected: 3",
        ),
        (
            "MERGE INTO customers USING orders ON customers.id = orders.id WHEN MATCHED THEN DELETE",
            "impact unknown: MERGE",
        ),
        ("DROP TABLE customers", "impact unknown: DDL (DROP TABLE customers)"),
        ("garbage here !!", "impact unknown: the statement could not be parsed"),
    ],
)
async def test_impact_descriptions(rig, started, sql, line):
    s = started()
    rig.gateway.script(execute(sql, []))
    (interrupt,) = (await run(s.services, "t1", "x")).interrupts()
    assert line in interrupt.message and sql in interrupt.message


async def test_failed_count_on_resume_does_not_block_the_approved_write(rig, started):
    s = started()
    rig.gateway.script(execute())
    first = await run(s.services, "t1", "x")
    backend = s.kit.backends["demo"]
    original = backend.query

    async def failing(conn, sql, bind, max_rows):
        if "COUNT(*) AS n" in sql:
            raise JdbcError("transient")
        return await original(conn, sql, bind, max_rows)

    backend.query = failing
    rig.gateway.script(ok("done"))
    second = await run(s.services, "t1", resume=approve(first.interrupts()))
    assert second.finished and second.interrupts() == [] and s.executes == ["demo"]
    backend.query = original
    assert await s.scalar("SELECT count(*) FROM orders WHERE status = 'held'") == "30"


async def test_two_parallel_writes_each_get_their_own_approval(rig, started):
    s = started()
    rig.gateway.script(
        tool_calls(
            ("sql_execute", {"source": "demo", "sql": "DELETE FROM orders WHERE id = ?", "bind": [1]}, "c1"),
            ("sql_execute", {"source": "demo", "sql": "DELETE FROM orders WHERE id = ?", "bind": [2]}, "c2"),
        )
    )
    first = await run(s.services, "t1", "delete 1 and 2")
    found = first.interrupts()
    assert [i.reason for i in found] == ["tool_approval", "tool_approval"]
    by_bind = {i.metadata["action"]["args"]["bind"][0]: i for i in found}
    rig.gateway.script(ok("Deleted 1."))
    resume = approve([by_bind[1], by_bind[2]], True, False)
    second = await run(s.services, "t1", resume=resume)
    assert second.finished and second.interrupts() == []
    assert s.executes == ["demo"]
    assert await s.scalar("SELECT string_agg(CAST(id AS VARCHAR), ',' ORDER BY id) FROM orders WHERE id < 4") == "2,3"
    contents = {m["tool_call_id"]: m["content"] for m in tool_messages(rig)}
    assert contents["c1"].startswith("Executed") and contents["c2"].startswith("The user rejected")


async def test_bad_sql_is_an_error_tool_message_not_a_run_error(rig, started):
    s = started()
    rig.gateway.script(
        tool_call("sql_query", {"source": "demo", "sql": "SELECT nope FROM orders"}, "call_q"), ok("Oops.")
    )
    result = await run(s.services, "t1", "x")
    assert result.finished and not result.failed
    (message,) = tool_messages(rig)
    assert message["content"].startswith("DuckDB error")
    snapshot = [e for e in result.events if e.type.value == "MESSAGES_SNAPSHOT"][-1]
    assert [m for m in snapshot.messages if m.role == "tool"][0].error


async def test_read_only_source_never_exposes_sql_execute(rig, started):
    s = started({"demo": demo(None)})
    rig.gateway.script(ok("hi"))
    assert (await run(s.services, "t1", "hello")).finished
    tools = model_tools(rig.gateway.requests[0])
    assert "sql_query" in tools and "sql_execute" not in tools


async def test_subagents_do_not_get_the_jdbc_tools(rig, started):
    from backend.graph import build_model
    from backend.platform.subagent_middleware import _gp_slot_names, harness_profile

    s = started()
    rig.gateway.script(
        tool_call("task", {"description": "Count orders", "subagent_type": "general-purpose"}, "call_task"),
        ok("I can't query from here."),
        ok("Done."),
    )
    assert (await run(s.services, "t1", "delegate")).finished
    main, sub = rig.gateway.requests[0], rig.gateway.requests[1]
    assert "Count orders" in rig.gateway.user_texts(1)  # the subagent's own model call
    assert JDBC_TOOLS <= model_tools(main)
    assert not JDBC_TOOLS & model_tools(sub)
    assert "main agent" in next(
        t["function"]["description"] for t in main["tools"] if t["function"]["name"] == "sql_execute"
    )
    model = build_model(s.services.settings)
    assert "Jdbc" not in _gp_slot_names(harness_profile(model), None, {"Jdbc"})


SECRET = "s3cret-static-pw"


@pytest.mark.parametrize("capture", [False, True], ids=["content-off", "content-on"])
async def test_static_source_parameters_come_from_env_and_never_leak(
    rig, started, monkeypatch, caplog, spans, fake, capture
):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("SALES_PG_USER", "svc_user")
    monkeypatch.setenv("SALES_PG_PASSWORD", SECRET)
    routes = FakeJdbcRoutes(rows=2)
    sources = {
        "sales": {
            "url": "jdbc:postgresql://db.example:5432/sales",
            "credentials": {"kind": "static", "name": "sales_pg"},
            "parameters": {"user": "{credential.user}", "password": "{credential.password}"},
        }
    }
    s = started(sources, transport=routes.transport, otel_capture_message_content=capture)
    rig.gateway.script(
        tool_call("sql_query", {"source": "sales", "sql": "SELECT id, name, active FROM users"}, "call_q"),
        ok("Two users."),
    )
    result = await run(s.services, "t1", "users?")
    assert result.finished and not result.failed
    (call,) = routes.calls(PREVIEW)
    assert call["body"]["parameters"] == {"user": "svc_user", "password": SECRET}
    assert json.loads(tool_messages(rig)[0]["content"])["rows"][0] == ["1", "name-1", "True"]
    haystack = [caplog.text, *_decoded([e.model_dump() for e in result.events]), *_decoded(rig.gateway.requests)]
    for session in fake.sessions.values():
        haystack += _decoded(session.wire()) + _decoded(session.events)
    haystack += _decoded(await s.services.threads.history(CALLER.scope, "t1"))
    for span in spans.get_finished_spans():
        haystack += _decoded(dict(span.attributes or {})) + [str(e.attributes) for e in span.events]
    text = "\n".join(haystack)
    assert "name-1" in text  # positive control
    assert SECRET not in text


async def test_pass_through_sql_error_is_an_error_tool_message(rig, started):
    routes = FakeJdbcRoutes()
    routes.script(
        PREVIEW, httpx.Response(400, json={"message": 'SQL [select * from (x) as "_table"]; ERROR: relation x'})
    )
    s = started({"pg": {"url": "jdbc:postgresql://h/d"}}, transport=routes.transport)
    rig.gateway.script(tool_call("sql_query", {"source": "pg", "sql": "SELECT * FROM x"}, "call_q"), ok("Oops."))
    result = await run(s.services, "t1", "x")
    assert result.finished and not result.failed
    assert tool_messages(rig)[0]["content"].startswith("SQL error: SQL [")
