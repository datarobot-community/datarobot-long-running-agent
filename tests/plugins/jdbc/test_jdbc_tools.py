"""JdbcToolkit's tools called directly (no graph): previews and /results files, row caps,
list_sources, the write-source Literal and the fail-closed sql_execute."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from backend.platform.credentials import (
    Credential,
    CredentialError,
    CredentialNeeded,
    CredentialSpec,
    CredentialUnavailable,
)
from plugins.jdbc.backends import JdbcError, build_backends
from plugins.jdbc.impact import read_only
from plugins.jdbc.sources import parse_sources
from plugins.jdbc.tools import JdbcToolkit, cleared

SEED = str(Path(__file__).with_name("seed.sql"))
CONFIG: dict[str, Any] = {
    "demo": {
        "display_name": "Demo",
        "backend": "duckdb",
        "url": ":memory:",
        "seed": SEED,
        "write": {"approval": "impact"},
        "max_rows": 100,
        "description": "Demo orders",
    },
    "ro": {"backend": "duckdb", "url": ":memory:", "seed": SEED, "max_rows": 10},
    "pg": {"url": "jdbc:postgresql://h/d", "credentials": {"kind": "static"}},
    "wh": {"url": "jdbc:snowflake://a/", "credentials": {"kind": "oauth", "provider": "snowflake"}},
}


@dataclass
class Ctx:
    """A run context whose credentials are scripted per provider."""

    answers: dict[str | None, Any] = field(default_factory=dict)

    async def credential(self, spec: CredentialSpec) -> Credential:
        answer = self.answers.get(spec.provider)
        if isinstance(answer, Exception):
            raise answer
        if answer is None:
            raise CredentialUnavailable(spec)
        return answer


@dataclass
class Runtime:
    context: Any
    tool_call_id: str = "call_1"


@pytest.fixture
async def kit():
    files: dict[str, str] = {}
    sources = parse_sources(CONFIG)
    toolkit = JdbcToolkit(
        sources, build_backends(sources, endpoint="https://dr.example", token="t"), write_file=files.__setitem__
    )
    toolkit.files = files
    yield toolkit
    await toolkit.aclose()


def tools(kit, write=True):
    found = {t.name: t for t in kit.read_tools() + (kit.write_tools() if write else [])}
    return found


async def call(tool, runtime=None, **args):
    return await tool.coroutine(runtime=runtime or Runtime(Ctx()), **args)


async def test_small_result_is_inline_with_types(kit):
    out = json.loads(
        await call(tools(kit)["sql_query"], source="demo", sql="SELECT id, name FROM customers ORDER BY id")
    )
    assert out["columns"] == [{"name": "id", "type": "INTEGER"}, {"name": "name", "type": "VARCHAR"}]
    assert out["rows"][0] == ["1", "Acme"] and out["row_count"] == 5 and out["truncated"] is False
    assert "file" not in out and kit.files == {}


async def test_large_result_goes_to_a_results_file(kit):
    out = json.loads(
        await call(
            tools(kit)["sql_query"], Runtime(Ctx(), "call/q 1"), source="demo", sql="SELECT * FROM orders ORDER BY id"
        )
    )
    assert len(out["rows"]) == 50 and out["row_count"] == 100 and out["truncated"] is True  # demo's max_rows
    assert out["file"] == "/results/call_q_1.csv" and out["file_rows"] == 100 and out["file_truncated"] is False
    rows = list(csv.reader(io.StringIO(kit.files["/results/call_q_1.csv"])))
    assert rows[0] == ["id", "customer_id", "amount", "status", "ordered_on"] and len(rows) == 101
    assert "row cap (100)" in out["note"]


async def test_results_file_is_capped_in_bytes(kit):
    kit.result_max_bytes = 500
    out = json.loads(await call(tools(kit)["sql_query"], source="demo", sql="SELECT * FROM orders ORDER BY id"))
    assert out["file_truncated"] is True and 0 < out["file_rows"] < 100
    assert len(kit.files[out["file"]]) <= 500 and "stopped at 500 bytes" in out["note"]


async def test_row_cap_is_the_smaller_of_request_source_and_backend(kit):
    query = tools(kit)["sql_query"]
    assert json.loads(await call(query, source="demo", sql="SELECT * FROM orders", max_rows=7))["row_count"] == 7
    assert json.loads(await call(query, source="demo", sql="SELECT * FROM orders", max_rows=5000))["row_count"] == 100
    assert json.loads(await call(query, source="ro", sql="SELECT * FROM orders"))["row_count"] == 10
    assert kit.row_cap(kit.sources["pg"], 50_000) == 1000


async def test_bind_and_non_read_refusal(kit):
    query = tools(kit)["sql_query"]
    out = json.loads(await call(query, source="demo", sql="SELECT name FROM customers WHERE id = ?", bind=[2]))
    assert out["rows"] == [["Globex"]]
    for sql in ("DELETE FROM orders", "SELECT 1; DROP TABLE orders", "UPDATE orders SET status = 'x'"):
        with pytest.raises(JdbcError, match="one read statement|single statement"):
            await call(query, source="demo", sql=sql)


BREAKOUT = "SELECT 1) _x; DELETE FROM t; SELECT * FROM (SELECT 1"


@pytest.mark.parametrize("source", ["pg", "wh"])
async def test_pass_through_refuses_sql_that_does_not_parse(source):
    """/jdbcDataPreview/ only wraps the SQL as a derived table, so SQL built to close that
    wrapper (sqlglot can't parse it) would run a DELETE under autocommit: refuse it unsent."""
    import httpx

    sent: list[httpx.Request] = []
    sources = parse_sources(CONFIG)
    transport = httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(500))
    toolkit = JdbcToolkit(
        sources, build_backends(sources, endpoint="https://dr.example", token="t", transport=transport)
    )
    try:
        assert read_only(BREAKOUT, sources[source].dialect) is None
        with pytest.raises(JdbcError, match="Will only execute a single statement"):
            await call(tools(toolkit)["sql_query"], source=source, sql=BREAKOUT)
        # One statement by the token count, but not one that parses: still refused unsent.
        with pytest.raises(JdbcError, match="could not confirm this SQL is one read statement"):
            await call(tools(toolkit)["sql_query"], source=source, sql="SELECT 1) AS _x")
        assert sent == []
    finally:
        await toolkit.aclose()


# Closes the derived-table wrapper on servers that read \\' as an escaped quote, while the
# generic tokenizer sees one string literal (it only knows ''): a read to generic sqlglot.
BACKSLASH = "SELECT '\\'' ) AS _t; DELETE FROM users; SELECT * FROM (SELECT 1 -- '"
BACKSLASH_UPDATE = "UPDATE t SET a = 1 WHERE b = '\\'' ) AS _t; DELETE FROM users; SELECT * FROM (SELECT 1 -- '"
DIALECT_SOURCES = {
    "rs": {"url": "jdbc:redshift://c.redshift.amazonaws.com:5439/d", "write": True},
    "rs_pg": {"url": "jdbc:postgresql://c.x.us-east-1.redshift.amazonaws.com:5439/d", "write": True},
    "my": {"url": "jdbc:mysql://h/d", "write": True},
    "dbx": {"url": "jdbc:databricks://h:443/default", "write": True},
    "db2": {"url": "jdbc:db2://h:50000/d", "write": True},
}


@pytest.fixture
async def http_kit():
    import httpx

    sent: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"columns": ["n"], "records": [["3"]], "resultSchema": []})

    sources = parse_sources(DIALECT_SOURCES)
    toolkit = JdbcToolkit(
        sources,
        build_backends(sources, endpoint="https://dr.example", token="t", transport=httpx.MockTransport(respond)),
    )
    toolkit.sent = sent
    yield toolkit
    await toolkit.aclose()


def test_backslash_breakout_reads_as_one_select_to_the_generic_dialect():
    assert read_only(BACKSLASH, None) is True  # why every accepted prefix needs its own dialect


@pytest.mark.parametrize("source", ["rs", "rs_pg", "my", "dbx"])
async def test_backslash_breakout_is_refused_unsent_in_the_servers_dialect(http_kit, source):
    with pytest.raises(JdbcError, match="single statement"):
        await call(tools(http_kit)["sql_query"], source=source, sql=BACKSLASH)
    found = await http_kit.impact(http_kit.sources[source], Ctx(), BACKSLASH_UPDATE, [])
    assert "rows" not in found and found["unknown"]
    assert http_kit.sent == []


async def test_unknown_dialect_refuses_sql_query_and_runs_no_impact_count(http_kit):
    with pytest.raises(JdbcError, match="dialect is not known"):
        await call(tools(http_kit)["sql_query"], source="db2", sql="SELECT 1")
    found = await http_kit.impact(http_kit.sources["db2"], Ctx(), "UPDATE t SET a = 1 WHERE b = 2", [])
    assert found["unknown"].startswith("the database's SQL dialect is not known")
    assert http_kit.sent == []


async def test_known_dialect_still_reads_and_counts(http_kit):
    out = json.loads(await call(tools(http_kit)["sql_query"], source="rs", sql="SELECT 'it''s', 'a\\'b'"))
    assert out["rows"] == [["3"]]
    found = await http_kit.impact(http_kit.sources["rs"], Ctx(), "UPDATE t SET a = 1 WHERE b = 'x\\'y'", [])
    assert found["rows"] == 3 and found["estimate"] is True
    assert json.loads(http_kit.sent[-1].content)["sql"].startswith("SELECT COUNT(*)")


async def test_impact_count_must_itself_be_one_read(http_kit, monkeypatch):
    from plugins.jdbc import tools as tools_module
    from plugins.jdbc.impact import Impact

    monkeypatch.setattr(tools_module, "estimate", lambda *a: Impact("UPDATE", "SELECT 1; DELETE FROM t", []))
    found = await http_kit.impact(http_kit.sources["rs"], Ctx(), "UPDATE t SET a = 1", [])
    assert found["unknown"] == "the derived COUNT could not be confirmed to be one read statement"
    assert http_kit.sent == []


async def test_duckdb_checks_unparseable_sql_itself(kit):
    query, count = tools(kit)["sql_query"], "SELECT count(*) FROM orders"
    before = json.loads(await call(query, source="demo", sql=count))["rows"]
    with pytest.raises(JdbcError, match="DuckDB could not parse|one read statement|single statement"):
        await call(query, source="demo", sql=BREAKOUT.replace("FROM t", "FROM orders"))
    assert json.loads(await call(query, source="demo", sql=count))["rows"] == before


async def test_list_tables_and_describe_table(kit):
    t = tools(kit)
    out = json.loads(await call(t["list_tables"], source="demo", schema="main", like="cust%"))
    assert out["tables"] == [{"schema": "main", "name": "customers", "type": "BASE TABLE"}]
    out = json.loads(await call(t["describe_table"], source="demo", table="customers"))
    assert [c["name"] for c in out["columns"]] == ["id", "name", "region"]
    with pytest.raises(JdbcError, match="No table 'nope'"):
        await call(t["describe_table"], source="demo", table="nope")
    with pytest.raises(JdbcError, match="not supported"):
        await call(t["list_tables"], source="wh")


async def test_list_sources_fields_and_connected_states(kit):
    spec = CredentialSpec("token", "snowflake", target="wh")
    for answer, expected in (
        (Credential({"access_token": "x"}), True),
        (CredentialNeeded(spec, {"method": "oauth"}), False),  # listing never pauses
        (None, False),
        (CredentialError(spec), "unknown"),
    ):
        ctx = Ctx({"snowflake": answer, "pg": Credential({"user": "u", "password": "p"})})
        listed = {s["name"]: s for s in json.loads(await call(tools(kit)["list_sources"], Runtime(ctx)))}
        assert listed["wh"]["connected"] == expected
    assert listed["demo"] == {
        "name": "demo",
        "display_name": "Demo",
        "description": "Demo orders",
        "read": True,
        "write": True,
        "approval": "impact",
        "connected": True,
    }
    assert listed["ro"]["write"] is False and listed["pg"]["connected"] is True


async def test_list_sources_reports_no_writes_when_write_tools_are_not_offered():
    sources = parse_sources(CONFIG)
    kit = JdbcToolkit(sources, build_backends(sources, endpoint="https://dr.example", token="t"))
    listed = json.loads(await call(kit.read_tools()[0], Runtime(Ctx())))
    assert not any(s["write"] for s in listed)
    await kit.aclose()


def test_write_tool_only_lists_writable_sources(kit):
    (execute,) = kit.write_tools()
    assert execute.args["source"].get("enum", [execute.args["source"].get("const")]) == ["demo"]
    assert tools(kit)["sql_query"].args["source"]["enum"] == ["demo", "ro", "pg", "wh"]
    assert all(t.metadata["jdbc"] == "read" for t in kit.read_tools()) and execute.metadata["jdbc"] == "write"
    assert all("main agent" in t.description for t in kit.read_tools() + [execute])
    no_writes = JdbcToolkit({"ro": kit.sources["ro"]}, {"ro": kit.backends["ro"]})
    assert no_writes.write_tools() == []


async def test_sql_execute_fails_closed_without_the_middleware(kit):
    execute = tools(kit)["sql_execute"]
    with pytest.raises(JdbcError, match="only behind its approval middleware"):
        await call(execute, source="demo", sql="DELETE FROM orders")
    with cleared("another_call"), pytest.raises(JdbcError, match="approval middleware"):
        await call(execute, source="demo", sql="DELETE FROM orders")
    out = json.loads(await call(tools(kit)["sql_query"], source="demo", sql="SELECT count(*) AS n FROM orders"))
    assert out["rows"] == [["120"]]
    with cleared("call_1"):
        assert await call(execute, source="demo", sql="DELETE FROM orders WHERE id = ?", bind=[1]) == (
            "Executed on Demo: 1 rows affected."
        )
    with cleared("call_1"), pytest.raises(JdbcError, match="read-only"):
        await call(execute, source="ro", sql="DELETE FROM orders")


async def test_impact_never_raises_except_credential_needed(kit):
    demo = kit.sources["demo"]
    assert (await kit.impact(demo, Ctx(), "UPDATE orders SET status = ? WHERE status = ?", ["x", "pending"]))[
        "rows"
    ] == 30
    assert (await kit.impact(demo, Ctx(), "INSERT INTO t VALUES (1), (2)", None))["rows"] == 2
    assert (await kit.impact(demo, Ctx(), "DROP TABLE orders", None))["unknown"] == "DDL (DROP TABLE orders)"
    failed = await kit.impact(demo, Ctx(), "DELETE FROM nope WHERE a = 1", None)
    assert failed["unknown"].startswith("count failed (DuckDB error")
    wh = kit.sources["wh"]
    with pytest.raises(CredentialNeeded):
        await kit.impact(
            wh, Ctx({"snowflake": CredentialNeeded(CredentialSpec("token", "snowflake"), {})}), "DELETE FROM t", None
        )
