"""Exactly one statement per sql_query / sql_execute, checked in the shared tool layer before any
credential, approval prompt or backend call, on every backend (DuckDB checks again itself).

The pass-through API posts the SQL as it is, and PgJDBC runs ``UPDATE ...; DROP TABLE u`` as two
statements, so a second statement must never reach ``/jdbcExecution/`` or ``/jdbcDataPreview/``.
"""

from __future__ import annotations

import json

import pytest

import plugins.jdbc.middleware as mw
from backend.platform.credentials import Credential
from plugins.jdbc.backends import JdbcError, build_backends
from plugins.jdbc.impact import estimate, read_only, single_statement
from plugins.jdbc.middleware import JdbcMiddleware
from plugins.jdbc.sources import parse_sources
from plugins.jdbc.tools import JdbcToolkit
from tests.fakes.jdbc import EXECUTE, PREVIEW, FakeJdbcRoutes
from tests.plugins.jdbc.test_jdbc_middleware import request, run
from tests.plugins.jdbc.test_jdbc_tools import CONFIG, Ctx

TWO = "UPDATE t SET a = 1 WHERE id = ?; DROP TABLE u"
ONE = "There is no SQL statement to run"
PG = Credential({"user": "u", "password": "p"})
SOURCES = {
    "demo": CONFIG["demo"],
    "demo_none": {**CONFIG["demo"], "write": {"approval": "none"}},
    **{
        f"pg_{a}": {"url": "jdbc:postgresql://h/d", "credentials": {"kind": "static"}, "write": {"approval": a}}
        for a in ("none", "impact", "sql")
    },
    "ss": {
        "url": "jdbc:sqlserver://h:1433;databaseName=d",
        "credentials": {"kind": "static"},
        "write": {"approval": "none"},
    },
    "my": {"url": "jdbc:mysql://h/d", "credentials": {"kind": "static"}, "write": {"approval": "none"}},
    "db2": {"url": "jdbc:db2://h:50000/d", "credentials": {"kind": "static"}, "write": {"approval": "none"}},
}


def ctx() -> Ctx:
    return Ctx({name: PG for name in SOURCES})


@pytest.fixture
def asked(monkeypatch):
    """Every approval request raised (each answered with approve)."""
    requests: list = []
    monkeypatch.setattr(mw, "interrupt", lambda value: requests.append(value) or {"decisions": [{"type": "approve"}]})
    return requests


@pytest.fixture
async def setup():
    routes = FakeJdbcRoutes(rows=2)
    sources = parse_sources(SOURCES)
    kit = JdbcToolkit(
        sources,
        build_backends(sources, endpoint="https://dr.example", token="t", transport=routes.transport),
        write_file=lambda p, c: None,
    )
    yield JdbcMiddleware(kit), routes
    await kit.aclose()


# --- the splitter ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dialect", "sql", "statement"),
    [
        ("postgres", "UPDATE t SET a = 1;", "UPDATE t SET a = 1"),
        ("postgres", "UPDATE t SET a = 1 ;  \n", "UPDATE t SET a = 1"),
        ("postgres", "UPDATE t SET a = 1; -- note", "UPDATE t SET a = 1"),
        ("postgres", "UPDATE t SET a = ';' WHERE b = 'x;y'", "UPDATE t SET a = ';' WHERE b = 'x;y'"),
        ("postgres", "UPDATE t SET a = 'it''s; fine'", "UPDATE t SET a = 'it''s; fine'"),
        ("postgres", 'UPDATE "odd;name" SET a = 1', 'UPDATE "odd;name" SET a = 1'),
        ("postgres", "UPDATE t SET a = 1 -- ; DROP TABLE u\n", "UPDATE t SET a = 1"),
        (
            "postgres",
            "UPDATE t SET a = 1 /* ; DROP TABLE u */ WHERE b = 2",
            "UPDATE t SET a = 1 /* ; DROP TABLE u */ WHERE b = 2",
        ),
        ("postgres", "UPDATE t SET a = $$x; y$$", "UPDATE t SET a = $$x; y$$"),
        ("postgres", "UPDATE t SET a = 1 /* nested /* ; */ still a comment ; */", "UPDATE t SET a = 1"),
        ("mysql", "UPDATE t SET a = 'x; y' # ; DROP TABLE u", "UPDATE t SET a = 'x; y'"),
        ("mysql", "UPDATE `a;b` SET c = 1", "UPDATE `a;b` SET c = 1"),
        ("snowflake", "UPDATE t SET a = 1 // ; DROP TABLE u", "UPDATE t SET a = 1"),
        (
            "databricks",
            "UPDATE `a;b` SET c = 'x; y' WHERE d = \"e;f\"",
            "UPDATE `a;b` SET c = 'x; y' WHERE d = \"e;f\"",
        ),
        ("bigquery", "UPDATE t SET a = '''x; y''' WHERE true", "UPDATE t SET a = '''x; y''' WHERE true"),
        ("tsql", "UPDATE t SET a = 1 WHERE id = 1;", "UPDATE t SET a = 1 WHERE id = 1"),
        ("duckdb", "SELECT 1; -- trailing", "SELECT 1"),
    ],
)
def test_one_statement_is_allowed_and_cut_to_the_statement(dialect, sql, statement):
    assert single_statement(sql, dialect) == statement


@pytest.mark.parametrize(
    ("dialect", "sql", "match"),
    [
        ("postgres", TWO, "has 2 statements"),
        ("postgres", "SELECT 1; SELECT 2; SELECT 3", "has 3 statements"),
        ("postgres", "; UPDATE t SET a = 1", "a ';' before its statement"),
        ("postgres", "", ONE),
        ("postgres", "   \n\t ", ONE),
        ("postgres", "-- only a comment\n/* and another; */", ONE),
        ("postgres", ";", ONE),
        ("postgres", "UPDATE t SET a = 'unterminated; DROP TABLE u", "could not be split"),
        ("postgres", "UPDATE t SET a = 1 /* unterminated", "could not be split"),
        # Postgres nests block comments; MySQL and Snowflake don't, so there this closes early.
        ("mysql", "UPDATE t SET a = 1 /* /* */ ; DROP TABLE u; /* */", "has 2 statements"),
        ("snowflake", "UPDATE t SET a = 1 /* /* */ ; DROP TABLE u; /* */", "has 2 statements"),
        # A backslash escapes the quote in MySQL, so the ; after it is a separator.
        ("postgres", "UPDATE t SET a = E'\\''; DROP TABLE u; --'", "has 2 statements"),
        ("mysql", "UPDATE t SET a = '\\\\'; DROP TABLE u; -- '", "has 2 statements"),
        # standard_conforming_strings=off: Postgres reads \' as an escaped quote here too.
        ("postgres", "UPDATE t SET a = '\\''; DROP TABLE u; --'", "has 2 statements"),
        # sql_mode NO_BACKSLASH_ESCAPES: \' ends the string; ANSI_QUOTES: "..." is an identifier.
        ("mysql", "UPDATE t SET a = 'x\\'; DROP TABLE u; -- '", "has 2 statements"),
        ("mysql", 'UPDATE t SET a = "x\\"; DROP TABLE u; -- "', "has 2 statements"),
        ("mysql", "UPDATE t SET a = 'x\\'; y'", "single statement"),  # one string only with backslash escapes
        # Spark escapedStringLiterals / doubleQuotedIdentifiers: the same two ways round.
        ("databricks", "UPDATE t SET a = 'x\\'; DROP TABLE u; -- '", "has 2 statements"),
        ("spark", 'UPDATE t SET a = "x\\"; DROP TABLE u; -- "', "has 2 statements"),
        # MySQL runs the contents of /*! */ comments.
        ("mysql", "UPDATE t SET a = 1 /*!; DROP TABLE u */", "/\\*! \\.\\.\\. \\*/"),
        ("mysql", "UPDATE t SET a = 1 /*M!100000 ; DROP TABLE u */", "/\\*! \\.\\.\\. \\*/"),
        # T-SQL needs no ; between statements; GO is a client-side batch separator.
        ("tsql", "UPDATE t SET a = 1 WHERE id = 1 DROP TABLE u", "could not be confirmed"),
        ("tsql", "UPDATE t SET a = 1\nGO\nDROP TABLE u", "could not be confirmed"),
        ("tsql", "SET NOCOUNT ON UPDATE t SET a = 1", "could not be confirmed"),  # sqlglot's Command fallback
        ("tsql", "TRUNCATE TABLE t DROP TABLE u", "could not be confirmed"),
        ("tsql", "UPDATE t SET a = 1; DROP TABLE u", "has 2 statements"),
    ],
)
def test_anything_but_one_statement_is_refused(dialect, sql, match):
    with pytest.raises(JdbcError, match=match):
        single_statement(sql, dialect)


def test_refusal_says_will_only_execute_a_single_statement():
    with pytest.raises(
        JdbcError, match=r"^Will only execute a single statement; .*send each statement in its own call"
    ):
        single_statement(TWO, "postgres")


def test_large_generated_sql_is_counted_without_a_parse():
    """Counting tokenizes only: no grouping/recursion limit for a big generated statement."""
    wide = "SELECT " + ", ".join(f"c{i}" for i in range(50_000)) + " FROM t;"
    deep = "SELECT " + "(" * 5_000 + "1" + ")" * 5_000
    assert single_statement(wide, "postgres") == wide[:-1]
    assert single_statement(deep, "postgres") == deep
    with pytest.raises(JdbcError, match="has 2 statements"):
        single_statement(deep + "; DROP TABLE u", "postgres")


def test_splitter_errors_fail_closed(monkeypatch):
    import sqlglot

    def boom(*a, **k):
        raise RuntimeError("tokenizer exploded")

    monkeypatch.setattr(sqlglot, "tokenize", boom)
    with pytest.raises(JdbcError, match="could not be split"):
        single_statement("UPDATE t SET a = 1", "postgres")


def test_trailing_comment_no_longer_trips_read_only_or_estimate():
    """read_only and estimate get the cut statement, so 'SELECT 1; -- x' is one SELECT."""
    assert read_only("SELECT 1; -- x", "postgres") is False  # the raw text: [Select, Semicolon]
    assert read_only(single_statement("SELECT 1; -- x", "postgres"), "postgres") is True
    assert estimate(single_statement("DELETE FROM t WHERE a = 1; -- x", "postgres"), [], "postgres").count_sql


# --- through the middleware, before any HTTP request -------------------------------------------


@pytest.mark.parametrize("approval", ["none", "impact", "sql"])
async def test_two_statements_are_refused_before_approval_and_http(setup, asked, approval):
    middleware, routes = setup
    msg = await run(
        middleware, request(middleware, "sql_execute", {"source": f"pg_{approval}", "sql": TWO, "bind": [1]}, ctx())
    )
    assert msg.status == "error"
    assert msg.content.startswith("Will only execute a single statement; this SQL has 2 statements")
    assert asked == []  # no approval prompt for SQL that can't run
    assert routes.requests == []  # neither the impact COUNT nor the write was posted


@pytest.mark.parametrize("approval", ["none", "impact", "sql"])
async def test_toolkit_refuses_two_statements_even_without_the_middleware(setup, approval):
    middleware, routes = setup
    kit = middleware.toolkit
    with pytest.raises(JdbcError, match="single statement"):
        await kit.execute(kit.sources[f"pg_{approval}"], ctx(), TWO, [1])
    assert routes.requests == []


async def test_two_statements_are_refused_on_duckdb(setup, asked):
    middleware, _ = setup
    payload = "UPDATE orders SET status = 'x' WHERE id = ?; DROP TABLE customers"
    for source in ("demo", "demo_none"):
        msg = await run(middleware, request(middleware, "sql_execute", {"source": source, "sql": payload, "bind": [1]}))
        assert msg.status == "error" and msg.content.startswith("Will only execute a single statement")
    assert asked == []
    msg = await run(
        middleware, request(middleware, "sql_query", {"source": "demo", "sql": "SELECT count(*) FROM customers"})
    )
    assert msg.status != "error", msg.content  # customers was not dropped
    assert int(json.loads(msg.content)["rows"][0][0]) > 0


@pytest.mark.parametrize("source", ["pg_none", "demo"])
async def test_sql_query_with_two_statements_is_refused(setup, source):
    middleware, routes = setup
    msg = await run(
        middleware, request(middleware, "sql_query", {"source": source, "sql": "SELECT 1; SELECT 2"}, ctx())
    )
    assert msg.status == "error" and msg.content.startswith("Will only execute a single statement")
    assert routes.requests == []


@pytest.mark.parametrize("sql", ["", "   ", "-- nothing here", "/* nor; here */ ;"])
@pytest.mark.parametrize("tool", ["sql_query", "sql_execute"])
async def test_empty_or_comment_only_sql_is_refused(setup, asked, tool, sql):
    middleware, routes = setup
    msg = await run(middleware, request(middleware, tool, {"source": "pg_none", "sql": sql}, ctx()))
    assert msg.status == "error" and msg.content.startswith(ONE)
    assert routes.requests == [] and asked == []


async def test_trailing_semicolon_is_allowed_and_not_sent(setup):
    middleware, routes = setup
    for sql in ("UPDATE t SET a = 1 WHERE id = 2;", "UPDATE t SET a = 1 WHERE id = 2; -- note"):
        msg = await run(middleware, request(middleware, "sql_execute", {"source": "pg_none", "sql": sql}, ctx()))
        assert msg.status != "error", msg.content
    assert [r["body"]["sql"] for r in routes.calls(EXECUTE)] == ["UPDATE t SET a = 1 WHERE id = 2\n"] * 2
    msg = await run(
        middleware, request(middleware, "sql_query", {"source": "pg_none", "sql": "SELECT id FROM t; -- x"}, ctx())
    )
    assert msg.status != "error", msg.content
    assert routes.calls(PREVIEW)[-1]["body"]["sql"] == "SELECT id FROM t\n"


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE t SET a = 'x; DROP TABLE u' WHERE id = 1",
        "UPDATE t SET a = 1 WHERE id = 1 -- ; DROP TABLE u\n",
        "UPDATE t SET a = 1 /* ; DROP TABLE u */ WHERE id = 1",
        'UPDATE "x;y" SET a = 1',
    ],
)
async def test_semicolon_in_a_literal_or_comment_is_allowed(setup, asked, sql):
    middleware, routes = setup
    msg = await run(middleware, request(middleware, "sql_execute", {"source": "pg_impact", "sql": sql}, ctx()))
    assert msg.status != "error", msg.content
    assert len(asked) == 1 and len(routes.calls(EXECUTE)) == 1


@pytest.mark.parametrize(
    ("source", "sql"),
    [
        ("ss", "UPDATE t SET a = 1 WHERE id = 1 DROP TABLE u"),
        ("my", "UPDATE t SET a = 1 /*!; DROP TABLE u */"),
        ("db2", "UPDATE t SET a = 1"),
    ],
)
async def test_dialect_specific_bypasses_are_refused_unsent(setup, source, sql):
    middleware, routes = setup
    msg = await run(middleware, request(middleware, "sql_execute", {"source": source, "sql": sql}, ctx()))
    assert msg.status == "error" and "single statement" in msg.content
    assert routes.requests == []
