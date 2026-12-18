"""The DuckDB backend and the catalog SQL against a seeded database (plugins/jdbc/demo.sql)."""

from __future__ import annotations

import pytest

from plugins.jdbc import DEMO_SEED, catalog
from plugins.jdbc.backends import DuckDbBackend, JdbcError
from plugins.jdbc.sources import Connection

SEED = DEMO_SEED.read_text()
CONN = Connection("demo", ":memory:")


@pytest.fixture(params=["memory", "file"])
async def db(request, tmp_path):
    backend = DuckDbBackend(":memory:" if request.param == "memory" else str(tmp_path / "demo.duckdb"), SEED)
    yield backend
    await backend.aclose()


async def test_list_tables_with_schema_and_like(db):
    sql, bind = catalog.list_tables_sql("duckdb")
    result = await db.query(CONN, sql, bind, 100)
    assert [c.name for c in result.columns] == ["table_schema", "table_name", "table_type"]
    assert [r[1] for r in result.rows] == ["customers", "orders"]
    sql, bind = catalog.list_tables_sql("duckdb", schema="main", like="ord%")
    assert [r[1] for r in (await db.query(CONN, sql, bind, 100)).rows] == ["orders"]
    sql, bind = catalog.list_tables_sql("duckdb", schema="nope")
    assert (await db.query(CONN, sql, bind, 100)).rows == []


async def test_describe_table(db):
    for name in ("orders", "main.orders"):
        sql, bind = catalog.describe_table_sql("duckdb", name)
        rows = (await db.query(CONN, sql, bind, 100)).rows
        assert [r[:2] for r in rows] == [
            ["id", "INTEGER"],
            ["customer_id", "INTEGER"],
            ["amount", "DECIMAL(10,2)"],
            ["status", "VARCHAR"],
            ["ordered_on", "DATE"],
        ]


def test_catalog_sql_for_postgres_and_unsupported_dialects():
    sql, bind = catalog.list_tables_sql("postgres", "public", "ord%")
    assert "information_schema.tables" in sql and bind == ["public", "ord%"]
    assert catalog.describe_table_sql("postgres", "public.orders")[1] == ["orders", "public"]
    for dialect in ("snowflake", None):
        with pytest.raises(JdbcError, match="not supported for this source's database yet"):
            catalog.list_tables_sql(dialect)
        with pytest.raises(JdbcError, match="describe_table is not supported"):
            catalog.describe_table_sql(dialect, "t")


async def test_query_types_rows_cap_and_truncation(db):
    result = await db.query(CONN, "SELECT id, amount, status, ordered_on FROM orders ORDER BY id", None, 5)
    assert [(c.name, c.type) for c in result.columns] == [
        ("id", "INTEGER"),
        ("amount", "DECIMAL(10,2)"),
        ("status", "VARCHAR"),
        ("ordered_on", "DATE"),
    ]
    assert result.rows[0] == ["1", "17.00", "shipped", "2026-01-02"]
    assert len(result.rows) == 5 and result.truncated
    whole = await db.query(CONN, "SELECT * FROM customers", None, 5)
    assert len(whole.rows) == 5 and not whole.truncated


async def test_bind_parameters(db):
    result = await db.query(CONN, "SELECT name FROM customers WHERE region = ? AND id > ? ORDER BY id", ["west", 1], 10)
    assert result.rows == [["Initech"], ["Hooli"]]


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT count(*) FROM orders;",
        "SELECT count(*) FROM orders ;\n",
        "SELECT count(*) FROM orders -- all of them",
        "SELECT count(*) FROM orders; -- all of them",
        "-- lead\nSELECT count(*) FROM orders\n-- trail\n",
        "SELECT count(*) FROM orders WHERE 'é' <> ''; -- усі",
    ],
)
async def test_query_tolerates_trailing_semicolon_and_comment(db, sql):
    assert (await db.query(CONN, sql, None, 10)).rows == [["120"]]


async def test_query_keeps_semicolons_inside_strings_and_comments(db):
    result = await db.query(CONN, "SELECT ';' AS s /* ; */ ; -- trailing; comment", None, 10)
    assert result.rows == [[";"]]


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM orders",
        "DROP TABLE orders",
        "SELECT 1; DROP TABLE orders",
        "UPDATE orders SET status = 'x'",
        "ATTACH 'x.db' AS x",
        "PRAGMA version",
        "SET threads = 1",
    ],
)
async def test_query_refuses_anything_but_one_read(db, sql):
    with pytest.raises(JdbcError):
        await db.query(CONN, sql, None, 10)
    assert (await db.query(CONN, "SELECT count(*) FROM orders", None, 1)).rows == [["120"]]


async def test_execute_changes_data_and_reports_the_count(db):
    assert await db.execute(CONN, "UPDATE orders SET status = ? WHERE status = ?", ["held", "pending"]) == 30
    assert (await db.query(CONN, "SELECT count(*) FROM orders WHERE status = 'held'", None, 1)).rows == [["30"]]
    await db.execute(CONN, "CREATE TABLE notes (id INTEGER)", None)
    assert await db.execute(CONN, "INSERT INTO notes VALUES (1), (2)", None) == 2


@pytest.mark.parametrize(
    "sql",
    [
        "ATTACH '/tmp/x.db' AS x",
        "COPY orders TO '/tmp/x.csv'",
        "EXPORT DATABASE '/tmp/x'",
        "INSTALL httpfs",
        "LOAD httpfs",
        "PRAGMA enable_profiling",
        "SET enable_external_access = true",
        "SELECT 1",
        "DELETE FROM orders; DROP TABLE orders",
    ],
)
async def test_execute_refuses_non_write_and_escape_statements(db, sql):
    with pytest.raises(JdbcError, match="sql_execute runs one INSERT"):
        await db.execute(CONN, sql, None)


@pytest.mark.parametrize(
    "sql",
    ["SELECT * FROM read_text('/etc/hosts')", "SELECT * FROM read_csv('/etc/hosts')", "SELECT * FROM '/etc/hosts'"],
)
async def test_external_access_is_locked_down(db, sql):
    with pytest.raises(JdbcError, match="DuckDB error") as err:
        await db.query(CONN, sql, None, 10)
    assert "localhost" not in str(err.value)


async def test_bad_sql_is_a_readable_error(db):
    with pytest.raises(JdbcError, match="DuckDB"):
        await db.query(CONN, "SELECT nope FROM orders", None, 10)


async def test_file_database_keeps_writes_across_reopen(tmp_path):
    path = str(tmp_path / "d.duckdb")
    backend = DuckDbBackend(path, "CREATE TABLE IF NOT EXISTS t (a INTEGER)")
    await backend.execute(CONN, "INSERT INTO t VALUES (7)", None)
    await backend.aclose()
    assert (await backend.query(CONN, "SELECT a FROM t", None, 10)).rows == [["7"]]
    await backend.aclose()
