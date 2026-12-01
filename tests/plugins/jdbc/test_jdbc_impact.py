"""Impact estimates for write approval and the read-only check (plugins.jdbc.impact), with
the derived COUNTs run against the seeded DuckDB database."""

from __future__ import annotations

from pathlib import Path

import pytest

from plugins.jdbc.backends import DuckDbBackend
from plugins.jdbc.impact import estimate, read_only
from plugins.jdbc.sources import Connection

SEED = (Path(__file__).with_name("seed.sql")).read_text()
CONN = Connection("demo", ":memory:")


@pytest.fixture
async def db():
    backend = DuckDbBackend(":memory:", SEED)
    yield backend
    await backend.aclose()


@pytest.mark.parametrize("dialect", ["duckdb", "postgres", "snowflake"])
def test_update_counts_the_same_predicate_with_only_its_binds(dialect):
    impact = estimate("UPDATE orders SET status = ? WHERE customer_id = ? AND note <> 'a?b'", ["held", 3], dialect)
    assert impact.count_sql == "SELECT COUNT(*) AS n FROM orders WHERE customer_id = ? AND note <> 'a?b'"
    assert impact.count_bind == [3] and impact.unknown is None and impact.objects == ["orders"]


def test_delete_with_and_without_where():
    assert estimate("DELETE FROM orders WHERE status = ?", ["pending"], "duckdb").count_bind == ["pending"]
    impact = estimate("DELETE FROM orders", None, "duckdb")
    assert (impact.count_sql, impact.count_bind) == ("SELECT COUNT(*) AS n FROM orders", [])


def test_subquery_binds_keep_their_order():
    impact = estimate(
        "UPDATE orders AS o SET status = ? WHERE o.customer_id IN (SELECT id FROM customers WHERE region = ?) AND o.id > ?",
        ["x", "west", 100],
        "postgres",
    )
    assert impact.count_bind == ["west", 100] and impact.objects == ["orders"]
    assert impact.count_sql is not None
    assert impact.count_sql.startswith("SELECT COUNT(*) AS n FROM orders AS o WHERE")


def test_insert_select_and_values():
    impact = estimate("INSERT INTO archive SELECT * FROM orders WHERE amount > ?", [50], "duckdb")
    assert impact.count_sql == "SELECT COUNT(*) AS n FROM (SELECT * FROM orders WHERE amount > ?) AS _impact"
    assert impact.count_bind == [50] and impact.objects == ["archive"]
    values = estimate("INSERT INTO notes VALUES (?, 'a'), (2, ?), (3, 'c')", [1, "b"], "duckdb")
    assert (values.rows, values.count_sql, values.unknown) == (3, None, None)


@pytest.mark.parametrize(
    ("sql", "unknown", "objects"),
    [
        ("MERGE INTO t USING s ON t.a = s.a WHEN MATCHED THEN DELETE", "MERGE", []),
        ("DROP TABLE x", "DDL (DROP TABLE x)", ["x"]),
        ("CREATE TABLE main.y (a INTEGER)", "DDL (CREATE TABLE main.y)", ["main.y"]),
        ("ALTER TABLE z ADD COLUMN c INTEGER", "DDL (ALTER TABLE z)", ["z"]),
        ("TRUNCATE TABLE w", "DDL (TRUNCATE TABLE w)", ["w"]),
        ("UPDATE t SET a = 1 FROM s WHERE t.id = s.id", "UPDATE with FROM/USING/JOIN", []),
        ("DELETE FROM a; DELETE FROM b", "2 statements (sql_execute runs one)", []),
        ("garbage here !!", "the statement could not be parsed", []),
        ("UPDATE t SET a = ?", "1 ? placeholders but 0 binds", []),
        ("SELECT 1", "not a write statement (SELECT)", []),
    ],
)
def test_unknown_impact_says_why(sql, unknown, objects):
    impact = estimate(sql, None, "duckdb")
    assert impact.count_sql is None and impact.rows is None
    assert impact.unknown is not None and unknown in impact.unknown and impact.objects == objects


@pytest.mark.parametrize(
    ("sql", "bind", "expected"),
    [
        ("UPDATE orders SET status = ? WHERE status = ?", ["held", "pending"], 30),
        ("DELETE FROM orders WHERE customer_id = ? AND amount > ?", [2, 50], None),
        (
            "INSERT INTO orders SELECT id + 1000, customer_id, amount, status, ordered_on FROM orders WHERE customer_id = ?",
            [1],
            24,
        ),
        ("DELETE FROM orders", None, 120),
    ],
)
async def test_counts_match_what_the_write_changes(db, sql, bind, expected):
    impact = estimate(sql, bind, "duckdb")
    counted = int((await db.query(CONN, impact.count_sql, impact.count_bind, 1)).rows[0][0])
    if expected is not None:
        assert counted == expected
    assert await db.execute(CONN, sql, bind) == counted


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT 1", True),
        ("WITH a AS (SELECT 1) SELECT * FROM a", True),
        ("SELECT 1 UNION SELECT 2", True),
        ("SELECT * FROM t WHERE a = ?", True),
        ("DELETE FROM t", False),
        ("SELECT 1; DROP TABLE t", False),
        ("PRAGMA version", False),
        ("garbage !!", None),
    ],
)
def test_read_only(sql, expected):
    assert read_only(sql, "duckdb") is expected


@pytest.mark.parametrize(
    ("dialect", "sql"),
    [
        ("mysql", "DELETE FROM t WHERE a = 1 ORDER BY id LIMIT 10"),
        ("mysql", "UPDATE t SET a = 1 WHERE b = 2 LIMIT 3"),
        ("tsql", "DELETE TOP (10) FROM t WHERE a = 1"),
    ],
)
def test_capped_writes_are_impact_unknown_not_overstated(dialect, sql):
    """A COUNT over the WHERE alone would report every matching row, not the capped few."""
    found = estimate(sql, [], dialect)
    assert found.count_sql is None and found.rows is None and found.unknown
