"""Catalog SQL for ``list_tables`` and ``describe_table`` through ``information_schema``, with
``?`` binds. DuckDB and PostgreSQL only in this slice; other dialects get a readable error.

Mechanics: imports nothing from ``backend.*``.
"""

from __future__ import annotations

from .backends import JdbcError

SUPPORTED = ("duckdb", "postgres")
_HIDDEN = "('information_schema', 'pg_catalog')"


def _check(dialect: str | None, tool: str) -> None:
    if dialect not in SUPPORTED:
        raise JdbcError(
            f"{tool} is not supported for this source's database yet; query its catalog views with sql_query instead"
        )


def list_tables_sql(dialect: str | None, schema: str | None = None, like: str | None = None) -> tuple[str, list[str]]:
    _check(dialect, "list_tables")
    sql = (
        "SELECT table_schema, table_name, table_type FROM information_schema.tables "
        f"WHERE table_schema NOT IN {_HIDDEN}"
    )
    bind: list[str] = []
    if schema:
        sql += " AND table_schema = ?"
        bind.append(schema)
    if like:
        sql += " AND table_name LIKE ?"
        bind.append(like)
    return sql + " ORDER BY table_schema, table_name", bind


def describe_table_sql(dialect: str | None, table: str) -> tuple[str, list[str]]:
    """``table`` is ``name`` or ``schema.name``."""
    _check(dialect, "describe_table")
    schema, _, name = table.rpartition(".")
    sql = (
        "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
        f"WHERE table_name = ? AND table_schema NOT IN {_HIDDEN}"
    )
    bind = [name]
    if schema:
        sql += " AND table_schema = ?"
        bind.append(schema)
    return sql + " ORDER BY table_schema, ordinal_position", bind
