"""The backend protocol (``query`` / ``execute``), the shared result shape, and the in-process
DuckDB backend for prototyping with no DataRobot connection.

Every backend returns the same ``Result``: column names and types, rows of strings (or
``None``), and whether the row cap cut the result short, which is the shape
``/jdbcDataPreview/`` returns. Errors are ``JdbcError`` with a message the model can read;
``JdbcAuthRejected`` means the database refused the login (the toolkit, which knows the
source's credential, turns it into ``CredentialRejected`` on reads).

DuckDB is not JDBC and needs no driver or JVM. The model writes the SQL, so each source's
connection is locked down once its seed has run: no file, network or extension access
(``enable_external_access=false``), and no way to change that back (``lock_configuration``).
``execute`` accepts DML and DDL only (no ATTACH, COPY, EXPORT, INSTALL/LOAD, PRAGMA, SET).

Mechanics: imports nothing from ``backend.*``; ``duckdb`` is imported lazily.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from .sources import MAX_ROWS_LIMIT, Connection, DataSource

if TYPE_CHECKING:
    from core.proxies import RetryTransportFactory

Bind = Sequence[Any] | None


@dataclass(frozen=True)
class Column:
    name: str
    type: str


@dataclass
class Result:
    columns: list[Column]
    rows: list[list[str | None]] = field(default_factory=list)
    truncated: bool = False


class JdbcError(Exception):
    """A failure the model may read (no secrets in the message)."""


class JdbcAuthRejected(JdbcError):
    """The database rejected the login built from the source's parameters."""


class JdbcBackend(Protocol):
    max_rows_limit: int
    # True when query() itself refuses anything but one read statement; sql_query then lets
    # SQL that sqlglot can't parse through to it. False means sqlglot must accept it first.
    verifies_reads: bool

    async def query(self, conn: Connection, sql: str, bind: Bind, max_rows: int) -> Result: ...

    async def execute(self, conn: Connection, sql: str, bind: Bind) -> int | None:
        """Run one write; the affected-row count when the backend reports one."""

    async def aclose(self) -> None: ...


def cell(value: Any) -> str | None:
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "True" if value else "False"
    return str(value)


def _unterminated(query: str) -> str:
    """``query`` without its trailing ``;`` and anything after it (comments, whitespace), so it
    can sit inside a derived table. The caller adds a newline before the closing paren, so a
    trailing line comment can't swallow it. Uses DuckDB's tokenizer, which keeps a comment or a
    string as one token, so a ``;`` inside either is left alone. Its offsets count UTF-8 bytes."""
    import duckdb

    raw = query.encode()
    tokens = duckdb.tokenize(query)
    while tokens and (tokens[-1][1] == duckdb.token_type.comment or raw[tokens[-1][0] : tokens[-1][0] + 1] == b";"):
        raw = raw[: tokens.pop()[0]]
    return raw.decode().rstrip()


class DuckDbBackend:
    """One source's DuckDB database (a file path or ``:memory:``), opened on first use, with
    ``seed`` SQL run once per open. A ``:memory:`` database lives in this process only."""

    max_rows_limit = MAX_ROWS_LIMIT["duckdb"]
    verifies_reads = True  # _statement(): exactly one SELECT, by DuckDB's own parser
    WRITES = ("INSERT", "UPDATE", "DELETE", "MERGE_INTO", "CREATE", "DROP", "ALTER")

    def __init__(self, path: str, seed: str | None = None) -> None:
        self.path = path
        self.seed = seed
        self._con: Any = None
        self._lock = threading.Lock()

    def _connection(self) -> Any:
        with self._lock:
            if self._con is None:
                import duckdb

                con = duckdb.connect(self.path)
                try:
                    if self.seed:
                        con.execute(self.seed)
                    con.execute("SET enable_external_access = false")
                    con.execute("SET lock_configuration = true")
                except Exception:
                    con.close()
                    raise
                self._con = con
            return self._con

    def _statement(self, con: Any, sql: str, allowed: Sequence[str], what: str) -> str:
        import duckdb

        try:
            statements = con.extract_statements(sql)
        except duckdb.Error as exc:
            raise JdbcError(f"DuckDB could not parse the SQL: {exc}") from None
        if len(statements) != 1 or statements[0].type.name not in allowed:
            raise JdbcError(what)
        query: str = statements[0].query
        return query

    def _run(self, fn: Any, *args: Any) -> Any:
        import duckdb

        try:
            return fn(self._connection(), *args)
        except JdbcError:
            raise
        except duckdb.Error as exc:
            raise JdbcError(f"DuckDB error: {exc}") from None

    def _query(self, con: Any, sql: str, bind: Bind, max_rows: int) -> Result:
        refusal = "sql_query runs one read statement (SELECT or WITH) only"
        query = self._statement(con, sql, ("SELECT",), refusal)
        if query.strip() not in sql:  # DuckDB rewrote it (PRAGMA x -> SELECT * FROM pragma_x())
            raise JdbcError(refusal)
        cursor = con.cursor()
        try:
            # Like /jdbcDataPreview/: the SQL runs as a derived table under a row limit.
            cursor.execute(
                f"SELECT * FROM ({_unterminated(query)}\n) AS _table LIMIT {int(max_rows) + 1}", list(bind or [])
            )
            columns = [Column(d[0], str(d[1])) for d in cursor.description]
            rows = [[cell(v) for v in row] for row in cursor.fetchall()]
        finally:
            cursor.close()
        return Result(columns, rows[:max_rows], truncated=len(rows) > max_rows)

    def _execute(self, con: Any, sql: str, bind: Bind) -> int | None:
        statement = self._statement(
            con,
            sql,
            self.WRITES,
            "sql_execute runs one INSERT, UPDATE, DELETE, MERGE, CREATE, DROP or ALTER statement only",
        )
        cursor = con.cursor()
        try:
            cursor.execute(statement, list(bind or []))
            row = cursor.fetchone() if cursor.description else None
        finally:
            cursor.close()
        return int(row[0]) if row and isinstance(row[0], int) else None

    async def query(self, conn: Connection, sql: str, bind: Bind, max_rows: int) -> Result:
        result: Result = await asyncio.to_thread(self._run, self._query, sql, bind, max_rows)
        return result

    async def execute(self, conn: Connection, sql: str, bind: Bind) -> int | None:
        count: int | None = await asyncio.to_thread(self._run, self._execute, sql, bind)
        return count

    async def aclose(self) -> None:
        with self._lock:
            if self._con is not None:
                self._con.close()
                self._con = None


def build_backends(
    sources: Mapping[str, DataSource],
    *,
    endpoint: str,
    token: str,
    transport: Any = None,
    retry_transport: RetryTransportFactory | None = None,
) -> dict[str, JdbcBackend]:
    """One backend per source: its own DuckDB database, or the one shared HTTP client."""
    backends: dict[str, JdbcBackend] = {}
    http = None
    for name, source in sources.items():
        if source.backend == "duckdb":
            backends[name] = DuckDbBackend(source.url, source.seed.read_text() if source.seed else None)
        else:
            if http is None:
                from .http_backend import JdbcHttpBackend

                http = JdbcHttpBackend(endpoint, token, transport=transport, retry_transport=retry_transport)
            backends[name] = http
    return backends
