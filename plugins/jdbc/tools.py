"""``JdbcToolkit``: the SQL tool family over the configured sources, as two sets an app adds
independently: ``read_tools()`` (``list_sources``, ``list_tables``, ``describe_table``,
``sql_query``) and ``write_tools()`` (``sql_execute``, offered for sources with ``write`` only).

The model names a source and never sees URLs or credentials. The toolkit resolves the source's
credential through the run context (``runtime.context.credential(spec)``), applies the source's
mapping, and calls its backend. A rejected login on a read raises ``CredentialRejected`` (the
base middleware invalidates and retries once); on a write it is an error, never a retry.

``sql_query`` returns column types, up to ``inline_rows`` rows inline, and, when there are more,
the whole result as CSV at ``/results/<call id>.csv`` in the agent's filesystem (graph state,
so it is checkpointed: capped at ``result_max_bytes``).

Both SQL tools take exactly one statement (``statement()``, checked here once for every
backend, before approval and before any backend call; DuckDB checks again itself). A trailing
``;`` or comment is cut off before the SQL reaches the backend.

``sql_execute`` refuses to run unless ``JdbcMiddleware`` cleared that very call (``cleared``),
so wiring it in without the approval middleware fails closed.

Tools are async only. Mechanics: imports nothing from ``backend.*`` except the
credential seam. No ``from __future__ import annotations``: the tools' annotations (the
``Literal`` of source names) are resolved when ``read_tools``/``write_tools`` build them.
"""

import csv
import io
import json
import logging
import re
import warnings
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool
from langgraph.errors import GraphBubbleUp

from core.credentials import CredentialError, CredentialNeeded, CredentialRejected, CredentialUnavailable

from .backends import JdbcAuthRejected, JdbcBackend, JdbcError, Result
from .catalog import describe_table_sql, list_tables_sql
from .impact import estimate, read_only, single_statement
from .sources import Connection, DataSource, apply_mapping

logger = logging.getLogger(__name__)

INLINE_ROWS = 50
RESULT_MAX_BYTES = 1_000_000
SUBAGENT_NOTE = "Only the main agent has this tool: don't delegate work that needs it to a subagent."
READ, WRITE = "read", "write"
METADATA_KEY = "jdbc"

BindValue = str | int | float | bool | None

_cleared: ContextVar[str | None] = ContextVar("jdbc_write_cleared", default=None)


@contextmanager
def cleared(call_id: str) -> Generator[None]:
    """Mark ``call_id``'s ``sql_execute`` as cleared by the approval middleware."""
    token = _cleared.set(call_id)
    try:
        yield
    finally:
        _cleared.reset(token)


def readable(exc: BaseException) -> str:
    return str(exc) if isinstance(exc, JdbcError | CredentialRejected | CredentialUnavailable) else type(exc).__name__


def state_file_writer(path: str, content: str) -> None:
    """Write a file into the agent's state filesystem (deepagents' default backend for ``/``)."""
    from deepagents.backends import StateBackend

    StateBackend().write(path, content)


class JdbcToolkit:
    def __init__(
        self,
        sources: Mapping[str, DataSource],
        backends: Mapping[str, JdbcBackend],
        *,
        inline_rows: int = INLINE_ROWS,
        result_max_bytes: int = RESULT_MAX_BYTES,
        write_file: Callable[[str, str], None] = state_file_writer,
    ) -> None:
        self.sources = dict(sources)
        self.backends = dict(backends)
        self.inline_rows = inline_rows
        self.result_max_bytes = result_max_bytes
        self.write_file = write_file
        self.writes_offered = False  # set by write_tools(): list_sources reports writes only then

    @property
    def write_sources(self) -> list[str]:
        return [name for name, s in self.sources.items() if s.write is not None]

    def source(self, name: str, *, write: bool = False) -> DataSource:
        if (source := self.sources.get(name)) is None:
            raise JdbcError(f"Unknown source {name!r}; call list_sources")
        if write and source.write is None:
            raise JdbcError(f"Source {name!r} is read-only: sql_execute is not available for it")
        return source

    def row_cap(self, source: DataSource, requested: int | None = None) -> int:
        cap = min(source.max_rows, self.backends[source.name].max_rows_limit)
        return max(1, min(requested, cap)) if requested else cap

    async def connection(self, source: DataSource, ctx: Any) -> Connection:
        credential = await ctx.credential(source.spec) if source.spec is not None else None
        return apply_mapping(source, credential)

    async def read(self, source: DataSource, ctx: Any, sql: str, bind: Any, max_rows: int) -> Result:
        conn = await self.connection(source, ctx)
        try:
            return await self.backends[source.name].query(conn, sql, bind, max_rows)
        except JdbcAuthRejected as exc:
            if source.spec is None:
                raise JdbcError(str(exc)) from None
            raise CredentialRejected(source.spec, str(exc)) from None

    def statement(self, source: DataSource, sql: str) -> str:
        """``sql`` as exactly one statement, trailing ``;`` and comments cut off, or ``JdbcError``.
        A source whose dialect is unknown can't be checked, so its SQL tools refuse everything."""
        if not source.verifiable:
            raise JdbcError(
                f"SQL can't run on source {source.name!r}: its database's SQL dialect is not known, so the "
                "SQL can't be confirmed to be a single statement"
            )
        return single_statement(sql, source.dialect)

    async def query(self, source: DataSource, ctx: Any, sql: str, bind: Any, max_rows: int) -> Result:
        sql = self.statement(source, sql)
        # Anything sqlglot sees as a non-read never reaches a backend. Parse failure (None)
        # defers only to a backend that checks reads itself (DuckDB); pass-through fails
        # closed, since /jdbcDataPreview/'s derived-table wrap can be closed by crafted SQL.
        verifies = getattr(self.backends[source.name], "verifies_reads", False)
        verdict = read_only(sql, source.dialect)
        if verdict is False:
            raise JdbcError(
                "sql_query runs one read statement (SELECT, or WITH ... SELECT) only; writes go through sql_execute"
            )
        if verdict is None and not verifies:
            raise JdbcError(
                "sql_query could not confirm this SQL is one read statement (it did not parse as "
                f"{source.dialect or 'generic'} SQL), so it was not run; rewrite it as a single plain SELECT"
            )
        return await self.read(source, ctx, sql, bind, max_rows)

    async def execute(self, source: DataSource, ctx: Any, sql: str, bind: Any) -> int | None:
        sql = self.statement(source, sql)
        conn = await self.connection(source, ctx)
        try:
            return await self.backends[source.name].execute(conn, sql, bind)
        except JdbcAuthRejected as exc:
            raise JdbcError(f"{exc}. The write did not run; tell the user (it is not retried).") from None

    async def impact(self, source: DataSource, ctx: Any, sql: str, bind: Any) -> dict[str, Any]:
        """``{"rows": n, "estimate": True}`` or ``{"unknown": reason}``, plus statement and
        objects. Never raises except ``CredentialNeeded`` (and graph interrupts): a COUNT that
        fails, on the first pass or on a resume, never blocks the write it describes."""
        if not source.verifiable:
            return {
                "statement": "",
                "objects": [],
                "unknown": "the database's SQL dialect is not known, so the statement can't be analyzed",
            }
        try:
            sql = self.statement(source, sql)
        except JdbcError as exc:
            return {"statement": "", "objects": [], "unknown": str(exc)}
        found = estimate(sql, bind, source.dialect)
        info: dict[str, Any] = {"statement": found.statement, "objects": found.objects}
        if found.rows is not None:
            return {**info, "rows": found.rows, "estimate": False}
        if found.count_sql is None:
            return {**info, "unknown": found.unknown}
        # The COUNT runs before approval, through read(), which skips the read-only guard.
        if read_only(found.count_sql, source.dialect) is not True and not getattr(
            self.backends[source.name], "verifies_reads", False
        ):
            return {**info, "unknown": "the derived COUNT could not be confirmed to be one read statement"}
        try:
            result = await self.read(source, ctx, found.count_sql, found.count_bind, 1)
            count = result.rows[0][0]
            if count is None:
                raise ValueError("the COUNT returned NULL")
            return {**info, "rows": int(count), "estimate": True}
        except CredentialNeeded, GraphBubbleUp:
            raise
        except Exception as exc:  # noqa: BLE001 - becomes "impact unknown"
            logger.info("jdbc %s: impact count failed: %s", source.name, type(exc).__name__)
            return {**info, "unknown": f"count failed ({readable(exc)})"}

    async def connected(self, source: DataSource, ctx: Any) -> bool | str:
        if source.spec is None:
            return True
        try:
            await ctx.credential(source.spec)
        except CredentialError:
            return "unknown"
        except CredentialUnavailable:  # CredentialNeeded too: listing never pauses the run
            return False
        return True

    def _csv(self, result: Result) -> tuple[str, int, bool]:
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow([c.name for c in result.columns])
        written = 0
        for row in result.rows:
            mark = out.tell()
            writer.writerow(row)
            if out.tell() > self.result_max_bytes:
                out.seek(mark)
                out.truncate()
                return out.getvalue(), written, True
            written += 1
        return out.getvalue(), written, False

    def preview(self, source: DataSource, result: Result, call_id: str, max_rows: int) -> str:
        shown = result.rows[: self.inline_rows]
        payload: dict[str, Any] = {
            "source": source.name,
            "columns": [{"name": c.name, "type": c.type} for c in result.columns],
            "rows": shown,
            "row_count": len(result.rows),
            "truncated": result.truncated,
        }
        notes = []
        if result.truncated:
            notes.append(
                f"The result hit the row cap ({max_rows}); there may be more rows. Narrow the query or aggregate."
            )
        if len(result.rows) > len(shown):
            path = f"/results/{re.sub(r'[^A-Za-z0-9_-]', '_', call_id or 'result')}.csv"
            content, written, cut = self._csv(result)
            self.write_file(path, content)
            payload |= {"file": path, "file_rows": written, "file_truncated": cut}
            notes.append(
                f"Showing {len(shown)} of {len(result.rows)} rows; {written} rows are in {path} (read_file pages through it)."
                + (f" The file stopped at {self.result_max_bytes} bytes." if cut else "")
            )
        if notes:
            payload["note"] = " ".join(notes)
        return json.dumps(payload, default=str)

    def read_tools(self) -> list[BaseTool]:
        kit = self
        # A Literal of the source names, built at runtime for the tools' argument schemas.
        if TYPE_CHECKING:
            Source: TypeAlias = str
        else:
            Source = Literal[tuple(self.sources)]  # noqa: N806 - a type

        @tool(
            description="List the SQL data sources you can query: names, descriptions, whether each is read-only "
            "or also writable, and whether the user is connected to it. " + SUBAGENT_NOTE
        )
        async def list_sources(runtime: ToolRuntime) -> str:
            listed = []
            for name, source in kit.sources.items():
                listed.append(
                    {
                        "name": name,
                        "display_name": source.display_name,
                        "description": source.description,
                        "read": True,
                        "write": source.write is not None and kit.writes_offered,
                        "approval": source.write.approval if source.write else None,
                        "connected": await kit.connected(source, runtime.context),
                    }
                )
            return json.dumps(listed)

        # The tool's argument is `schema`, like the SQL term; pydantic warns that it shadows
        # BaseModel.schema(), which the generated args model never uses.
        warnings.filterwarnings("ignore", message='Field name "schema" in ', category=UserWarning)

        @tool(
            description="List tables in a SQL source (optionally one schema, and a LIKE pattern on the table name). "
            + SUBAGENT_NOTE
        )
        async def list_tables(
            source: Source, runtime: ToolRuntime, schema: str | None = None, like: str | None = None
        ) -> str:
            src = kit.source(source)
            sql, bind = list_tables_sql(src.dialect, schema, like)
            result = await kit.read(src, runtime.context, sql, bind, kit.row_cap(src))
            tables = [{"schema": r[0], "name": r[1], "type": r[2]} for r in result.rows]
            return json.dumps({"source": source, "tables": tables, "truncated": result.truncated})

        @tool(
            description="Describe a table's columns (name, type, nullable) in a SQL source. table is 'name' or "
            "'schema.name'. " + SUBAGENT_NOTE
        )
        async def describe_table(source: Source, table: str, runtime: ToolRuntime) -> str:
            src = kit.source(source)
            sql, bind = describe_table_sql(src.dialect, table)
            result = await kit.read(src, runtime.context, sql, bind, kit.row_cap(src))
            if not result.rows:
                raise JdbcError(f"No table {table!r} in source {source!r}; call list_tables")
            columns = [{"name": r[0], "type": r[1], "nullable": r[2]} for r in result.rows]
            return json.dumps({"source": source, "table": table, "columns": columns})

        @tool(
            description="Run one read-only SQL query (SELECT, or WITH ... SELECT) on a source. Use ? placeholders "
            "with bind for values. Returns column types and up to 50 rows inline; larger results are saved as CSV "
            "under /results/ and the path is returned. Rows are capped per source (max_rows lowers the cap). "
            + SUBAGENT_NOTE
        )
        async def sql_query(
            source: Source,
            sql: str,
            runtime: ToolRuntime,
            bind: list[BindValue] | None = None,
            max_rows: int | None = None,
        ) -> str:
            src = kit.source(source)
            cap = kit.row_cap(src, max_rows)
            result = await kit.query(src, runtime.context, sql, bind, cap)
            return kit.preview(src, result, runtime.tool_call_id or "", cap)

        tools = [list_sources, list_tables, describe_table, sql_query]
        for t in tools:
            t.metadata = {**(t.metadata or {}), METADATA_KEY: READ}
        return tools

    def write_tools(self) -> list[BaseTool]:
        if not self.write_sources:
            return []
        kit = self
        if TYPE_CHECKING:
            Writable: TypeAlias = str
        else:
            Writable = Literal[tuple(self.write_sources)]  # noqa: N806 - a type
        self.writes_offered = True

        @tool(
            description="Run one write statement (INSERT, UPDATE, DELETE, MERGE, CREATE, DROP, ALTER) on a writable "
            "source. Use ? placeholders with bind. The user may be asked to approve it first, with an estimate of "
            "the rows affected. Never run twice automatically. " + SUBAGENT_NOTE
        )
        async def sql_execute(
            source: Writable, sql: str, runtime: ToolRuntime, bind: list[BindValue] | None = None
        ) -> str:
            if _cleared.get() is None or _cleared.get() != runtime.tool_call_id:
                raise JdbcError("sql_execute runs only behind its approval middleware; nothing was executed")
            src = kit.source(source, write=True)
            count = await kit.execute(src, runtime.context, sql, bind)
            if count is not None:
                return f"Executed on {src.display_name}: {count} rows affected."
            return f"Executed on {src.display_name}. No row count is returned; verify with sql_query if it matters."

        sql_execute.metadata = {**(sql_execute.metadata or {}), METADATA_KEY: WRITE}
        return [sql_execute]

    async def aclose(self) -> None:
        for backend in {id(b): b for b in self.backends.values()}.values():
            await backend.aclose()
