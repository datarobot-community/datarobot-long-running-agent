"""``JdbcHttpBackend``: DataRobot's pass-through JDBC routes, ``POST /jdbcDataPreview/`` (reads)
and ``POST /jdbcExecution/`` (writes), with ``{jdbcUrl, sql, maxRows, parameters, bindParams}``.
A JDBC gateway workload speaks the same contract, so ``gateway:<name>`` will reuse this client
with another base URL.

- Raw ``httpx``, not ``dr.Client`` (whose retries would repeat a write). A write is retried
  only on a connect error (nothing reached the server): one whose outcome is unknown must be
  checked with a read. A preview, on its own client, retries transient errors with ``retry_transport``
  (``context.retry_transport``); a slow one that fails past the retry budget is not run again.
- The response has no truncation flag, so ``len(records) == maxRows`` counts as truncated.
- 403 with ``Details:`` and no privilege wording is a rejected login (``JdbcAuthRejected``);
  a missing grant, an SQL error (400 ``SQL [``) and the rest become readable ``JdbcError``s.
- Connection parameters, bodies, URLs and tokens are never logged or put in an error: logs
  carry the source, the route and the status only.

Mechanics: imports nothing from ``backend.*``.
"""

from __future__ import annotations

import logging
import re
from typing import Any, override

import httpx

from core.proxies import RetryTransportFactory, transports

from .backends import Bind, Column, JdbcAuthRejected, JdbcError, Result
from .sources import MAX_ROWS_LIMIT, Connection

logger = logging.getLogger(__name__)

PREVIEW, EXECUTE = "/jdbcDataPreview/", "/jdbcExecution/"
# Client read timeouts: the server's deadlines (300 s, 30 s) plus a margin.
TIMEOUTS = {PREVIEW: 310.0, EXECUTE: 40.0}
_PRIVILEGE = re.compile(
    r"permission denied|permission was denied|command denied to user|insufficient privileges|not authorized",
    re.IGNORECASE,
)


def _message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return ""
    return str(body.get("message") or "") if isinstance(body, dict) else ""


def _clean(sql: str) -> str:
    """No trailing ``;`` (the server rejects one); end with a newline so a trailing line
    comment can't swallow the preview wrapper."""
    return sql.strip().rstrip(";").rstrip() + "\n"


class JdbcHttpBackend:
    max_rows_limit = MAX_ROWS_LIMIT["datarobot"]
    # The server only wraps the SQL as a derived table; SQL that closes the wrapper runs as
    # several statements under autocommit, so reads must pass sqlglot before they get here.
    verifies_reads = False

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_transport: RetryTransportFactory | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._token = token
        self._transport = transport
        self._retry_transport = retry_transport
        # One per route: EXECUTE's client retries connect errors only, as a write may have reached the database.
        self._clients: dict[str, httpx.AsyncClient] = {}

    def _client(self, route: str) -> httpx.AsyncClient:
        # Opened on first use and again after aclose() (a later app lifespan reuses the plugin).
        client = self._clients.get(route)
        if client is None or client.is_closed:
            routes = transports(self._retry_transport, connect_only=route == EXECUTE, test_transport=self._transport)
            client = self._clients[route] = httpx.AsyncClient(
                **routes, headers={"Authorization": f"Bearer {self._token}"}
            )
        return client

    @override
    def __repr__(self) -> str:
        return f"JdbcHttpBackend({self.base_url!r})"

    async def _post(self, conn: Connection, route: str, body: dict[str, Any]) -> httpx.Response:
        try:
            response = await self._client(route).post(f"{self.base_url}{route}", json=body, timeout=TIMEOUTS[route])
        except httpx.HTTPError as exc:
            logger.warning("jdbc %s %s: %s", conn.source, route, type(exc).__name__)
            outcome = (
                " The write's outcome is unknown: check with sql_query before trying again." if route == EXECUTE else ""
            )
            raise JdbcError(f"Could not reach DataRobot's JDBC route ({type(exc).__name__}).{outcome}") from None
        logger.info("jdbc %s %s -> %s", conn.source, route, response.status_code)
        if response.status_code != 200:
            self._raise(conn, route, response)
        return response

    def _raise(self, conn: Connection, route: str, response: httpx.Response) -> None:
        status, message = response.status_code, _message(response)
        if status == 403 and "Details:" in message and not _PRIVILEGE.search(message):
            keys = ", ".join(sorted(conn.parameters)) or "none"
            raise JdbcAuthRejected(
                f"The database rejected the login for source {conn.source} (mapped properties: {keys})"
            )
        if status == 403 and "Details:" in message:
            raise JdbcError(f"The login works but lacks a grant: {message.split('Details:', 1)[1].strip()}")
        if status == 403:
            raise JdbcError("DataRobot refused this JDBC route for the app's API token (403)")
        if status == 401:
            raise JdbcError("DataRobot rejected the app's API token (401)")
        if status == 404:
            raise JdbcError("This DataRobot has no such JDBC route (preview needs API 2.43, execute 2.45)")
        if status == 400 and message.startswith("SQL ["):
            raise JdbcError(f"SQL error: {message}")
        if status == 408:
            raise JdbcError(
                "The database did not answer in time (408)"
                + (
                    "; the write's outcome is unknown: check with sql_query"
                    if route == EXECUTE
                    else "; make the query cheaper"
                )
            )
        if status == 429:
            raise JdbcError(
                "DataRobot is busy (429); try again shortly"
                + (", after checking with sql_query whether the write happened" if route == EXECUTE else "")
            )
        detail = f": {message}" if message and status in (400, 422) else ""
        raise JdbcError(f"DataRobot's JDBC route failed ({status}){detail}")

    async def query(self, conn: Connection, sql: str, bind: Bind, max_rows: int) -> Result:
        max_rows = max(1, min(int(max_rows), self.max_rows_limit))
        body: dict[str, Any] = {
            "jdbcUrl": conn.url,
            "sql": _clean(sql),
            "maxRows": max_rows,
            "parameters": conn.parameters,
        }
        if bind:
            body["bindParams"] = list(bind)
        data = (await self._post(conn, PREVIEW, body)).json()
        schema = {s.get("name"): s for s in data.get("resultSchema") or []}
        columns = [
            Column(name, str((schema.get(name) or {}).get("dataType") or "")) for name in data.get("columns") or []
        ]
        records = [list(r) for r in data.get("records") or []]
        return Result(columns, records, truncated=len(records) >= max_rows)

    async def execute(self, conn: Connection, sql: str, bind: Bind) -> int | None:
        body: dict[str, Any] = {"jdbcUrl": conn.url, "sql": _clean(sql), "parameters": conn.parameters}
        if bind:
            body["bindParams"] = list(bind)
        response = await self._post(conn, EXECUTE, body)
        if (message := _message(response)) != "OK":
            raise JdbcError(
                f"DataRobot ran the write but did not confirm it ({message or 'no message'}); check with sql_query"
            )
        return None

    async def aclose(self) -> None:
        for client in self._clients.values():
            await client.aclose()
