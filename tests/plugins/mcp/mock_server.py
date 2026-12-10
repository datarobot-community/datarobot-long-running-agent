"""A stub of DataRobot Global MCP's datastore tools over streamable HTTP, recording the
headers of every request, for running the MCP plugin end to end without DataRobot.

    MOCK_SESSION_SECRET_KEY=<the app's SESSION_SECRET_KEY> uv run uvicorn tests.plugins.mcp.mock_server:app --port 8767

Then run the app with ``SESSION_SECRET_KEY=<same>`` and the stub in workflow.yaml's ``mcp.servers``
(plugins/mcp/README.md, "Local check").

Tools (drtools ``predictive/data.py`` signatures): ``catalog_list_datastores``,
``catalog_browse_datastore`` and ``catalog_query_datastore``. Queries against ``ds-nocred``
fail the way Global MCP does for a caller with no credential for the data connection
(a ToolError, ``isError`` on the wire, with the text Global MCP was seen to return); ``ds-slow``
sleeps ``MOCK_SLOW_SECONDS`` (default 30).

Test hooks (stub only, localhost):

* ``GET /admin/requests``: per MCP request, the JSON-RPC method and tool, header names, the
  Bearer token's ``sha256[:12]``, the auth-context claims (verified with
  ``MOCK_SESSION_SECRET_KEY``; ``"invalid"`` otherwise) and forwarded provider headers (names).
  Never a raw value. ``DELETE`` clears them.
* ``POST /admin/status/{code}``: answer every MCP request with ``code`` (``0``: back to normal).
* ``GET /admin/tokens``: every raw auth-context JWT seen since start, so a smoke test can grep logs for them.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from typing import Any

import jwt
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

CONTEXT_HEADER = "x-datarobot-authorization-context"
NOCRED = "ds-nocred"
# What Global MCP answers for a Snowflake connection the caller
# has no default credential for: previewQuery's 422, wrapped by drtools (a FastMCP adds its own
# "Error executing tool ..." prefix here, Global MCP's says "Error calling tool ...").
NOCRED_ERROR = (
    "DataRobot API error (422): 422 client error: "
    "{'message': 'Credentials were not provided and default credentials were not found.'}"
)
DATASTORES = [
    {"id": "ds-1", "canonical_name": "Sales (Snowflake)", "type": "jdbc", "driver": "snowflake"},
    {"id": NOCRED, "canonical_name": "Finance (Snowflake, no credential)", "type": "jdbc", "driver": "snowflake"},
]
ROWS = [{"NAME": "ACME", "AMOUNT": 42}, {"NAME": "Globex", "AMOUNT": 7}]

mcp = FastMCP("stub-global-mcp", stateless_http=True, json_response=True)


@mcp.tool()
async def catalog_list_datastores(offset: int | None = None, limit: int = 100, datastore_type: str = "all") -> dict:
    """List the DataRobot data connections (datastores) the caller can use."""
    return {"datastores": DATASTORES[offset or 0 :][:limit], "count": len(DATASTORES)}


@mcp.tool()
async def catalog_browse_datastore(
    datastore_id: str, path: str | None = None, offset: int = 0, limit: int = 100, search: str | None = None
) -> dict:
    """Browse the schemas and tables of a datastore."""
    if datastore_id == NOCRED:
        raise ToolError(NOCRED_ERROR)
    return {"datastore_id": datastore_id, "tables": [{"schema": "PUBLIC", "name": "ORDERS"}][offset:][:limit]}


@mcp.tool()
async def catalog_query_datastore(datastore_id: str, sql: str, offset: int = 0, limit: int = 100) -> dict:
    """Run a read-only SQL query against a datastore (at most 9,999 rows)."""
    if datastore_id == NOCRED:
        raise ToolError(NOCRED_ERROR)
    if datastore_id == "ds-slow":
        await asyncio.sleep(float(os.getenv("MOCK_SLOW_SECONDS", "30")))
    rows = ROWS[offset:][:limit]
    return {"columns": ["NAME", "AMOUNT"], "rows": rows, "row_count": len(rows)}


class Recorder:
    """Pure ASGI: records each /mcp request (headers + JSON-RPC body), optionally forces a status."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.requests: list[dict[str, Any]] = []
        self.tokens: set[str] = set()  # every auth context seen; not cleared by reset()
        self.status = 0
        self.call_status = 0  # like status, for tools/call only (the listing still works)
        self.secret = os.getenv("MOCK_SESSION_SECRET_KEY") or None

    def reset(self) -> None:
        self.requests.clear()
        self.status = self.call_status = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith("/mcp"):
            await self.app(scope, receive, send)
            return
        chunks: list[bytes] = []
        while True:
            message = await receive()
            chunks.append(message.get("body", b""))
            if not message.get("more_body"):
                break
        body = b"".join(chunks)
        try:
            rpc = json.loads(body) if body else {}
        except ValueError:
            rpc = {}
        params = rpc.get("params") or {} if isinstance(rpc, dict) else {}
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        if token := headers.get(CONTEXT_HEADER):
            self.tokens.add(token)
        self.requests.append(
            {
                "http_method": scope["method"],
                "method": rpc.get("method") if isinstance(rpc, dict) else None,
                "tool": params.get("name"),
                "arguments": params.get("arguments"),
                "headers": headers,
            }
        )
        status = self.status or (self.call_status if params.get("name") and rpc.get("method") == "tools/call" else 0)
        if status:
            await Response(json.dumps({"error": f"forced {status}"}), status)(scope, receive, send)
            return
        sent = False

        async def replay() -> Message:
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay, send)

    def view(self, request: dict[str, Any]) -> dict[str, Any]:
        """One request without raw secrets."""
        headers = request["headers"]
        bearer = headers.get("authorization", "").removeprefix("Bearer ")
        context: Any = None
        if token := headers.get(CONTEXT_HEADER):
            try:
                context = jwt.decode(token, self.secret or "", algorithms=["HS256"]) if self.secret else "unverified"
            except jwt.InvalidTokenError:
                context = "invalid"
        return {
            "http_method": request["http_method"],
            "method": request["method"],
            "tool": request["tool"],
            "arguments": request["arguments"],
            "header_names": sorted(headers),
            "bearer_sha256": hashlib.sha256(bearer.encode()).hexdigest()[:12] if bearer else None,
            "context": context,
            "forwarded": sorted(h for h in headers if h.startswith("x-datarobot-") and h.endswith("-access-token")),
        }


def _local(request: Request) -> bool:
    return (request.client.host if request.client else "") in {"127.0.0.1", "::1", "localhost", "testclient"}


async def admin_requests(request: Request) -> Response:
    if not _local(request):
        return Response(status_code=403)
    if request.method == "DELETE":
        recorder.reset()
        return Response(status_code=204)
    return JSONResponse([recorder.view(r) for r in recorder.requests])


async def admin_status(request: Request) -> Response:
    if not _local(request):
        return Response(status_code=403)
    recorder.status = int(request.path_params["code"])
    return JSONResponse({"status": recorder.status})


async def admin_tokens(request: Request) -> Response:
    if not _local(request):
        return Response(status_code=403)
    return JSONResponse(sorted(recorder.tokens))


starlette_app = mcp.streamable_http_app()
starlette_app.router.routes += [
    Route("/admin/requests", admin_requests, methods=["GET", "DELETE"]),
    Route("/admin/status/{code:int}", admin_status, methods=["POST"]),
    Route("/admin/tokens", admin_tokens, methods=["GET"]),
]
recorder = Recorder(starlette_app)
app = recorder
