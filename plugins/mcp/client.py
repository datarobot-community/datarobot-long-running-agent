"""MCP client: tool discovery over streamable HTTP, and per-call headers on every tool call.

The only module that imports ``mcp`` / ``langchain_mcp_adapters`` (the glue imports it only
when an MCP server is configured). ``discover`` lists the tools once per run, with that run's
headers, so each user sees the tools their own credentials open. The tools it returns carry no
headers of their own: each call gets the run's headers from ``header_source(runtime.context)``
through an adapters tool interceptor
(``MCPToolCallRequest.override(headers=...)``), so headers are passed explicitly per call,
never through shared state.

Each call opens its own MCP session (the adapters' default without a shared session):
``initialize``, ``notifications/initialized``, ``tools/call``, plus the ``tools/list`` the mcp
client sends to validate structured output. An ``isError`` result comes back as an error
``ToolMessage`` (``handle_tool_errors``); transport failures raise, often inside an
``ExceptionGroup`` (see ``middleware.map_error``).

Mechanics: imports nothing from ``backend.*``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.interceptors import MCPToolCallRequest
from langchain_mcp_adapters.sessions import StreamableHttpConnection, create_session
from langchain_mcp_adapters.tools import convert_mcp_tool_to_langchain_tool

from core.proxies import RetryTransportFactory, transports
from mcp.types import PaginatedRequestParams

logger = logging.getLogger(__name__)

HeaderSource = Callable[[Any], Awaitable[dict[str, str]]]


@dataclass(frozen=True)
class McpServer:
    name: str
    url: str
    timeout: float = 30.0


def _connection(server: McpServer, headers: dict[str, str] | None = None) -> StreamableHttpConnection:
    return {
        "transport": "streamable_http",
        "url": server.url,
        "headers": headers or {},
        "timeout": server.timeout,
        "sse_read_timeout": server.timeout,
    }


class CallerHeaders:
    """Adapters tool interceptor: the run's headers on each tool call."""

    def __init__(self, source: HeaderSource) -> None:
        self.source = source

    async def __call__(
        self, request: MCPToolCallRequest, handler: Callable[[MCPToolCallRequest], Awaitable[Any]]
    ) -> Any:
        context = getattr(request.runtime, "context", None)
        if context is None:
            raise RuntimeError("MCP tool called outside a run (no run context)")
        return await handler(request.override(headers=await self.source(context)))


def _retrying(
    retry_transport: RetryTransportFactory, *, connect_only: bool = False
) -> Callable[..., httpx.AsyncClient]:
    """An adapters ``httpx_client_factory`` whose clients retry transient errors, or only connect errors
    with ``connect_only``: tool calls, since a repeated call could do the work twice."""

    def factory(headers: dict[str, str] | None = None, timeout: Any = None, auth: Any = None) -> httpx.AsyncClient:
        routes = transports(retry_transport, connect_only=connect_only)
        return httpx.AsyncClient(headers=headers, timeout=timeout, auth=auth, follow_redirects=True, **routes)

    return factory


async def _list_tools(
    server: McpServer, headers: dict[str, str], retry_transport: RetryTransportFactory | None = None
) -> list[Any]:
    connection = _connection(server, headers)
    if retry_transport is not None:
        connection["httpx_client_factory"] = _retrying(retry_transport)
    async with create_session(connection) as session:
        await session.initialize()
        tools, cursor = [], None
        for _ in range(100):
            page = await session.list_tools(params=PaginatedRequestParams(cursor=cursor) if cursor else None)
            tools += page.tools
            if not (cursor := page.nextCursor):
                break
        return tools


async def discover(
    servers: Sequence[McpServer],
    sources: Mapping[str, HeaderSource],
    ctx: Any,
    *,
    timeout: float = 10.0,
    description_suffix: str = "",
    reraise: tuple[type[BaseException], ...] = (),
    retry_transport: RetryTransportFactory | None = None,
) -> list[BaseTool]:
    """One run's tools: every server listed with the run's headers (``sources[name](ctx)``, the
    same source its calls use). The headers come first, outside ``timeout``: an XAA exchange has
    its own timeouts, and a ``reraise`` failure there (the caller asks the user, then lists again)
    is never lost to the listing's. The listing gets ``timeout`` seconds for all servers together.
    A server that fails (or the whole listing timing out) is logged by exception type and skipped;
    a tool name already taken by an earlier server is skipped with a warning. Each tool's
    ``metadata["mcp_server"]`` names its server. ``retry_transport`` wraps the listing's transport, and the tool
    calls' in connect-only mode."""
    found: dict[str, BaseTool] = {}

    async def headers(server: McpServer) -> dict[str, str] | None:
        try:
            return await sources[server.name](ctx)
        except reraise:
            raise
        except Exception as exc:  # noqa: BLE001 - one server's credentials must not fail the run
            logger.warning("MCP server %s: no headers (%s); its tools are unavailable", server.name, _kind(exc))
            return None

    async def one(server: McpServer, sent: dict[str, str] | None) -> list[Any]:
        if sent is None:
            return []
        try:
            return await _list_tools(server, sent, retry_transport)
        except Exception as exc:  # noqa: BLE001 - an unreachable server must not fail the run
            logger.warning("MCP server %s: listing failed (%s); its tools are unavailable", server.name, _kind(exc))
            return []

    sent = await asyncio.gather(*(headers(s) for s in servers))
    try:
        async with asyncio.timeout(timeout):
            listed = await asyncio.gather(*(one(s, h) for s, h in zip(servers, sent, strict=True)))
    except TimeoutError:
        logger.warning("MCP listing timed out after %ss; MCP tools are unavailable", timeout)
        return []
    for server, tools in zip(servers, listed, strict=True):
        interceptor = CallerHeaders(sources[server.name])
        connection = _connection(server)
        if retry_transport is not None:
            connection["httpx_client_factory"] = _retrying(retry_transport, connect_only=True)
        for mcp_tool in tools:
            if mcp_tool.name in found:
                logger.warning("MCP tool %s from %s skipped: the name is taken", mcp_tool.name, server.name)
                continue
            tool = convert_mcp_tool_to_langchain_tool(
                None,
                mcp_tool,
                connection=connection,
                tool_interceptors=[interceptor],
                server_name=server.name,
            )
            tool.metadata = {**(tool.metadata or {}), "mcp_server": server.name}
            if description_suffix:
                tool.description = f"{tool.description}\n\n{description_suffix}".strip()
            found[tool.name] = tool
        logger.debug("MCP server %s: %d tools", server.name, len(tools))
    return list(found.values())


def _kind(exc: BaseException) -> str:
    """Exception type names, unwrapping groups (never messages: they may echo URLs or headers)."""
    if isinstance(exc, BaseExceptionGroup):
        return ", ".join(sorted({_kind(e) for e in exc.exceptions}))
    return type(exc).__name__
