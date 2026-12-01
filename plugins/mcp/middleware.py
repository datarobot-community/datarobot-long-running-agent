"""``McpToolsMiddleware``: puts the discovered MCP tools in front of the model and runs them.

The tools are listed per run, with the caller's headers (``Toolset``), so they can't be
``agent_tools``. langchain's dynamic-tool path takes them instead: ``awrap_model_call`` adds
them to ``request.tools`` and ``awrap_tool_call`` hands ToolNode the tool for a call it has no
registered tool for (``request.override(tool=...)``). Registered tools always win: a call is
intercepted only when ``request.tool is None``, and an MCP tool whose name is already offered
(a built-in, a profile tool) is not added.

Errors become tool results the model can read, never run failures:

- an ``isError`` result (e.g. Global MCP's ToolError for a data connection the caller has no
  credential for) keeps the server's text; when it mentions a credential, a hint is appended;
- HTTP 401/403: the credential was rejected; not worth retrying;
- anything else (connect errors, 5xx, timeouts, the whole call taking longer than ``timeout``):
  temporarily unavailable.

``GraphBubbleUp`` and the ``reraise`` types (the credential seam's ``CredentialUnavailable``,
for ``CredentialMiddleware`` to format) propagate, also from inside an ``ExceptionGroup``.

Mechanics: imports nothing from ``backend.*``.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, override
from weakref import WeakKeyDictionary

import httpx
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, ToolException
from langgraph.errors import GraphBubbleUp
from langgraph.types import interrupt

from core.credentials import CredentialNeeded, interrupt_payload

logger = logging.getLogger(__name__)

CREDENTIAL_HINT = (
    "The user probably has no credential for this data connection: they can add one in DataRobot "
    "(the data connection's credentials), then ask again. Don't retry until they do."
)
_CREDENTIAL = re.compile(r"credential", re.IGNORECASE)


@dataclass
class Toolset:
    """Each run's tools, listed by ``lister(ctx, ask)`` on the run's first model call and kept
    until the run ends (its context is collected). The lifespan sets ``lister``; None: no tools.

    With ``ask``, a server that needs a credential only the user can supply raises
    ``CredentialNeeded`` and nothing is kept: ``McpToolsMiddleware`` pauses the run with
    ``credential_required`` and lists again. Without it, that server is skipped like a failed one."""

    lister: Callable[[Any, bool], Awaitable[list[BaseTool]]] | None = None
    # Called with the run's context and the server's name when that server answers 401/403: drops
    # the run's cached token for it (XAA) and says whether there was one, so the next call gets new.
    refresh: Callable[[Any, str], bool] | None = None
    _runs: WeakKeyDictionary[Any, list[BaseTool]] = field(default_factory=WeakKeyDictionary)

    async def tools(self, ctx: Any, *, ask: bool = False) -> list[BaseTool]:
        if self.lister is None or ctx is None:
            return []
        key = getattr(ctx, "credentials", ctx)  # one object per run, hashed by identity
        if (tools := self._runs.get(key)) is None:
            tools = self._runs[key] = await self.lister(ctx, ask)
        return tools

    async def tools_or_ask(self, ctx: Any) -> list[BaseTool]:
        """The run's tools; pauses once for the user's credential (see the class docstring). On
        resume the model call runs again from the top: with the credential now there, nothing is
        asked; still missing, the stored answer is returned and the server is skipped."""
        try:
            return await self.tools(ctx, ask=True)
        except CredentialNeeded as exc:
            interrupt(interrupt_payload(exc, {}))
            return await self.tools(ctx)


def leaves(exc: BaseException) -> list[BaseException]:
    if isinstance(exc, BaseExceptionGroup):
        return [leaf for inner in exc.exceptions for leaf in leaves(inner)]
    return [exc]


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b if isinstance(b, str) else str(b.get("text", "")) for b in content if isinstance(b, str | dict)
        )
    return str(content)


def _all_text(content: Any) -> bool:
    return isinstance(content, list) and all(isinstance(b, dict) and b.get("type") == "text" for b in content)


def with_hint(text: str) -> str:
    return f"{text}\n\n{CREDENTIAL_HINT}" if _CREDENTIAL.search(text) else text


def _error(call: dict[str, Any], text: str) -> ToolMessage:
    return ToolMessage(content=text, tool_call_id=call.get("id") or "", name=call.get("name"), status="error")


def map_error(
    exc: Exception,
    call: dict[str, Any],
    reraise: tuple[type[BaseException], ...],
    refreshed: Callable[[], bool] = lambda: False,
) -> ToolMessage:
    found = leaves(exc)
    for leaf in found:
        if isinstance(leaf, (GraphBubbleUp, *reraise)):
            raise leaf
    name = call.get("name")
    statuses = {leaf.response.status_code for leaf in found if isinstance(leaf, httpx.HTTPStatusError)}
    if statuses & {401, 403}:
        if refreshed():
            return _error(
                call,
                f"{name}: the access token was rejected ({min(statuses & {401, 403})}) and dropped. "
                "Call the tool again once to use a new one.",
            )
        return _error(
            call,
            f"DataRobot rejected the credential for {name} ({min(statuses & {401, 403})}). "
            "Tell the user; retrying won't help.",
        )
    if tool_errors := [leaf for leaf in found if isinstance(leaf, ToolException)]:
        return _error(call, with_hint(f"{name} failed: {tool_errors[0]}"))
    kinds = ", ".join(sorted({type(leaf).__name__ for leaf in found}))
    logger.warning("MCP tool %s failed: %s", name, kinds)
    return _error(call, f"{name} is temporarily unavailable ({kinds}); try again shortly.")


def _context(request: Any) -> Any:
    return getattr(getattr(request, "runtime", None), "context", None)


class McpToolsMiddleware(AgentMiddleware):
    name = "GlobalMCP"

    def __init__(
        self, toolset: Toolset, *, timeout: float = 30.0, reraise: tuple[type[BaseException], ...] = ()
    ) -> None:
        super().__init__()
        self.toolset = toolset
        self.timeout = timeout
        self.reraise = reraise
        self._shadowed: set[str] = set()

    @override
    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return handler(request)  # MCP tools are async-only

    @override
    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return handler(request)

    @override
    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        if not (run_tools := await self.toolset.tools_or_ask(_context(request))):
            return await handler(request)
        offered = {t.get("name") if isinstance(t, dict) else getattr(t, "name", None) for t in request.tools}
        extra = []
        for tool in run_tools:
            if tool.name not in offered:
                extra.append(tool)
            elif tool.name not in self._shadowed:
                self._shadowed.add(tool.name)
                logger.warning("MCP tool %s not offered: a tool of that name already exists", tool.name)
        return await handler(request.override(tools=[*request.tools, *extra]) if extra else request)

    @override
    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        call = request.tool_call
        if request.tool is not None:
            return await handler(request)
        if (
            tool := next((t for t in await self.toolset.tools(_context(request)) if t.name == call["name"]), None)
        ) is None:
            return await handler(request)
        try:
            async with asyncio.timeout(self.timeout):
                result = await handler(request.override(tool=tool))
        except Exception as exc:  # noqa: BLE001 - every failure becomes a tool result
            refresh = self.toolset.refresh
            server = (tool.metadata or {}).get("mcp_server", "")
            return map_error(
                exc, call, self.reraise, lambda: refresh is not None and refresh(_context(request), server)
            )
        if isinstance(result, ToolMessage) and result.status == "error":
            return _error(call, with_hint(_text(result.content)))
        if isinstance(result, ToolMessage) and _all_text(result.content):
            # Plain text for the model, the AG-UI snapshot and thread history alike.
            return result.model_copy(update={"content": _text(result.content)})
        return result
