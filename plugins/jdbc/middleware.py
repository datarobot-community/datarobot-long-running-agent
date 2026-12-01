"""``JdbcMiddleware``: carries the JDBC tools and wraps their calls.

The tools ride on this middleware (``AgentMiddleware.tools``) rather than ``agent_tools``, so
only the main agent has them: deepagents hands its general-purpose subagent the main agent's
tool list but not plugin middleware, and a subagent must not reach ``sql_execute`` without the
approval step below.

For each JDBC tool call, in order:

1. the named source must exist (and be writable, for ``sql_execute``), and the SQL of
   ``sql_query``/``sql_execute`` must be exactly one statement (``JdbcToolkit.statement``),
   else an error result, before any credential, approval or backend call;
2. its credential is resolved (``runtime.context.credential(spec)``). ``CredentialNeeded``
   propagates to the base ``CredentialMiddleware``, which wraps this one and pauses the run
   with ``credential_required`` before anything has run (the per-source equivalent of
   ``requires_credential``, which holds one static spec per tool);
3. ``sql_execute`` asks for approval per the source's policy: ``none`` (no prompt), ``sql``
   (SQL and binds), ``impact`` (default: also the estimated rows affected, from a COUNT through
   the read path with the same credential). The prompt is a ``HumanInTheLoopMiddleware``-shaped
   interrupt (``action_requests`` + ``review_configs``), so the core ``ToolApprovalHandler``
   and the approval panel render it unchanged and answer ``{"decisions": [...]}``;
4. the call runs; ``sql_execute`` only inside ``cleared(call id)``, which its body checks.

A write whose credential is missing asks for the credential first (index 0, taken by
``CredentialMiddleware`` on replay), then approval. On resume LangGraph replays both answers,
so neither is asked twice; the impact COUNT runs again (and may fail without blocking).

Every failure becomes a ``ToolMessage(status="error")`` the model can read, except graph
interrupts and the credential seam's errors, which propagate (``CredentialRejected`` only from
reads: the base middleware retries those once; a write is never retried).

Async only: the sync path returns an error for JDBC tools. Mechanics: imports
nothing from ``backend.*`` except the credential seam.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, override

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.errors import GraphBubbleUp
from langgraph.types import interrupt

from core.credentials import CredentialRejected, CredentialUnavailable

from .backends import JdbcError
from .sources import DataSource
from .tools import METADATA_KEY, READ, WRITE, JdbcToolkit, cleared

logger = logging.getLogger(__name__)

EXECUTE = "sql_execute"


def _error(call: dict[str, Any], text: str) -> ToolMessage:
    return ToolMessage(content=text, tool_call_id=call.get("id") or "", name=call.get("name"), status="error")


def describe_impact(impact: dict[str, Any] | None) -> str:
    if impact is None:
        return ""
    if "unknown" in impact:
        return f"impact unknown: {impact['unknown']}"
    if impact.get("estimate"):
        return f"Estimated rows affected: {impact['rows']} (an estimate: no transaction spans the count and the write)"
    return f"Rows affected: {impact['rows']} (rows in the statement)"


def approval_request(
    call: dict[str, Any], source: DataSource, sql: str, bind: list[Any], impact: dict[str, Any] | None
) -> dict[str, Any]:
    """One ``HumanInTheLoopMiddleware``-shaped request for this write."""
    args: dict[str, Any] = {"source": source.name, "sql": sql, "bind": bind}
    if impact is not None:
        args["impact"] = impact
    lines = [f"Run this write on {source.display_name} ({source.name})?"]
    if impact is not None:
        lines.append(describe_impact(impact))
    lines += ["", sql]
    if bind:
        lines.append(f"Binds: {json.dumps(bind, default=str)}")
    return {
        "action_requests": [{"name": EXECUTE, "args": args, "description": "\n".join(lines)}],
        "review_configs": [{"action_name": EXECUTE, "allowed_decisions": ["approve", "reject"]}],
    }


class JdbcMiddleware(AgentMiddleware):
    name = "Jdbc"

    def __init__(self, toolkit: JdbcToolkit, *, include_write: bool = True) -> None:
        super().__init__()
        self.toolkit = toolkit
        self.tools = [*toolkit.read_tools(), *(toolkit.write_tools() if include_write else [])]
        self._kinds: dict[str, str] = {t.name: (t.metadata or {})[METADATA_KEY] for t in self.tools}

    def _kind(self, request: Any) -> str | None:
        tool = request.tool
        if tool is None or not (tool.metadata or {}).get(METADATA_KEY):
            return None
        return self._kinds.get(request.tool_call.get("name"))

    @override
    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        if self._kind(request) is not None:
            return _error(request.tool_call, "JDBC tools run only on the async path.")
        return handler(request)

    @override
    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        if (kind := self._kind(request)) is None:
            return await handler(request)
        call = request.tool_call
        try:
            return await self._run(request, handler, kind)
        except Exception as exc:  # noqa: BLE001 - every failure becomes a tool result
            return self._map(exc, call, kind)

    async def _run(self, request: Any, handler: Callable[[Any], Awaitable[Any]], kind: str) -> Any:
        call = request.tool_call
        args = call.get("args") or {}
        if call.get("name") == "list_sources":
            return await handler(request)
        source = self.toolkit.source(str(args.get("source")), write=kind == WRITE)
        if call.get("name") in ("sql_query", EXECUTE):
            self.toolkit.statement(source, str(args.get("sql") or ""))  # JdbcError: refused before anything runs
        context = getattr(request.runtime, "context", None) if request.runtime is not None else None
        if source.spec is not None:
            if context is None:
                return _error(call, "This source needs a credential, but the run has no credential context.")
            await context.credential(source.spec)  # CredentialNeeded: credential_required, before anything runs
        if kind != WRITE:
            return await handler(request)
        if (refused := await self._approve(call, source, context)) is not None:
            return refused
        with cleared(call.get("id") or ""):
            return await handler(request)

    async def _approve(self, call: dict[str, Any], source: DataSource, context: Any) -> ToolMessage | None:
        """None when the write may run, else the rejection's tool result."""
        policy = source.write.approval if source.write else "impact"
        if policy == "none":
            return None
        args = call.get("args") or {}
        sql, bind = str(args.get("sql") or ""), list(args.get("bind") or [])
        impact = await self.toolkit.impact(source, context, sql, bind) if policy == "impact" else None
        answer = interrupt(approval_request(call, source, sql, bind, impact))
        decisions = answer.get("decisions") if isinstance(answer, dict) else None
        decision = decisions[0] if isinstance(decisions, list) and decisions and isinstance(decisions[0], dict) else {}
        if decision.get("type") == "approve":
            return None
        reason = f": {decision['message']}" if decision.get("message") else ""
        return _error(call, f"The user rejected this write{reason}. Nothing was executed. Don't retry unless they ask.")

    def _map(self, exc: Exception, call: dict[str, Any], kind: str) -> ToolMessage:
        if isinstance(exc, GraphBubbleUp | CredentialUnavailable):
            raise exc
        if isinstance(exc, CredentialRejected):
            if kind == READ:
                raise exc
            return _error(call, f"{exc}. The write did not run; tell the user.")
        if isinstance(exc, JdbcError):
            return _error(call, str(exc))
        logger.warning("JDBC tool %s failed: %s", call.get("name"), type(exc).__name__)
        return _error(call, f"{call.get('name')} failed ({type(exc).__name__}); tell the user, or try again shortly.")
