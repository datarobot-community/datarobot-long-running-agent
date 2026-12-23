"""``ReplaySafetyMiddleware``: idempotency keys, an intent record, and an ask before an
unsafe tool call that may already have run is run again.

A tool declares itself with LangChain's own ``tool.metadata["replay_safe"]`` (``True`` or
``False``). Only calls to tools declared ``False`` are recorded; others get only the key and,
when declared ``True``, retries.

- **Key.** Every call gets ``idempotency_key(scope, thread, tool call id, tool name)``: stable
  across replays of the same call, because the checkpoint keeps the tool call id. A tool reads
  it from its ``runtime: ToolRuntime`` argument as ``runtime.config["metadata"]["idempotency_key"]``
  (absent when the graph runs without this middleware, as a custom graph may). Not an ``InjectedToolArg``: LangGraph's ``ToolNode`` strips
  every injected argument from the call, middleware's included, so only the runtime carries it.
- **Intent and outcome** (``awrap_tool_call``). For a recorded call, an intent document
  (``replay`` namespace, the caller's scope, doc id = the key) is written before the tool
  runs, and an outcome document (``<key>:out``) after it, copied onto the intent. The
  result, when it is short text, is stored just before the outcome (``tool_io`` namespace, same key).
  A call the model has just made in this process skips the read.
  Any other call (a resume, a retry, a cold replica) reads first:
  - no intent: it never started, so record and run;
  - an intent with other arguments: an idempotency conflict, not run;
  - an outcome with a result: return the recorded result, not run again;
  - an outcome ``paused`` (the tool paused itself, e.g. for a credential): run again, as ``resumed``;
  - an outcome ``resumed`` (stopped or failed in a run that followed an answer): not run, the model
    asks the user (see ``_resume``);
  - otherwise (started, outcome unknown): ask before running an unsafe tool, with the same
    ``action_requests`` shape as HITL so the approval card shows it; run a safe one again.
- **Dangling calls** (``awrap_model_call``). After a crash and a new user message, deepagents
  answers the unfinished call with "did not complete". For a call that has an intent, the
  model instead reads either the recorded result or "started, outcome unknown", with the
  key. This changes the model request only, not the graph state or the saved history.
- **Retries**. A call to a tool declared ``replay_safe=True`` is retried up to
  ``RETRIES`` times with backoff, on transient errors only (``transient``): LangChain's
  ``ToolRetryMiddleware``, inside the intent, so one intent and one outcome cover every
  attempt. Unsafe and undeclared tools are never retried. Model calls are not retried here:
  ``ResilientChatOpenAI`` already retries them at the client.

Root graph (and forked subagents, which inherit its middleware) only: ``graph.build_parts`` adds
it after the plugins' middleware, which isn't installed on declarative, general-purpose or compiled subagent graphs, so their tool calls get
no key, record or ask.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any, override

import httpx
from langchain.agents.middleware import AgentMiddleware, ToolRetryMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphInterrupt
from langgraph.types import interrupt

from core.credentials import CredentialUnavailable
from core.storage import content

logger = logging.getLogger(__name__)

NAMESPACE = "replay"
CONTENT_NAMESPACE = "tool_io"
KEY_ARG = "idempotency_key"
RESUMED = "resumed"  # the outcome of a call that runs after the user's answer, until it ends (see ``_resume``)
MAX_RESULT_CHARS = 8000
CACHE_SIZE = 4096
RETRIES = 2
# deepagents' PatchToolCallsMiddleware text for a call with no ToolMessage (deepagents 0.7).
DANGLING = "Tool call {name} with id {id} did not complete"


def idempotency_key(scope: str, thread_id: str, tool_call_id: str, tool_name: str) -> str:
    raw = "\x1f".join((scope, thread_id, tool_call_id, tool_name))
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def args_hash(args: Any) -> str:
    raw = json.dumps(args, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def declared(tool: Any) -> bool | None:
    """``True``/``False`` from ``tool.metadata["replay_safe"]``; ``None`` when undeclared."""
    value = (getattr(tool, "metadata", None) or {}).get("replay_safe")
    return value if isinstance(value, bool) else None


def transient(exc: Exception) -> bool:
    """Worth retrying: a connection or timeout error, or an HTTP 429 or 5xx."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return isinstance(exc, (httpx.TransportError, TimeoutError))


def with_key(request: Any, key: str) -> Any:
    runtime = request.runtime
    config = dict(getattr(runtime, "config", None) or {})
    config["metadata"] = {**(config.get("metadata") or {}), KEY_ARG: key}
    return request.override(runtime=dataclasses.replace(runtime, config=config))


def _caller(runtime: Any) -> tuple[str, str] | None:
    context = getattr(runtime, "context", None)
    scope: str | None = getattr(context, "user_scope", None)
    thread = getattr(context, "thread_id", None)
    return (scope, str(thread)) if scope and thread else None


def _text(result: Any) -> str | None:
    content = getattr(result, "content", None)
    return content if isinstance(content, str) and len(content) <= MAX_RESULT_CHARS else None


class _Lru(OrderedDict[str, Any]):
    def remember(self, key: str, value: Any) -> None:
        self[key] = value
        self.move_to_end(key)
        while len(self) > CACHE_SIZE:
            self.popitem(last=False)


class ReplaySafetyMiddleware(AgentMiddleware):
    name = "ReplaySafety"

    def __init__(self, store: Any) -> None:
        super().__init__()
        self.store = store
        self._fresh = _Lru()  # keys of calls the model just made in this process (no read needed)
        self._dangling = _Lru()  # key -> what the model reads instead of deepagents' patch (or None)
        self.retry = ToolRetryMiddleware(max_retries=RETRIES, retry_on=transient, on_failure="error")

    def _records(self, tool: Any) -> bool:
        return declared(tool) is False

    # ── tool calls ──
    @override
    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        # The store is async; the sync path only passes calls through.
        return handler(request)

    @override
    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        call, tool = request.tool_call, request.tool
        who = _caller(request.runtime)
        if who is None or not call.get("id"):
            return await handler(request)
        name = call.get("name") or getattr(tool, "name", "") or "unknown"
        key = idempotency_key(*who, call["id"], name)
        request = with_key(request, key)
        if declared(tool) is True:
            inner = handler

            async def handler(req: Any) -> Any:
                return await self.retry.awrap_tool_call(req, inner)

        if not self._records(tool):
            return await handler(request)

        scope, unsafe = who[0], declared(tool) is False
        record = {"tool": name, "args": args_hash(call.get("args") or {}), "unsafe": unsafe, "status": "intent"}
        if self._fresh.pop(key, None) is None:
            early = await self._replay(request, key, scope, record, unsafe, name)
            if early is not None:
                return early
        else:
            try:
                await self.store.put(NAMESPACE, scope, key, record)
            except Exception:
                logger.exception("Replay safety: couldn't record the intent for %s", name)
                if unsafe:
                    return _message(
                        call,
                        f"`{name}` was not run: its intent couldn't be recorded, so a replay "
                        "couldn't be detected. Tell the user; they can try again shortly.",
                    )
        return await self._run(request, handler, key, scope, name, record["status"] == RESUMED)

    async def _replay(self, request: Any, key: str, scope: str, record: dict[str, Any], unsafe: bool, name: str) -> Any:
        """``None`` to run the call (after recording an intent if there was none), else the
        ``ToolMessage`` to return instead."""
        call = request.tool_call
        try:
            intent, outcome = await self._read(scope, key)
        except Exception:
            logger.exception("Replay safety: couldn't read the record for %s", name)
            if unsafe:
                return _message(
                    call,
                    f"`{name}` was not run: its record couldn't be read, so a replay "
                    "couldn't be detected. Tell the user; they can try again shortly.",
                )
            intent, outcome = None, None
        if intent is None:
            try:
                await self.store.put(NAMESPACE, scope, key, record)
            except Exception:
                logger.exception("Replay safety: couldn't record the intent for %s", name)
                if unsafe:
                    return _message(
                        call,
                        f"`{name}` was not run: its intent couldn't be recorded. Tell the user; "
                        "they can try again shortly.",
                    )
            return None
        if intent.get("args") != record["args"]:
            return _message(
                call,
                f"Idempotency conflict: `{name}` was already called with key {key} and different "
                "arguments, so this call was not run. Tell the user.",
            )
        if outcome is not None and "result" in outcome:
            return ToolMessage(
                content=outcome["result"],
                name=name,
                tool_call_id=call["id"],
                status="error" if outcome.get("status") == "error" else "success",
            )
        if outcome is not None and outcome.get("status") == "paused":
            return await self._resume(call, record, key, scope, name)
        if not unsafe:
            return None
        if outcome is not None and outcome.get("status") == RESUMED:
            return _message(
                call,
                f"`{name}` was not run again: it may already have run before the agent stopped (idempotency key {key}). "
                "Ask the user before calling it again.",
            )
        if outcome is not None and "error" not in outcome:  # it finished; only its result wasn't kept
            return _message(
                call,
                f"`{name}` already finished ({outcome.get('status')}) before the agent stopped, "
                f"but its result wasn't kept, so it was not run again (idempotency key {key}). "
                "Tell the user.",
            )
        decision = interrupt(
            {
                "action_requests": [
                    {
                        "name": name,
                        "args": call.get("args") or {},
                        "description": f"`{name}` may already have run before the agent stopped (idempotency key {key}). "
                        "Run it again?",
                    }
                ],
                "review_configs": [{"action_name": name, "allowed_decisions": ["approve", "reject"]}],
            }
        )
        decisions = decision.get("decisions") if isinstance(decision, dict) else None
        first = decisions[0] if isinstance(decisions, list) and decisions and isinstance(decisions[0], dict) else {}
        if first.get("type") == "approve":
            return await self._resume(call, record, key, scope, name)
        why = f" ({first['message']})" if first.get("message") else ""
        return _message(
            call,
            f"`{name}` was not run again: the user declined{why}. Its earlier attempt may already "
            f"have happened (idempotency key {key}); don't repeat it without asking the user.",
        )

    async def _resume(self, call: dict[str, Any], record: dict[str, Any], key: str, scope: str, name: str) -> Any:
        """Mark the call as run after an answer, before it runs. LangGraph gives a stored answer to the next
        ``interrupt`` of a replay, so a replay of such a call can't ask, and doesn't run it."""
        try:
            await self.store.put(NAMESPACE, scope, f"{key}:out", {"status": RESUMED})
        except Exception:
            logger.exception("Replay safety: couldn't record that %s runs again", name)
            return _message(
                call,
                f"`{name}` was not run: that it runs again couldn't be recorded, so a replay couldn't be detected. "
                "Tell the user; they can try again shortly.",
            )
        record["status"] = RESUMED
        return None

    async def _run(
        self, request: Any, handler: Callable[[Any], Awaitable[Any]], key: str, scope: str, name: str, resumed: bool
    ) -> Any:
        try:
            result = await handler(request)
        except GraphInterrupt, CredentialUnavailable:
            await self._outcome(scope, key, name, {"status": "paused"})
            raise
        except Exception as exc:
            await self._outcome(
                scope, key, name, {"status": RESUMED if resumed else "error", "error": type(exc).__name__}
            )
            raise
        status = "error" if getattr(result, "status", None) == "error" else "ok"
        kept = await self._keep(request, key, scope, name, _text(result))
        await self._outcome(scope, key, name, {"status": status, "kept": kept})
        return result

    # TODO(ALIFE-3556): write the result, the outcome and the intent's status in one transaction, and drop ``kept``.
    async def _keep(self, request: Any, key: str, scope: str, name: str, result: str | None) -> bool:
        """Store the call's result. True when it is stored."""
        if result is None:
            return False
        context = request.runtime.context
        doc = content(context.thread_id, getattr(context, "run_id", ""), scope, result=result)
        try:
            await self.store.put(CONTENT_NAMESPACE, scope, key, doc)
        except ValueError:
            logger.warning("Replay safety: the result of %s doesn't fit a document, not kept", name)
            return False
        except Exception:
            logger.exception("Replay safety: couldn't keep the result of %s", name)
            return False
        return True

    async def _read(self, scope: str, key: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """The call's intent and outcome. The outcome has a ``result`` when it says one was kept (an earlier
        attempt may have left another) and that can be read, or when an earlier version stored it there."""
        intent = await self.store.get(NAMESPACE, scope, key)
        outcome = await self.store.get(NAMESPACE, scope, f"{key}:out") if intent is not None else None
        if outcome and outcome.get("kept"):
            try:
                if kept := await self.store.get(CONTENT_NAMESPACE, scope, key):
                    outcome = {**outcome, "result": kept["result"]}
            except Exception:
                logger.exception("Replay safety: couldn't read a finished call's result (key %s)", key)
        return intent, outcome

    async def _outcome(self, scope: str, key: str, name: str, data: dict[str, Any]) -> None:
        try:
            await self.store.put(NAMESPACE, scope, f"{key}:out", data)
        except Exception:
            logger.exception("Replay safety: couldn't record the outcome for %s", name)
            return
        try:
            # The intent's record holds the status too, a replay decides by ``<key>:out``. None clears an old value.
            await self.store.patch(NAMESPACE, scope, key, {"error": None, "kept": None, **data})
        except Exception:
            logger.exception("Replay safety: couldn't copy the stored outcome of %s onto its intent", name)

    # ── model calls ──
    @override
    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return handler(request)

    @override
    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        who = _caller(request.runtime)
        if who is None:
            return await handler(request)
        request = await self._explain_dangling(request, who)
        response = await handler(request)
        messages = getattr(response, "result", None) or ([response] if isinstance(response, AIMessage) else [])
        for message in messages:
            for call in getattr(message, "tool_calls", None) or []:
                if call.get("id"):
                    self._fresh.remember(idempotency_key(*who, call["id"], call.get("name") or "unknown"), True)
        return response

    async def _explain_dangling(self, request: Any, who: tuple[str, str]) -> Any:
        messages, changed = list(request.messages), False
        for index, message in enumerate(messages):
            if (
                not isinstance(message, ToolMessage)
                or message.status != "error"
                or not isinstance(message.content, str)
            ):
                continue
            name = message.name or "unknown"
            if not message.content.startswith(DANGLING.format(name=name, id=message.tool_call_id)):
                continue
            key = idempotency_key(*who, message.tool_call_id, name)
            if key not in self._dangling:
                self._dangling.remember(key, await self._dangling_text(who[0], key, name))
            if (text := self._dangling[key]) is not None:
                messages[index] = message.model_copy(update={"content": text})
                changed = True
        return request.override(messages=messages) if changed else request

    async def _dangling_text(self, scope: str, key: str, name: str) -> str | None:
        try:
            intent, outcome = await self._read(scope, key)
        except Exception:
            logger.exception("Replay safety: couldn't read the record for %s", name)
            return None
        if intent is None or (outcome is not None and outcome.get("status") == "paused"):
            return None  # never started, or paused before its effect: deepagents' text is right
        if outcome is not None and "result" in outcome:
            return f"(Recorded result of the interrupted call.) {outcome['result']}"
        if outcome is not None and "error" not in outcome and outcome.get("status") != RESUMED:
            return (
                f"Tool call {name} finished ({outcome.get('status')}) before the agent stopped, but its result "
                f"wasn't kept (idempotency key {key})."
            )
        text = (
            f"Tool call {name} started but the agent stopped before its outcome was recorded, so it may or may "
            f"not have taken effect (idempotency key {key})."
        )
        if intent.get("unsafe"):
            text += " It is not safe to repeat: ask the user before calling it again."
        return text


def _message(call: dict[str, Any], text: str) -> ToolMessage:
    return ToolMessage(content=text, name=call.get("name"), tool_call_id=call["id"], status="error")
