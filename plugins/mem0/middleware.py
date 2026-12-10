"""``Mem0Middleware``: long-term memory recall before the model, extraction after the run.

- Recall (``abefore_agent``): once per turn, searches mem0 with the latest user message
  (``filters={user_id, agent_id}``, the caller's user scope and the configured agent id),
  under ``recall_timeout``, and records the formatted block in graph state
  (``mem0_recall``: the block, the user scope and the user message's key; private, so it is in
  no input/output schema or AG-UI state). The checkpoint carries it, so a resume or replay of
  the turn, on any replica, reuses the exact recall instead of searching again (CTX-2). A
  failure or timeout is logged, records nothing and means no memories for that run; a retry of
  the turn (a new run, e.g. after RUN_ERROR) searches again. ``before_agent`` doesn't run on a
  resume from an interrupt, so a resumed turn keeps its recall. A recall with memories also
  goes to the live stream as a ``CUSTOM`` event, ``MEMORY_RECALL_EVENT``, so the UI can show
  them under the user message: ``{"messageId": <user message id>, "memories": [str, ...]}``.
- ``awrap_model_call`` appends the recorded block to the system message of each model request
  whose latest user message (and user scope) matches it; it never searches. The block reaches
  the model but never the messages or the saved thread history. Cost: the ``before_agent`` node
  is one graph step, so one checkpoint (2 Memory Service appends) per turn.
- Extraction (``aafter_agent``): schedules ``add(turn, user_id, agent_id)`` on the
  ``BackgroundScheduler`` and returns at once, so a slow or failing mem0 never delays
  RUN_FINISHED or fails the run. ``turn`` is this turn's user message(s) and final answer
  (``recall.turn_messages``). A run that ends in an interrupt reaches no ``after_agent``, so
  a turn paused for approval is extracted once, after it resumes and completes. A final
  answer the guardrails plugin wrote as a block (``response_metadata["guardrails"]``) is not
  extracted: with mem0 listed before guardrails, guardrails' ``aafter_agent`` runs first, and
  a prompt-stage block jumps straight to the first ``after_agent`` node.

Root graph only: both hooks do nothing inside a subgraph (a ``checkpoint_ns`` with more than
one level), so a forked subagent, which inherits the main middleware, neither recalls nor
extracts. The general-purpose and declarative subagents never get this middleware.

``holder.gateway`` (set by the plugin's lifespan) is read on every call; while it is
``None`` the middleware does nothing. Mechanics: imports nothing from
``backend.*``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, NotRequired, override

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import AgentState, PrivateStateAttr
from langchain_core.callbacks import adispatch_custom_event
from langgraph.config import get_config
from opentelemetry import trace

from .recall import blocked, final_answer, format_block, latest_user, message_key, query_text, turn_messages, with_block
from .scheduler import BackgroundScheduler, current_parent, describe_error

logger = logging.getLogger(__name__)
_tracer = trace.get_tracer("agent-app.mem0")

CACHE_SIZE = 1024
MEMORY_RECALL_EVENT = "memory_recall"


class Mem0State(AgentState):
    # {"user": scope, "key": message_key(user message), "block": str | None}; overwritten each turn.
    mem0_recall: NotRequired[Annotated[dict[str, Any] | None, PrivateStateAttr]]


def in_subgraph() -> bool:
    try:
        namespace = (get_config().get("configurable") or {}).get("checkpoint_ns") or ""
    except RuntimeError:  # outside a runnable context (unit tests calling the hook directly)
        return False
    return "|" in namespace


class Mem0Middleware(AgentMiddleware):
    name = "Mem0"
    state_schema = Mem0State

    def __init__(
        self,
        holder: Any,
        scheduler: BackgroundScheduler,
        *,
        agent_id: str,
        top_k: int = 5,
        max_chars: int = 2000,
        threshold: float | None = None,
        rerank: bool = False,
        recall_timeout: float = 1.0,
        cache_size: int = CACHE_SIZE,
    ) -> None:
        super().__init__()
        self.holder = holder
        self.scheduler = scheduler
        self.agent_id = agent_id
        self.top_k = top_k
        self.max_chars = max_chars
        self.threshold = threshold
        self.rerank = rerank
        self.recall_timeout = recall_timeout
        self.cache_size = cache_size
        self._extracted: OrderedDict[str, None] = OrderedDict()

    def _key(self, runtime: Any, messages: list[Any]) -> tuple[dict[str, str] | None, Any]:
        scope = getattr(getattr(runtime, "context", None), "user_scope", None)
        user = latest_user(messages)
        if scope is None or user is None:
            return None, user
        return {"user": scope, "key": message_key(user)}, user

    async def _search(self, scope: str, user: Any) -> tuple[str | None, bool]:
        """The formatted block (None: no memories) and whether the search succeeded."""
        gateway = self.holder.gateway
        if gateway is None or self.top_k <= 0 or not (query := query_text(user)):  # top_k 0: no recall
            return None, True
        started = time.monotonic()
        with _tracer.start_as_current_span("mem0.search") as span:
            try:
                hits = await asyncio.wait_for(
                    gateway.search(
                        query,
                        user_id=scope,
                        agent_id=self.agent_id,
                        top_k=self.top_k,
                        threshold=self.threshold,
                        rerank=self.rerank,
                    ),
                    self.recall_timeout,
                )
                outcome = "ok"
            except TimeoutError:
                hits, outcome = [], "timeout"
                logger.warning("mem0 recall timed out after %.2fs; continuing without memories", self.recall_timeout)
            except Exception as exc:  # noqa: BLE001 - recall is best effort
                hits, outcome = [], "error"
                logger.warning("mem0 recall failed (%s); continuing without memories", describe_error(exc))
            recall_ms = round((time.monotonic() - started) * 1000, 1)
            span.set_attributes({"mem0.recall_ms": recall_ms, "mem0.hits": len(hits), "mem0.outcome": outcome})
        scores = [hit.get("score") for hit in hits]
        logger.info("mem0 recall: %s, %d hit(s), scores %s, %.1f ms", outcome, len(hits), scores, recall_ms)
        return format_block(hits, self.top_k, self.max_chars), outcome == "ok"

    @override
    async def abefore_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if in_subgraph() or self.holder.gateway is None:
            return None
        key, user = self._key(runtime, state["messages"])
        if key is None:
            return None
        recorded = state.get("mem0_recall") or {}
        if {k: recorded.get(k) for k in key} == key:
            return None  # this turn's recall is already recorded (a re-run of the same turn)
        block, ok = await self._search(key["user"], user)
        if not ok:  # record nothing: a retry of the turn must search again
            return None
        if block:
            memories = [line.removeprefix("- ") for line in block.splitlines()[1:]]
            with contextlib.suppress(Exception):  # outside a run (unit tests) there is no stream
                await adispatch_custom_event(MEMORY_RECALL_EVENT, {"messageId": key["key"], "memories": memories})
        return {"mem0_recall": {**key, "block": block}}

    @override
    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        if not in_subgraph() and self.holder.gateway is not None:
            key, _ = self._key(request.runtime, request.state["messages"])
            recorded = request.state.get("mem0_recall") or {}
            if key is not None and {k: recorded.get(k) for k in key} == key and (block := recorded.get("block")):
                request = request.override(system_message=with_block(request.system_message, block))
        return await handler(request)

    @override
    async def aafter_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if in_subgraph():
            return None
        messages = state["messages"]
        key, _ = self._key(runtime, messages)
        answer = final_answer(messages)
        if (gateway := self.holder.gateway) is None or key is None or answer is None or blocked(answer):
            return None
        answer_key = message_key(answer)
        if answer_key in self._extracted or not (turn := turn_messages(messages)):
            return None
        self._extracted[answer_key] = None
        while len(self._extracted) > self.cache_size:
            self._extracted.popitem(last=False)
        user_id, agent_id = key["user"], self.agent_id
        self.scheduler.schedule(
            lambda: gateway.add(turn, user_id=user_id, agent_id=agent_id),
            "mem0.add",
            parent=current_parent(),
            attributes={"mem0.messages": len(turn)},
        )
        return None
