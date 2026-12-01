"""``RunLimitsMiddleware``: counts a run's spend in graph state and stops the run at a ceiling.

- **A run** starts with a new user message (``abefore_agent``, which resets the counters) and
  lasts until the final answer, across any number of pauses for a human. A resume doesn't run
  ``before_agent``, so the counters carry on.
- **State** (``run_limits``, private: in no input or output schema, so neither a client nor the
  AG-UI state sees it) is checkpointed, so a resumed run, on any replica, continues with what it
  has left (BUD-4). Its reducer replaces the value when an update carries ``run`` (a new run)
  and otherwise adds the update's counters, so several deltas in one step all count.
- **Counting** (``awrap_model_call``): each model response adds 1 model call, its
  ``usage_metadata.total_tokens`` and the number of tool calls it asks for.
- **Wall-clock** (``active_s``) is the time between boundaries (``before_agent``,
  ``before_model``, the end of each model call) within one invocation of the graph. Each
  invocation's last boundary is kept in memory, keyed by the run's ``RunContext.credentials``
  (one per invocation), so the first boundary after a resume starts a new segment and time
  parked for a human never counts. Nothing cancels a call in flight; ``LLM_STREAM_TIMEOUT`` and tool
  timeouts bound a single call.
- **Stopping** (``abefore_model``): when a counter has reached its ceiling, the model is
  skipped (``jump_to: end``) and the run ends with an ordinary AIMessage that names the limit
  and carries ``response_metadata["run_limits"]``, so every transport and the saved history
  show it and the run ends with RUN_FINISHED.

- **Subagents** (``awrap_tool_call`` on ``task``): plugin middleware never runs inside a
  declarative or general-purpose subagent, so while a ``task`` call runs, a ContextVar holds a
  ``SubagentUsage`` callback handler (``register_configure_hook``) that every model run started
  inside the subagent picks up, at any depth, ``CompiledSubAgent`` graphs and summarization's
  own model calls included. It counts the same way as the main agent and checks the ceilings
  before each model call, against the run's counters when the ``task`` call started plus the
  subagent's own spend. Past one, it raises, which aborts the subagent; the wrapper turns that
  into an error result for the ``task`` call, and the main agent stops at its next boundary.
  The subagent's spend reaches state with the ``task`` result, as a delta (parallel ``task``
  calls each add their own). Not seen: a remote A2A agent's own spend; live, a parallel
  sibling's spend (the siblings are summed once they return); and spend inside a subagent
  before it pauses for a human (the delta is lost with the interrupt).
- **Fan-out** (``awrap_tool_call`` on ``task``, DEL-5): only the first ``parallel_subagents``
  ``task`` calls of one model turn run; the rest get an error result asking the model to run
  them once these finish. A refused call runs nothing and doesn't stop the run.
- **Interrupts** (``abefore_model``, HIT-5): a model call that is the first boundary of an
  invocation (no ``before_agent`` ran) follows a resume, so it adds 1 to ``interrupts``; at the
  cap the run stops there, as at any ceiling. A wrapper can't refuse an interrupt before it is
  raised (HITL raises from ``after_model``), so the cap is "at most N pauses, then stop", and the
  tools approved in the last pause still run.
- **Depth** (``SubagentUsage``, DEL-5 and GOV-3): one level of delegation. deepagents already
  gives declarative and general-purpose subagents no ``task`` tool, and forks refuse to recurse;
  this covers a subagent that brings its own ``SubAgentMiddleware``. A model call that starts
  while a ``task`` tool runs inside the subagent aborts the subagent, whose ``task`` call gets an
  error result; the run carries on. A fork's refused ``task`` call starts no model, so it passes.

Root graph only: a forked subagent inherits the main agent's middleware, and all hooks do
nothing inside a subgraph (a ``checkpoint_ns`` with more than one level); the ``task``
handler counts a fork's spend.

Mechanics: imports nothing from ``backend.*`` but the plugin's ``Limits``.
"""

from __future__ import annotations

import logging
import time
import uuid
import weakref
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import replace
from typing import Annotated, Any, NotRequired, override

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain.agents.middleware.types import AgentState, ExtendedModelResponse, ModelResponse, PrivateStateAttr
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import LLMResult
from langchain_core.tracers.context import register_configure_hook
from langgraph.config import get_config
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command

from . import Limits

logger = logging.getLogger(__name__)

COUNTERS = ("tokens", "model_calls", "tool_calls", "active_s", "interrupts")
LABELS = {
    "tokens": "token",
    "model_calls": "model-call",
    "tool_calls": "tool-call",
    "minutes": "time",
    "interrupts": "interrupt",
}


def merge(current: dict[str, Any] | None, update: dict[str, Any] | None) -> dict[str, Any] | None:
    """The ``run_limits`` reducer: a value with ``run`` starts a new run, anything else adds."""
    if update is None:
        return current
    if "run" in update or current is None:
        return {"run": update.get("run", ""), **{k: update.get(k, 0) for k in COUNTERS}}
    return {**current, **{k: current.get(k, 0) + update[k] for k in COUNTERS if k in update}}


class RunLimitsState(AgentState):
    # {"run": id, "tokens", "model_calls", "tool_calls", "active_s", "interrupts"}; the reducer must come last.
    run_limits: NotRequired[Annotated[dict[str, Any] | None, PrivateStateAttr, merge]]


def in_subgraph() -> bool:
    try:
        namespace = (get_config().get("configurable") or {}).get("checkpoint_ns") or ""
    except RuntimeError:  # outside a runnable context (unit tests calling the hook directly)
        return False
    return "|" in namespace


def reached(limits: Limits, counters: dict[str, Any]) -> tuple[str, float, float] | None:
    """The first ceiling ``counters`` has reached, as ``(limit, used, max)``."""
    for key in ("tokens", "model_calls", "tool_calls", "interrupts"):
        used: float = counters.get(key, 0)
        ceiling: float = getattr(limits, key)
        if used >= ceiling:
            return key, used, ceiling
    minutes = counters.get("active_s", 0) / 60
    if minutes >= limits.minutes:
        return "minutes", round(minutes, 1), limits.minutes
    return None


def shown(limit: str, maximum: float) -> str:
    return (
        f"its {LABELS[limit]} limit ({maximum:g} minutes)"
        if limit == "minutes"
        else f"its {LABELS[limit]} limit ({maximum:,})"
    )


def stopped_reply(limit: str, used: float, maximum: float) -> AIMessage:
    return AIMessage(
        content=f"Stopped: this run reached {shown(limit, maximum)}. Say *continue* to carry on.",
        response_metadata={"run_limits": {"limit": limit, "used": used, "max": maximum}},
    )


def usage(messages: list[Any]) -> dict[str, int]:
    """What one model response adds: 1 model call, its tokens and the tool calls it asks for."""
    delta = {"model_calls": 1, "tokens": 0, "tool_calls": 0}
    for message in messages:
        if isinstance(message, AIMessage):
            if message.usage_metadata:
                delta["tokens"] += message.usage_metadata.get("total_tokens", 0)
            delta["tool_calls"] += len(message.tool_calls)
    return delta


class RunLimitReached(Exception):
    """Raised inside a subagent to abort it at a ceiling."""


class SubagentUsage(AsyncCallbackHandler):
    """Counts the model calls of one ``task`` call's subagent, and aborts it at a ceiling."""

    raise_error = True
    run_inline = True

    def __init__(self, limits: Limits, base: dict[str, Any], call_id: str) -> None:
        self.limits = limits
        self.call_id = call_id  # the main agent's task call, whose own tool run this handler also sees
        self.base = base  # the run's counters when the task call started
        self.started = time.monotonic()
        self.delta = {"model_calls": 0, "tokens": 0, "tool_calls": 0}
        self.stopped: tuple[str, float, float] | None = None
        self.nested: set[Any] = set()  # run ids of task tools running inside the subagent
        self.too_deep = False

    def _check(self) -> None:
        if self.nested:
            self.too_deep = True
            raise RunLimitReached("depth")
        counters = {k: self.base.get(k, 0) + self.delta.get(k, 0) for k in self.delta}
        counters["active_s"] = self.base.get("active_s", 0) + time.monotonic() - self.started
        self.stopped = reached(self.limits, counters)
        if self.stopped is not None:
            raise RunLimitReached(self.stopped[0])

    @override
    async def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
        self._check()

    @override
    async def on_llm_start(self, serialized: Any, prompts: Any, **kwargs: Any) -> None:
        self._check()

    @override
    async def on_tool_start(self, serialized: Any, input_str: str, *, run_id: Any, **kwargs: Any) -> None:
        if (serialized or {}).get("name") == "task" and kwargs.get("tool_call_id") != self.call_id:
            self.nested.add(run_id)

    @override
    async def on_tool_end(self, output: Any, *, run_id: Any, **kwargs: Any) -> None:
        self.nested.discard(run_id)

    @override
    async def on_tool_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        self.nested.discard(run_id)

    @override
    async def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        messages = [getattr(g, "message", None) for gs in response.generations for g in gs[:1]]
        for key, value in usage(messages).items():
            self.delta[key] += value


_subagent_usage: ContextVar[SubagentUsage | None] = ContextVar("run_limits_subagent_usage", default=None)
register_configure_hook(_subagent_usage, inheritable=True)


class RunLimitsMiddleware(AgentMiddleware):
    name = "RunLimits"
    state_schema = RunLimitsState

    def __init__(self, limits: Limits, runs_stopped: Any = None) -> None:
        """``runs_stopped``: the app's ``agent.runs.stopped`` counter, or ``None`` to not count."""
        super().__init__()
        self.limits = limits
        self.runs_stopped = runs_stopped
        # Per invocation (RunContext.credentials): the monotonic time of its last boundary.
        self._last: weakref.WeakKeyDictionary[Any, float] = weakref.WeakKeyDictionary()

    @staticmethod
    def _invocation(runtime: Any) -> Any:
        return getattr(getattr(runtime, "context", None), "credentials", None)

    def _resumed(self, runtime: Any) -> bool:
        """No boundary yet in this invocation: it didn't start with ``before_agent``, so it is a
        resume after a pause for a human (HIT-5). Read before this boundary is marked."""
        key = self._invocation(runtime)
        return key is not None and key not in self._last

    def _elapsed(self, runtime: Any, *, mark: bool = True) -> float:
        """Seconds since this invocation's last boundary (0 at its first), and mark a boundary."""
        key = self._invocation(runtime)
        if key is None:
            return 0.0
        now = time.monotonic()
        last = self._last.get(key)
        if mark:
            self._last[key] = now
        return 0.0 if last is None else now - last

    @override
    async def abefore_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if in_subgraph():
            return None
        self._elapsed(runtime)  # the run's first boundary
        # Zeroed in full: LangGraph stores a first write to an empty channel without the reducer.
        return {"run_limits": merge(None, {"run": uuid.uuid4().hex})}

    @hook_config(can_jump_to=["end"])
    @override
    async def abefore_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if in_subgraph():
            return None
        resumed = self._resumed(runtime)
        delta: dict[str, Any] = {"active_s": self._elapsed(runtime)}
        if resumed:
            delta["interrupts"] = 1
        counters = merge(state.get("run_limits"), delta) or {}
        hit = reached(self.limits, counters)
        if hit is None:
            return {"run_limits": delta}
        limit, used, maximum = hit
        logger.warning("Run limits: stopping the run at its %s limit (%s of %s)", limit, used, maximum)
        # Counted here only: a subagent stopped at a run limit stops the main agent here too.
        if self.runs_stopped is not None:
            self.runs_stopped.add(1, {"reason": "run_limit", "limit": limit})
        return {"run_limits": delta, "messages": [stopped_reply(limit, used, maximum)], "jump_to": "end"}

    @override
    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        if in_subgraph():
            return await handler(request)
        response = await handler(request)
        messages = response.result if isinstance(response, ModelResponse) else [response]
        delta: dict[str, Any] = {**usage(messages), "active_s": self._elapsed(request.runtime)}
        if isinstance(response, AIMessage):
            response = ModelResponse(result=[response])
        return ExtendedModelResponse(model_response=response, command=Command(update={"run_limits": delta}))

    @override
    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        if request.tool_call["name"] != "task" or in_subgraph():
            return await handler(request)
        state = request.state if isinstance(request.state, dict) else {}
        refused = self._past_fan_out(state, request.tool_call["id"])
        if refused is not None:
            return refused
        base = merge(state.get("run_limits"), {"active_s": self._elapsed(request.runtime, mark=False)}) or {}
        counter = SubagentUsage(self.limits, base, request.tool_call["id"])
        token = _subagent_usage.set(counter)
        try:
            result = await handler(request)
        except GraphBubbleUp:
            raise
        except Exception:
            if counter.stopped is None and not counter.too_deep:
                raise
            if counter.stopped is None:
                logger.warning("Run limits: stopping a subagent that tried to delegate (depth limit 1)")
                result = ToolMessage(
                    "Subagent stopped: it tried to delegate to another subagent, and this run allows one "
                    "level of delegation. Do the task without nested delegation.",
                    tool_call_id=request.tool_call["id"],
                    name="task",
                    status="error",
                )
                return with_delta(result, counter.delta)
            result = None
        finally:
            _subagent_usage.reset(token)
        if counter.stopped is not None:
            limit, used, maximum = counter.stopped
            logger.warning("Run limits: stopping a subagent at the run's %s limit (%s of %s)", limit, used, maximum)
            result = ToolMessage(
                f"Subagent stopped: this run reached {shown(limit, maximum)}.",
                tool_call_id=request.tool_call["id"],
                name="task",
                status="error",
            )
        return with_delta(result, counter.delta)

    def _past_fan_out(self, state: dict[str, Any], call_id: str) -> ToolMessage | None:
        """A refusal for ``call_id`` if it is past the first ``parallel_subagents`` task calls of its turn."""
        turn = next(
            (
                m
                for m in reversed(state.get("messages") or [])
                if isinstance(m, AIMessage) and any(c.get("id") == call_id for c in m.tool_calls)
            ),
            None,
        )
        tasks = [c["id"] for c in (turn.tool_calls if turn is not None else []) if c["name"] == "task"]
        limit = self.limits.parallel_subagents
        if call_id not in tasks or tasks.index(call_id) < limit:
            return None
        logger.warning("Run limits: refusing a task call past the fan-out limit (%s of %s)", len(tasks), limit)
        return ToolMessage(
            f"Not run: this run allows {limit} subagents per turn (its fan-out limit). "
            "Run this one in a later turn, after the others finish.",
            tool_call_id=call_id,
            name="task",
            status="error",
        )


def with_delta(result: Any, delta: dict[str, int]) -> Any:
    """``result`` (a ToolMessage or Command) that also adds ``delta`` to ``run_limits``."""
    if not any(delta.values()):
        return result
    if isinstance(result, ToolMessage):
        return Command(update={"messages": [result], "run_limits": delta})
    if isinstance(result, Command) and isinstance(result.update, dict):
        return replace(result, update={**result.update, "run_limits": delta})
    logger.warning("Run limits: a task result of type %s can't carry the subagent's spend", type(result).__name__)
    return result
