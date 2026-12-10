"""The graph served over AG-UI by ``ag-ui-langgraph``, with the app's extension seams."""

from __future__ import annotations

import logging
from typing import Any, Self, override

from ag_ui.core import Interrupt as AGUIInterrupt
from ag_ui_langgraph import LangGraphAgent
from ag_ui_langgraph.interrupts import lg_interrupt_to_agui
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables.config import merge_configs
from langgraph.types import Command

from .context import RunContext
from .interrupts import InterruptHandler

logger = logging.getLogger(__name__)

# The base class fills each run's config with ``ensure_config``, which writes LangGraph's default
# recursion_limit (25) and so overrides the graph's own (deepagents sets 9,999). Every plugin
# hook is a graph step, so 25 runs out after a few tool calls. run_limits is the real ceiling.
RECURSION_LIMIT = 9_999


class AgentAdapter(LangGraphAgent):
    """``LangGraphAgent`` that maps interrupts through ``InterruptHandler``s, passes a
    ``RunContext`` to the graph as its runtime context and adds per-run callbacks (tracing)
    to the run's config.

    One instance is built at startup; ``for_run`` clones it per run, as
    ``add_langgraph_fastapi_endpoint`` does per request.
    """

    def __init__(self, *args: Any, interrupt_handlers: list[InterruptHandler] | None = None, **kwargs: Any) -> None:
        kwargs["config"] = {"recursion_limit": RECURSION_LIMIT, **(kwargs.get("config") or {})}
        super().__init__(*args, **kwargs)
        self.interrupt_handlers = list(interrupt_handlers or [])
        self.run_context: RunContext | None = None
        self.run_callbacks: list[BaseCallbackHandler] = []
        self._schema_keys: dict[str, Any] = {}  # shared with clones

    @override
    def clone(self) -> Self:
        clone = super().clone()
        clone.interrupt_handlers = self.interrupt_handlers
        clone.run_context = self.run_context
        clone.run_callbacks = self.run_callbacks
        clone._schema_keys = self._schema_keys
        return clone

    @override
    def get_schema_keys(self, config):
        # The base class regenerates the graph's input/output/config/context JSON schemas
        # with pydantic on every run (~11 ms of CPU); they never change for a built graph.
        if "keys" not in self._schema_keys:
            self._schema_keys["keys"] = super().get_schema_keys(config)
        return self._schema_keys["keys"]

    def for_run(self, context: RunContext, callbacks: list[BaseCallbackHandler] | None = None) -> AgentAdapter:
        clone = self.clone()
        clone.run_context = context
        clone.run_callbacks = list(callbacks or [])
        return clone

    @override
    def get_stream_kwargs(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        stream_kwargs = super().get_stream_kwargs(*args, **kwargs)
        if self.run_context is not None:
            # The plugin builds context from config["configurable"] (thread_id etc.); the graph
            # gets the typed RunContext instead (its context_schema).
            stream_kwargs["context"] = self.run_context
        if self.run_callbacks:
            # Both astream_events call sites (a new or resumed run, a regenerate) come through
            # here. Callbacks already in the config are kept.
            stream_kwargs["config"] = merge_configs(stream_kwargs.get("config"), {"callbacks": self.run_callbacks})
        return stream_kwargs

    @override
    def langgraph_default_merge_state(self, state, messages, input):
        # A tool call is answered once, and only a call the conversation made gets an answer.
        # - Tool results stream before LangGraph assigns the ToolMessage its id, so the
        #   client may hold one under the tool call id (assistant-ui keeps that copy after a
        #   resumed run). The merge matches by message id and would append it again, after
        #   the final answer: drop echoed results for calls the checkpoint already answered.
        # - assistant-ui exports an attributed subagent's tool calls folded into the parent
        #   assistant message, with their results and no subagent_run_id. The parent is
        #   already in the checkpoint (skipped by id), so only the results would be appended,
        #   answering calls the main agent never made: drop results with no matching call
        #   in the checkpoint or in a new inbound assistant message.
        # Providers reject both.
        existing = state.get("messages", [])
        known = {m.id for m in existing}
        answered = {m.tool_call_id for m in existing if isinstance(m, ToolMessage)}
        calls = {
            c["id"]
            for m in [*existing, *(m for m in messages if m.id not in known)]
            if isinstance(m, AIMessage)
            for c in m.tool_calls
        }
        messages = [
            m
            for m in messages
            if not (isinstance(m, ToolMessage) and (m.tool_call_id in answered or m.tool_call_id not in calls))
        ]
        return super().langgraph_default_merge_state(state, messages, input)

    def _handler_for(self, value: Any) -> InterruptHandler | None:
        return next((h for h in self.interrupt_handlers if h.matches(value)), None)

    @override
    def _interrupts_to_agui(self, lg_interrupts) -> list[AGUIInterrupt]:
        mapped: list[AGUIInterrupt] = []
        for lg in lg_interrupts:
            handler = self._handler_for(lg.value)
            mapped += handler.to_agui(lg) if handler else [lg_interrupt_to_agui(lg)]
        return mapped

    @override
    def _build_command_from_agui_resume(self, entries, *, open_interrupts=None) -> Command[Any]:
        answers = {e.interrupt_id: e for e in entries}
        by_handler = {h.reason: h for h in self.interrupt_handlers}
        grouped: dict[str, list[AGUIInterrupt]] = {}
        resume: dict[str, Any] = {}
        for interrupt in open_interrupts or []:
            if interrupt.reason in by_handler:
                grouped.setdefault(interrupt.reason, []).append(interrupt)
                continue
            # Default mapping: the AG-UI id is the LangGraph id, the payload is the answer.
            entry = answers.get(interrupt.id)
            if entry is not None:
                resume[interrupt.id] = entry.payload if entry.status == "resolved" else {"cancelled": True}
        for reason, interrupts in grouped.items():
            resume.update(by_handler[reason].to_resume(interrupts, answers))
        if not resume:
            return super()._build_command_from_agui_resume(entries, open_interrupts=open_interrupts)
        logger.info("Resuming interrupts %s", sorted(resume))
        # Keyed by LangGraph interrupt id, so several pending interrupts resume together.
        return Command(resume=resume)
