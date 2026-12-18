"""``GuardrailsMiddleware``: runs the dome's prompt guards before a run and its response
guards after it, by rewriting graph state.

- Prompt stage (``abefore_agent``, once per run): on every user message this request added
  (after the newest model reply) not yet evaluated (``unguarded_users``), not just the newest,
  since one request can add several (or end in a client-supplied assistant message); never on
  answered history or the HumanMessages deepagents adds itself. Each is evaluated and marked,
  ``pass`` included, so a resume after an approval (no new user message) runs no prompt
  guards. If any is blocked the model is skipped (``jump_to: end``), each blocked message is
  rewritten (same id) to ``BLOCKED_PROMPT`` so its text never reaches the model on a later
  turn (nor the checkpoint or the saved history), and the first block's message is appended
  as an ordinary AIMessage, so the run ends with RUN_FINISHED and the UI shows a normal
  assistant reply.
  On ``replace`` the message is rewritten (same id) before the model sees it.
- Response stage (``aafter_agent``, once per run): on the final AIMessage (no tool calls).
  ``block``/``replace`` swaps it, by id, for the intervention or replacement text, so the
  checkpoint, the closing MESSAGES_SNAPSHOT and the saved thread history all carry the
  moderated text. ``filters.HoldBack`` keeps the answer from streaming past what the guards have seen.
- Unavailable (no verdict after the moderator's retries), per the YAML's ``timeout_action``
  (``Moderator.block_unavailable``): ``block`` ends the run, an unchecked user message is
  withheld (``UNCHECKED_PROMPT``) and the reply says why; an unchecked answer is swapped for
  ``UNCHECKED_ANSWER``. ``score`` lets it through. Either way the message is marked
  ``unavailable``, never ``pass`` or ``block``. A real block at the prompt stage wins over an
  unavailable one (the run ends either way).
- Each stage's guard metrics go out as a ``CUSTOM`` AG-UI event, ``MODERATIONS_EVENT``.
- Metrics, one row per request: the prompt stage holds its verdicts per thread
  (``Moderator.hold_metrics``); the response stage, or a prompt stage that ends the run,
  releases them (``Moderator.release_metrics``). Each tool result is its own row.

- Tool stage (``awrap_tool_call``, only with a ``tool_moderator``, i.e. ``guardrails.tool_moderation``):
  on each ``ToolMessage`` a tool returns, before the model sees it. ``block`` withholds
  it (``TOOL_WITHHELD``, ``status="error"``, same ``tool_call_id``), ``replace`` swaps its text,
  ``pass`` marks it. ``unavailable`` withholds it (``TOOL_UNCHECKED``) unless the tool config's
  ``timeout_action`` is ``score``.
  A ``Command`` result is checked through the ToolMessages in its ``messages`` update (how
  deepagents' ``task`` tool returns a subagent's answer); other ``Command`` results, results
  with no text (images) and interrupts raised inside pass through. Runs in forked subagents
  too; a general-purpose subagent's own tool results are not checked, but its answer is. Parallel tool calls are evaluated concurrently (ToolNode gathers them).

A jump to ``end`` from ``before_agent`` lands on the first ``after_agent`` node, so this
middleware's own ``aafter_agent`` sees the prompt-block reply; every message it writes carries
``response_metadata["guardrails"]``, and the response stage skips those.

Prompt and response stages, root graph only: a forked subagent inherits the main agent's middleware, and its task text
and answer are not the run's prompt and response, so both hooks do nothing inside a subgraph
(a ``checkpoint_ns`` with more than one level). The general-purpose and declarative subagents
never get this middleware (its name fills no deepagents slot).

Async only, like every graph run here. Mechanics: imports nothing from
``backend.*``.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from typing import Any, override

from datarobot_opentelemetry.semconv.traces import SpanAttributes
from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.callbacks import adispatch_custom_event
from langchain_core.messages import ToolMessage
from langgraph.config import get_config
from langgraph.types import Command

from .moderation import (
    BLOCKED_PROMPT,
    UNCHECKED_PROMPT,
    Verdict,
    blocked_reply,
    final_answer,
    is_moderated,
    last_user_text,
    marked,
    rewritten,
    unguarded_users,
)

logger = logging.getLogger(__name__)

MODERATIONS_EVENT = "datarobot_moderations"
UNAVAILABLE_REPLY = "Moderation is unavailable, so your request was not run. Please try again later."
UNCHECKED_ANSWER = "The response was withheld because moderation was unavailable. Please try again later."
TOOL_WITHHELD = "[Tool output withheld by a guardrail: {}]"
TOOL_UNCHECKED = "[Tool output withheld: moderation was unavailable.]"


def thread_key() -> str | None:
    """The run's thread id, the key prompt metrics wait under."""
    try:
        key = (get_config().get("configurable") or {}).get("thread_id")
    except RuntimeError:  # outside a runnable context (unit tests calling the hook directly)
        return None
    return None if key is None else str(key)


def in_subgraph() -> bool:
    try:
        namespace = (get_config().get("configurable") or {}).get("checkpoint_ns") or ""
    except RuntimeError:  # outside a runnable context (unit tests calling the hook directly)
        return False
    return "|" in namespace


async def report(verdicts: list[Verdict]) -> None:
    if metrics := {k: v for verdict in verdicts for k, v in verdict.metrics.items()}:
        try:
            await adispatch_custom_event(MODERATIONS_EVENT, metrics)
        except RuntimeError:  # outside a runnable context (unit tests calling the hook directly)
            pass


class GuardrailsMiddleware(AgentMiddleware):
    name = "Guardrails"

    def __init__(self, moderator: Any, tool_moderator: Any = None) -> None:
        super().__init__()
        self.moderator = moderator
        self.tool_moderator = tool_moderator

    @hook_config(can_jump_to=["end"])
    @override
    async def abefore_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if self.moderator is None or in_subgraph() or not (users := unguarded_users(state["messages"])):
            return None
        verdicts: list[Verdict] = list(await asyncio.gather(*(self.moderator.prompt(user.text) for user in users)))
        await report(verdicts)
        actions = {v.action for v in verdicts}
        allow = not self.moderator.block_unavailable
        updates = []
        for user, verdict in zip(users, verdicts, strict=True):
            if verdict.action == "block":
                updates.append(marked(user, "prompt", "block", BLOCKED_PROMPT))
            elif verdict.action == "replace":
                updates.append(marked(user, "prompt", "replace", verdict.text or ""))
            elif verdict.action == "unavailable":
                updates.append(marked(user, "prompt", "unavailable", None if allow else UNCHECKED_PROMPT))
            else:
                updates.append(marked(user, "prompt", "pass"))
        blocks = [v for v in verdicts if v.action == "block"]
        ends = bool(blocks) or ("unavailable" in actions and not allow)
        self.moderator.hold_metrics(key := thread_key(), verdicts)
        if ends:  # no response stage
            self.moderator.release_metrics(key)
        if blocks:
            return {"messages": [*updates, blocked_reply(blocks[0].text or "", "prompt")], "jump_to": "end"}
        if ends:
            return {"messages": [*updates, blocked_reply(UNAVAILABLE_REPLY, "prompt", "unavailable")], "jump_to": "end"}
        return {"messages": updates}

    @override
    async def aafter_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        messages = state["messages"]
        if self.moderator is None or in_subgraph():
            return None
        if (answer := final_answer(messages)) is None:
            self.moderator.release_metrics(thread_key())
            return None
        verdict = await self.moderator.response(answer.text, prompt=last_user_text(messages))
        self.moderator.release_metrics(thread_key(), verdict)
        await report([verdict])
        if verdict.action in ("block", "replace"):
            return {"messages": [rewritten(answer, verdict.text or "", "response", verdict.action)]}
        if verdict.action == "unavailable":
            text = UNCHECKED_ANSWER if self.moderator.block_unavailable else None
            return {"messages": [marked(answer, "response", "unavailable", text)]}
        return None

    @override
    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        result = await handler(request)
        if self.tool_moderator is None:
            return result
        if isinstance(result, Command) and isinstance(update := result.update, dict) and update.get("messages"):
            # deepagents' task tool answers with a Command carrying the subagent's ToolMessage.
            checked = [await self._tool(m) if isinstance(m, ToolMessage) else m for m in update["messages"]]
            return replace(result, update={**update, "messages": checked})
        return await self._tool(result) if isinstance(result, ToolMessage) else result

    async def _tool(self, result: ToolMessage) -> ToolMessage:
        if is_moderated(result) or not result.text:
            return result
        verdict = await self.tool_moderator.tool(
            result.text,
            {
                SpanAttributes.GEN_AI_TOOL_NAME: result.name or "",
                SpanAttributes.GEN_AI_TOOL_CALL_ID: result.tool_call_id or "",
            },
        )
        self.tool_moderator.report_metrics([verdict])
        if verdict.action == "block":
            withheld = marked(result, "tool", "block", TOOL_WITHHELD.format(verdict.text or "blocked"))
            return withheld.model_copy(update={"status": "error"})
        if verdict.action == "replace":
            return marked(result, "tool", "replace", verdict.text or "")
        if verdict.action == "unavailable":
            if not self.tool_moderator.block_unavailable:
                return marked(result, "tool", "unavailable")
            return marked(result, "tool", "unavailable", TOOL_UNCHECKED).model_copy(update={"status": "error"})
        return marked(result, "tool", "pass")
