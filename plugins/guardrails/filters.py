"""``HoldBack``: the event filter (``core.hooks.run_event_filters``) that keeps the main agent's
answer from streaming past what the response guards have seen. The response stage
(``middleware``) still checks the whole answer and swaps it in the graph's state; this filter
only decides what the client sees before that.

From the main agent's first text, every event waits in ``held``, in order. A main-agent tool
call means that text wasn't the final answer, so it goes out as it streamed. On
``MESSAGES_SNAPSHOT`` the held events go out, each message's held text replaced by the rest of
its text in the snapshot when the two differ. A run that ends with no snapshot drops its held
text.

With ``Moderator.stream_threshold`` set (every enforcing response guard has a
``streaming_character_threshold``), text streams in batches instead, as the moderations library
streams: each time a message's text grows by the threshold, the response guards check it so far.
A pass lets the held events out. A block or replace sends the guard's text and drops the rest of
that message's text; what already went out stays out.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from ag_ui.core import BaseEvent, EventType, MessagesSnapshotEvent, RunAgentInput, TextMessageStartEvent

from .middleware import UNCHECKED_ANSWER

TEXT = (
    EventType.TEXT_MESSAGE_START,
    EventType.TEXT_MESSAGE_CONTENT,
    EventType.TEXT_MESSAGE_END,
    EventType.TEXT_MESSAGE_CHUNK,
)
DELTAS = (EventType.TEXT_MESSAGE_CONTENT, EventType.TEXT_MESSAGE_CHUNK)


def text(message: Any) -> str:
    content: Any = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    return "".join(str(getattr(part, "text", "") or "") for part in content or [])


def _id(event: BaseEvent) -> str:
    return str(getattr(event, "message_id", ""))


def _delta(event: BaseEvent) -> str:
    return str(getattr(event, "delta", "") or "")


class HoldBack:
    def __init__(self, moderator: Any) -> None:
        self.moderator = moderator

    async def events(self, run_input: RunAgentInput, events: AsyncIterator[BaseEvent]) -> AsyncIterator[BaseEvent]:
        threshold = self.moderator.stream_threshold
        prompt = next((text(m) for m in reversed(run_input.messages) if m.role == "user"), None)
        held: list[BaseEvent] = []
        holding = False
        streamed: dict[str, str] = {}  # main message id -> its text so far
        sent: dict[str, str] = {}  # main message id -> the part of it already let out
        checked: dict[str, int] = {}  # main message id -> length at its last mid-stream check
        stopped: set[str] = set()  # main messages a mid-stream check swapped
        async for event in events:
            main = not getattr(event, "subagent_run_id", None)
            if isinstance(event, TextMessageStartEvent) and main:
                holding = True
            if isinstance(event, MessagesSnapshotEvent):
                final = {str(m.id): text(m) for m in event.messages}
                for out in rest(held, final, sent, stopped):
                    yield out
                held, holding = [], False
            elif holding and event.type == EventType.TOOL_CALL_START and main:
                for out in held:
                    yield out
                held, holding = [], False
            elif event.type in (EventType.RUN_FINISHED, EventType.RUN_ERROR):
                for out in held:
                    if out.type not in TEXT or getattr(out, "subagent_run_id", None):
                        yield out
                held, holding = [], False
            if not holding:
                yield event
                continue
            message = _id(event)
            if event.type in DELTAS and main:
                if message in stopped:
                    continue
                streamed[message] = streamed.get(message, "") + _delta(event)
            held.append(event)
            if not (threshold and event.type in DELTAS and main):
                continue
            so_far = streamed[message]
            if len(so_far) - checked.get(message, 0) < threshold:
                continue
            checked[message] = len(so_far)
            verdict = await self.moderator.response(so_far, prompt=prompt)
            swap = None
            if verdict.action in ("block", "replace"):
                swap = str(verdict.text or "")
            elif verdict.action == "unavailable" and self.moderator.block_unavailable:
                swap = UNCHECKED_ANSWER
            if swap is None:
                for out in held:
                    yield out
                held = []
                sent.update(streamed)  # everything streamed so far is out now
                continue
            # Out goes what was held besides this message's text, then the guard's text once.
            for out in held:
                if not (out.type in DELTAS and _id(out) == message):
                    yield out
            if swap:
                yield event.model_copy(update={"delta": swap})
            held = []
            stopped.add(message)


def rest(held: list[BaseEvent], final: dict[str, str], sent: dict[str, str], stopped: set[str]) -> list[BaseEvent]:
    """``held``, each message's deltas replaced by one delta of the rest of its ``final`` text
    after what was ``sent``, when the held text differs from that rest. A message that went out
    as something other than the start of its final text, or that a mid-stream check swapped, gets
    no more text: the snapshot holds the moderated version."""
    streamed: dict[str, str] = {}
    for event in held:
        if event.type in DELTAS:
            streamed[_id(event)] = streamed.get(_id(event), "") + _delta(event)
    changed: dict[str, str] = {}
    for message, held_text in streamed.items():
        done = sent.get(message, "")
        if message in stopped or not final.get(message, done).startswith(done):
            changed[message] = ""
        elif message in final and final[message][len(done) :] != held_text:
            changed[message] = final[message][len(done) :]
    out: list[BaseEvent] = []
    replaced: set[str] = set()
    for event in held:
        message = _id(event)
        if event.type in DELTAS and message in changed:
            if message not in replaced and changed[message]:
                out.append(event.model_copy(update={"delta": changed[message]}))
            replaced.add(message)
            continue
        out.append(event)
    return out
