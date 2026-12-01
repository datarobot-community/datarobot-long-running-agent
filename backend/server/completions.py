"""Chat Completions mechanics: OpenAI request and response shapes over AG-UI run events.

Imports nothing from ``backend`` (``tests/test_layout_guards.py`` enforces it): the route in
``routes.completions_router`` passes in the run, the thread delete, the usage read and the
keepalive wrapper.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from ag_ui.core import EventType

logger = logging.getLogger(__name__)

# OpenAI role -> AG-UI role. Everything else (tool, function) is dropped.
ROLES = {"user": "user", "assistant": "assistant", "system": "system", "developer": "system"}
PAUSED = "The run paused for approval, which this endpoint can't answer"
DONE = "data: [DONE]\n\n"
# A CUSTOM event carrying guard metrics (the guardrails plugin emits it), returned as
# a ``datarobot_moderations`` field on the response, or on the stop chunk when streaming.
MODERATIONS = "datarobot_moderations"
# Thread deletes in flight, kept so a cancelled request's delete isn't garbage collected.
_deleting: set[asyncio.Task[None]] = set()


class RunFailed(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def text(content: Any) -> str:
    """OpenAI message content (a string or a list of parts) as plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return "".join(parts)
    return ""


def agui_messages(body: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The request's messages as AG-UI messages, or ``None`` if the last one isn't a user's."""
    messages = [
        {"id": str(uuid.uuid4()), "role": ROLES[m["role"]], "content": text(m.get("content"))}
        for m in body.get("messages") or []
        if isinstance(m, dict) and m.get("role") in ROLES
    ]
    if not messages or messages[-1]["role"] != "user":
        return None
    if messages[0]["role"] == "system":
        # ag-ui-langgraph's state merge drops a leading system message (taking it for the
        # client's copy of the agent prompt): give it a placeholder to drop instead.
        messages.insert(0, {"id": str(uuid.uuid4()), "role": "system", "content": ""})
    return messages


def error_body(message: str, kind: str = "agent_error") -> dict[str, Any]:
    return {"error": {"message": message, "type": kind}}


async def main_text(
    events: AsyncIterator[Any], moderations: dict[str, Any] | None = None
) -> AsyncIterator[tuple[str, str] | None]:
    """``(message_id, delta)`` for each piece of the main agent's text, and ``None`` for a
    keepalive tick. ``MODERATIONS`` events are merged into ``moderations``. Raises
    ``RunFailed`` if the run errors, pauses or doesn't finish."""
    finished = None
    async for event in events:
        if event is None:
            yield None
        elif event.type == EventType.CUSTOM and event.name == MODERATIONS and moderations is not None:
            moderations.update(event.value or {})
        elif event.type == EventType.TEXT_MESSAGE_CONTENT and not getattr(event, "subagent_run_id", None):
            yield event.message_id, event.delta
        elif event.type == EventType.RUN_ERROR:
            raise RunFailed(502, event.message)
        elif event.type == EventType.RUN_FINISHED:
            finished = event
    if finished is None:
        raise RunFailed(502, "The run ended without finishing")
    if getattr(getattr(finished, "outcome", None), "interrupts", None):
        raise RunFailed(409, PAUSED)


def usage(messages: list[Any]) -> dict[str, int] | None:
    """Summed ``usage_metadata`` of the AI messages, or ``None`` if none has any."""
    prompt = completion = 0
    found = False
    for message in messages:
        meta = getattr(message, "usage_metadata", None) if getattr(message, "type", None) == "ai" else None
        if meta:
            found = True
            prompt += meta.get("input_tokens", 0)
            completion += meta.get("output_tokens", 0)
    if not found:
        return None
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


async def shielded(delete: Callable[[], Awaitable[Any]], what: str) -> None:
    """Run ``delete`` to completion even if the caller is cancelled (a client that went away
    mid-stream), logging a failure instead of raising it."""

    async def run() -> None:
        try:
            await delete()
        except Exception:
            logger.exception("Failed to delete %s", what)

    task = asyncio.create_task(run())
    _deleting.add(task)
    task.add_done_callback(_deleting.discard)
    await asyncio.shield(task)


class Completion:
    """One request's response: the shared id, ``created`` and ``model`` of its body or chunks."""

    def __init__(self, model: str) -> None:
        self.id = f"chatcmpl-{uuid.uuid4().hex}"
        self.created = int(time.time())
        self.model = model
        self.moderations: dict[str, Any] = {}

    def body(self, content: str, usage: dict[str, int] | None) -> dict[str, Any]:
        response: dict[str, Any] = {
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        }
        if usage is not None:
            response["usage"] = usage
        if self.moderations:
            response[MODERATIONS] = self.moderations
        return response

    def _chunk(self, choices: list[dict[str, Any]], **extra: Any) -> str:
        payload = {
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": choices,
            **extra,
        }
        return f"data: {json.dumps(payload)}\n\n"

    def _delta(self, delta: dict[str, Any], finish: str | None = None, **extra: Any) -> str:
        return self._chunk([{"index": 0, "delta": delta, "finish_reason": finish}], **extra)

    async def answer(self, events: AsyncIterator[Any]) -> str:
        """The main agent's last text message (raises ``RunFailed``)."""
        texts: dict[str, str] = {}
        async for item in main_text(events, self.moderations):
            if item is not None:
                texts[item[0]] = texts.get(item[0], "") + item[1]
        return list(texts.values())[-1] if texts else ""

    async def stream(
        self, events: AsyncIterator[Any], read_usage: Callable[[], Awaitable[dict[str, int] | None]] | None
    ) -> AsyncIterator[str]:
        """SSE chunks: the role, the main agent's text (a blank line between messages), the
        stop chunk, the usage chunk when ``read_usage`` is given, then ``[DONE]``. ``None``
        events become keepalive comments. A failure after the first chunk is an error event
        and ``[DONE]``, with no stop chunk."""
        yield self._delta({"role": "assistant", "content": ""})
        last_id: str | None = None
        try:
            async for item in main_text(events, self.moderations):
                if item is None:
                    yield ": keepalive\n\n"
                    continue
                message_id, piece = item
                if not piece:
                    continue
                if last_id is not None and message_id != last_id:
                    piece = "\n\n" + piece
                last_id = message_id
                yield self._delta({"content": piece})
        except RunFailed as exc:
            yield f"data: {json.dumps(error_body(exc.message))}\n\n"
            yield DONE
            return
        except Exception:
            logger.exception("Chat completion %s failed mid-stream", self.id)
            yield f"data: {json.dumps(error_body('The run failed'))}\n\n"
            yield DONE
            return
        yield self._delta({}, "stop", **({MODERATIONS: self.moderations} if self.moderations else {}))
        if read_usage is not None and (counted := await read_usage()) is not None:
            yield self._chunk([], usage=counted)
        yield DONE
