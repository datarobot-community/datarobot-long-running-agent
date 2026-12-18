"""A scripted fake of the LLM Gateway's OpenAI-compatible chat completions endpoint.

Served through ``httpx2.MockTransport`` (what openai>=3 is built on) behind the app's own
``net._DrainingTransport``, so ``ChatOpenAI`` and the OpenAI SDK run unchanged: SDK retries,
timeouts and SSE parsing are the real ones.

Each chat call takes the next step from the script (``FakeGateway(steps)`` or ``.script()``);
when the script runs out, calls answer ``ok(default_text)``. Steps:

* ``ok(text)``                streams ``text`` in a few chunks, then ``[DONE]``
* ``tool_call(name, args)``   streams one tool call
* ``tool_calls(*calls)``      streams several (parallel) tool calls
* ``say_then_call(text, name, args)``  streams some text, then one tool call
* ``status(code)``            an error response (``retry-after-ms: 1`` so the SDK retries at once)
* ``stall_headers()``         never sends response headers (until the read timeout)
* ``stall_after_headers()``   200 with an empty role chunk, then nothing
* ``stall_mid_stream(text)``  200 and some text, then nothing
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx2
import openai

from backend.platform.net import _DrainingTransport

Step = Callable[[httpx2.Request], Any]


def _chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
    body = {
        "id": "chatcmpl-fake",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "fake",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return b"data: " + json.dumps(body).encode() + b"\n\n"


_USAGE = (
    b'data: {"id":"chatcmpl-fake","object":"chat.completion.chunk","created":0,"model":"fake","choices":[],'
    b'"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}\n\n'
)
_DONE = b"data: [DONE]\n\n"


async def _stall(request: httpx2.Request) -> None:
    """Wait forever, or until the request's read timeout, as httpcore would enforce it."""
    timeout = (request.extensions.get("timeout") or {}).get("read")
    if timeout is None:
        await asyncio.Event().wait()
    else:
        await asyncio.sleep(timeout)
    raise httpx2.ReadTimeout("fake read timeout", request=request)


def _sse(parts: list[bytes], *, stall: httpx2.Request | None = None) -> httpx2.Response:
    async def body() -> AsyncIterator[bytes]:
        for part in parts:
            yield part
            await asyncio.sleep(0)
        if stall is not None:
            await _stall(stall)

    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body())


def _text_chunks(text: str) -> list[bytes]:
    words = text.split(" ")
    return [_chunk({"content": w if i == 0 else " " + w}) for i, w in enumerate(words)]


def ok(text: str = "Hello there") -> Step:
    def step(_request):
        return _sse(
            [_chunk({"role": "assistant", "content": ""}), *_text_chunks(text), _chunk({}, "stop"), _USAGE, _DONE]
        )

    return step


def tool_call(name: str, args: dict[str, Any], call_id: str = "call_1") -> Step:
    def step(_request):
        call = {
            "index": 0,
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        return _sse(
            [
                _chunk({"role": "assistant", "content": None, "tool_calls": [call]}),
                _chunk({}, "tool_calls"),
                _USAGE,
                _DONE,
            ]
        )

    return step


def say_then_call(text: str, name: str, args: dict[str, Any], call_id: str = "call_1") -> Step:
    def step(_request):
        call = {
            "index": 0,
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        return _sse(
            [
                _chunk({"role": "assistant", "content": ""}),
                *_text_chunks(text),
                _chunk({"tool_calls": [call]}),
                _chunk({}, "tool_calls"),
                _USAGE,
                _DONE,
            ]
        )

    return step


def tool_calls(*calls: tuple[str, dict[str, Any], str]) -> Step:
    """Streams several tool calls in one response (``(name, args, call_id)`` each)."""

    def step(_request):
        deltas = [
            {"index": i, "id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            for i, (name, args, call_id) in enumerate(calls)
        ]
        return _sse(
            [
                _chunk({"role": "assistant", "content": None, "tool_calls": deltas}),
                _chunk({}, "tool_calls"),
                _USAGE,
                _DONE,
            ]
        )

    return step


def status(code: int) -> Step:
    def step(_request):
        # The SDK honors only a positive server delay; "retry-after: 0" falls back to its own
        # 0.375-0.5 s backoff, which raced the tests' 0.5 s first-token watchdog.
        return httpx2.Response(code, headers={"retry-after-ms": "1"}, json={"error": {"message": f"fake {code}"}})

    return step


def stall_headers() -> Step:
    async def step(request):
        await _stall(request)

    return step


def stall_after_headers(role_chunk: bool = True) -> Step:
    def step(request):
        return _sse([_chunk({"role": "assistant", "content": ""})] if role_chunk else [], stall=request)

    return step


def stall_mid_stream(text: str = "Partial answer") -> Step:
    def step(request):
        return _sse([_chunk({"role": "assistant", "content": ""}), *_text_chunks(text)], stall=request)

    return step


@dataclass
class FakeGateway:
    steps: list[Step] = field(default_factory=list)
    default_text: str = "Hello there"
    calls: int = 0
    requests: list[dict[str, Any]] = field(default_factory=list)
    default: Step | None = None

    async def called(self, calls: int = 0) -> None:
        """Until the model has been called more than ``calls`` times: a run waits on it."""
        for _ in range(200):
            if self.calls > calls:
                return
            await asyncio.sleep(0.01)

    def script(self, *steps: Step) -> None:
        self.steps.extend(steps)

    async def _handle(self, request: httpx2.Request) -> httpx2.Response:
        assert request.url.path.endswith("/chat/completions"), request.url.path
        self.calls += 1
        self.requests.append(json.loads(request.content))
        step = self.steps.pop(0) if self.steps else (self.default or ok(self.default_text))
        response = step(request)
        if asyncio.iscoroutine(response):
            response = await response
        return response

    def client(self) -> httpx2.AsyncClient:
        return openai.DefaultAsyncHttpxClient(transport=_DrainingTransport(httpx2.MockTransport(self._handle)))

    def user_texts(self, call: int = -1) -> list[str]:
        """User message contents in one recorded request (default: the last)."""
        return [
            m["content"]
            for m in self.requests[call]["messages"]
            if m["role"] == "user" and isinstance(m["content"], str)
        ]
