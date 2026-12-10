"""Unit tests for the retry mechanics in ``backend.platform.resilience`` (no app wiring)."""

from __future__ import annotations

import asyncio
import email.utils
import time

import httpx
import httpx2
import pytest
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from opentelemetry import trace
from pydantic import SecretStr

from backend.platform import tracing
from backend.platform.resilience import (
    FirstTokenTimeout,
    ResilientChatOpenAI,
    RetryTransport,
    chunk_has_content,
    first_chunk_watchdog,
    retry_after_seconds,
)
from tests.fakes.gateway import FakeGateway, ok, stall_after_headers, stall_headers, stall_mid_stream

# ── RetryTransport ──────────────────────────────────────────────────────


class Script:
    """A transport answering from a list of statuses / exception classes, then 200."""

    def __init__(self, *steps, headers=None):
        self.steps = list(steps)
        self.headers = headers or {}
        self.calls = 0
        self.bodies: list[bytes] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        self.bodies.append(request.content)
        step = self.steps.pop(0) if self.steps else 200
        if isinstance(step, type):
            raise step("boom", request=request)
        return httpx.Response(step, headers=self.headers, json={"n": self.calls})


class Sleeps(list):
    async def __call__(self, delay: float) -> None:
        self.append(delay)


def client(script: Script, sleeps: Sleeps | None = None, **kwargs) -> httpx.AsyncClient:
    transport = RetryTransport(httpx.MockTransport(script), sleep=Sleeps() if sleeps is None else sleeps, **kwargs)
    return httpx.AsyncClient(transport=transport, base_url="http://x")


@pytest.mark.parametrize(
    "step",
    [
        502,
        503,
        504,
        429,
        httpx.ConnectError,
        httpx.ConnectTimeout,
        httpx.ReadTimeout,
        httpx.ReadError,
        httpx.RemoteProtocolError,
        httpx.ProxyError,
    ],
)
async def test_retries_transient_failures(step):
    script = Script(step, step)
    async with client(script, retries=3) as http:
        response = await http.post("/a", json={"k": 1})
    assert response.status_code == 200
    assert script.calls == 3
    assert script.bodies[0] == script.bodies[-1] == b'{"k":1}'  # the body is replayed


@pytest.mark.parametrize("code", [400, 401, 403, 404, 409, 422, 500])
async def test_no_retry_on_other_statuses(code):
    script = Script(code)
    async with client(script) as http:
        response = await http.get("/a")
    assert response.status_code == code
    assert script.calls == 1


@pytest.mark.parametrize(("step", "calls"), [(httpx.ProxyError, 2), (503, 1), (httpx.ReadTimeout, 1)])
async def test_connect_only_retries_only_what_never_reached_the_server(step, calls):
    script = Script(step)
    async with client(script, connect_only=True) as http:
        try:
            await http.post("/a", json={"k": 1})
        except httpx.ReadTimeout:
            pass
    assert script.calls == calls


async def test_pool_timeout_is_not_retried():
    script = Script(httpx.PoolTimeout)
    async with client(script) as http:
        with pytest.raises(httpx.PoolTimeout):
            await http.get("/a")
    assert script.calls == 1


async def test_gives_up_with_last_response_or_error():
    script = Script(503, 503, 503)
    async with client(script, retries=2) as http:
        assert (await http.get("/a")).status_code == 503
    assert script.calls == 3

    script = Script(httpx.ConnectError, httpx.ConnectError, httpx.ConnectError)
    async with client(script, retries=2) as http:
        with pytest.raises(httpx.ConnectError):
            await http.get("/a")
    assert script.calls == 3


async def test_backoff_is_bounded_exponential_jitter():
    sleeps = Sleeps()
    script = Script(502, 502, 502, 502, 502)
    async with client(script, sleeps, retries=5, backoff_base=0.5, backoff_max=1.5) as http:
        await http.get("/a")
    assert len(sleeps) == 5
    for n, delay in enumerate(sleeps):
        assert 0 <= delay <= min(1.5, 0.5 * 2**n)


async def test_429_retry_after_honoured_and_capped():
    sleeps = Sleeps()
    script = Script(429, headers={"retry-after": "3"})
    async with client(script, sleeps, backoff_base=0.01) as http:
        assert (await http.get("/a")).status_code == 200
    assert sleeps == [3.0]

    sleeps = Sleeps()
    script = Script(429, headers={"retry-after": "120"})
    async with client(script, sleeps, retry_after_max=10.0) as http:
        await http.get("/a")
    assert sleeps == [10.0]

    date = email.utils.formatdate(time.time() + 5, usegmt=True)
    assert (seconds := retry_after_seconds(date)) is not None and 3.5 < seconds <= 5.0
    assert retry_after_seconds("junk") is None


def test_a_retry_after_date_past_the_calendar_is_ignored(monkeypatch):
    """``-0000`` parses as a naive local time, whose ``timestamp()`` east of UTC passes year 9999 and raises."""
    monkeypatch.setenv("TZ", "Europe/Istanbul")
    time.tzset()
    try:
        assert retry_after_seconds("Fri, 31 Dec 9999 23:59:59 -0000") is None
    finally:
        monkeypatch.undo()
        time.tzset()


async def test_budget_stops_new_retries():
    now = [0.0]
    sleeps = Sleeps()

    def handler(request):
        now[0] += 4.0  # every attempt takes 4s
        return httpx.Response(503)

    transport = RetryTransport(
        httpx.MockTransport(handler), retries=10, budget=10.0, sleep=sleeps, clock=lambda: now[0]
    )
    async with httpx.AsyncClient(transport=transport, base_url="http://x") as http:
        assert (await http.get("/a")).status_code == 503
    # attempts end at 4s, 8s, 12s: no retry starts after 10s
    assert len(sleeps) == 2


async def test_hooks_see_each_attempt_and_retry():
    attempts, retries = [], []

    async def on_attempt(request):
        attempts.append(request.url.path)

    script = Script(502, httpx.ConnectError)
    async with client(script, on_attempt=on_attempt, on_retry=lambda r, n: retries.append((r, n))) as http:
        await http.get("/a")
    assert attempts == ["/a"] * 3
    assert retries == [("502", 1), ("connect", 2)]


def test_sync_client_replays_a_streamed_body_and_closes_what_it_retried():
    """A real transport reads the body from its stream (MockTransport reads it beforehand)."""

    class Stream(httpx.SyncByteStream):
        closed = False

        def __iter__(self):
            yield b"{}"

        def close(self) -> None:
            self.closed = True

    class Inner(httpx.BaseTransport):
        closed = False

        def __init__(self) -> None:
            self.bodies: list[bytes] = []
            self.streams: list[Stream] = []

        def handle_request(self, request):
            self.bodies.append(b"".join(request.stream))
            self.streams.append(Stream())
            return httpx.Response(503 if len(self.bodies) == 1 else 200, stream=self.streams[-1])

        def close(self) -> None:
            self.closed = True

    inner = Inner()
    with httpx.Client(transport=RetryTransport(inner, backoff_base=0)) as http:
        assert http.post("http://x/a", content=iter([b"a", b"b"])).status_code == 200
    assert inner.bodies == [b"ab", b"ab"] and inner.streams[0].closed and inner.closed


# ── first_chunk_watchdog ────────────────────────────────────────────────


def stream(*items, stall_at: int | None = None, error: Exception | None = None):
    async def gen():
        for i, item in enumerate(items):
            if i == stall_at:
                await asyncio.Event().wait()
            yield item
        if stall_at == len(items):
            await asyncio.Event().wait()
        if error is not None:
            raise error

    return gen()


async def collect(attempts, **kwargs):
    attempts = list(attempts)
    opened = []

    def open_stream():
        opened.append(1)
        return attempts.pop(0)

    kwargs = {"timeout": 0.05, "retries": 2, "is_content": bool, "on_retry": None, **kwargs}
    out = [item async for item in first_chunk_watchdog(open_stream, **kwargs)]
    return out, len(opened)


async def test_watchdog_holds_back_empty_items_of_failed_attempts():
    out, opened = await collect([stream("", "", stall_at=2), stream("", "a", "b")])
    assert out == ["", "a", "b"]  # only the winning attempt's held items
    assert opened == 2


async def test_watchdog_does_not_retry_after_first_content():
    with pytest.raises(RuntimeError):
        await collect([stream("a", error=RuntimeError("late")), stream("x")])
    # a stall after content is the stream's own business (no restart): it hangs, so bound it
    got: list[str] = []

    async def consume():
        async for item in first_chunk_watchdog(
            lambda: stream("a", stall_at=1), timeout=0.05, retries=2, is_content=bool
        ):
            got.append(item)

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(consume(), 0.3)
    assert got == ["a"]


async def test_watchdog_retries_stream_timeout_before_content():
    retries = []
    out, opened = await collect(
        [stream("", error=TimeoutError("chunk stall")), stream("ok")], on_retry=lambda r, n: retries.append((r, n))
    )
    assert out == ["ok"] and opened == 2
    assert retries == [("ttft", 1)]


async def test_watchdog_gives_up():
    with pytest.raises(FirstTokenTimeout):
        await collect([stream(stall_at=0), stream(stall_at=0), stream(stall_at=0)])


async def test_watchdog_stream_ending_without_content_is_fine():
    out, opened = await collect([stream("", "")])
    assert out == ["", ""] and opened == 1


async def test_outside_cancellation_propagates_without_retry():
    opened = []

    def open_stream():
        opened.append(1)
        return stream(stall_at=0)

    async def consume():
        return [i async for i in first_chunk_watchdog(open_stream, timeout=5, retries=3, is_content=bool)]

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert opened == [1]


def test_chunk_has_content():
    def chunk(**kwargs):
        return ChatGenerationChunk(message=AIMessageChunk(**kwargs))

    assert not chunk_has_content(chunk(content=""))
    assert not chunk_has_content(
        chunk(content="", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})
    )
    assert chunk_has_content(chunk(content="hi"))
    assert chunk_has_content(chunk(content=[{"type": "reasoning", "reasoning": "hmm"}]))
    assert chunk_has_content(chunk(content="", tool_call_chunks=[{"name": "f", "args": "", "id": "c", "index": 0}]))
    assert chunk_has_content(chunk(content="", additional_kwargs={"reasoning_content": "hmm"}))


# ── ResilientChatOpenAI against the fake Gateway ────────────────────────


def model(gateway: FakeGateway, **kwargs) -> ResilientChatOpenAI:
    values = {
        "streaming": True,
        "timeout": 2.0,
        "max_retries": 0,
        "stream_chunk_timeout": 1.0,
        "ttft_timeout": 0.3,
        "ttft_retries": 1,
    }
    return ResilientChatOpenAI(
        model="fake",
        api_key=SecretStr("k"),
        base_url="http://gw/v1",
        http_async_client=gateway.client(),
        **{**values, **kwargs},
    )


class Tokens(AsyncCallbackHandler):
    def __init__(self):
        self.tokens: list[str] = []

    async def on_llm_new_token(self, token, **kwargs):
        self.tokens.append(token)


@pytest.mark.parametrize("stall", [stall_headers(), stall_after_headers()])
async def test_model_restarts_a_stalled_call_and_streams_each_token_once(stall):
    gateway = FakeGateway([stall, ok("one two three")])
    handler = Tokens()
    started = time.monotonic()
    result = await model(gateway).ainvoke([HumanMessage("hi")], config={"callbacks": [handler]})
    assert time.monotonic() - started < 2
    assert result.content == "one two three"
    assert "".join(handler.tokens) == "one two three"  # each token exactly once
    assert gateway.calls == 2


async def test_model_astream_yields_each_token_once():
    gateway = FakeGateway([stall_after_headers(), ok("a b")])
    chunks = [c.content async for c in model(gateway).astream([HumanMessage("hi")])]
    assert "".join(map(str, chunks)) == "a b"


async def test_mid_stream_stall_fails_instead_of_restarting():
    gateway = FakeGateway([stall_mid_stream("partial"), ok()])
    handler = Tokens()
    with pytest.raises(TimeoutError) as info:
        await model(gateway).ainvoke([HumanMessage("hi")], config={"callbacks": [handler]})
    assert not isinstance(info.value, FirstTokenTimeout)  # langchain_openai's StreamChunkTimeoutError
    assert "".join(handler.tokens) == "partial"
    assert gateway.calls == 1


async def test_explicit_stream_chunk_timeout_beats_env(monkeypatch):
    monkeypatch.setenv("LANGCHAIN_OPENAI_STREAM_CHUNK_TIMEOUT_S", "999")
    assert model(FakeGateway(), stream_chunk_timeout=7.0).stream_chunk_timeout == 7.0


# ── The chat span is current during the SDK request (tensile links envelopes to it) ──


def _seen_span(step, seen: list[int]):
    def wrapped(request):
        seen.append(trace.get_current_span().get_span_context().span_id)
        return step(request)

    return wrapped


def _json_reply(_request):
    return httpx2.Response(
        200,
        json={
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "fake",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


@pytest.mark.parametrize(
    ("step", "kwargs"),
    [
        (ok("a b"), {}),  # streaming, under the watchdog
        (ok("a b"), {"ttft_timeout": None}),  # streaming, no watchdog
        (_json_reply, {"streaming": False, "ttft_timeout": None}),  # _agenerate
    ],
)
async def test_the_chat_span_is_current_during_the_request(spans, step, kwargs):
    seen: list[int] = []
    gateway = FakeGateway([_seen_span(step, seen)])
    root = tracing.invoke_agent_span("a", "conv", None)
    handler = tracing.GenAITracingCallbacks(root)
    await model(gateway, **kwargs).ainvoke([HumanMessage("hi")], config={"callbacks": [handler]})
    tracing.finish_invoke_agent(root, None)
    (chat,) = [s for s in spans.get_finished_spans() if s.name.startswith("chat ")]
    assert seen == [chat.context.span_id]
    assert tracing.current_chat_span() is None  # ended: never reused by a later call


async def test_untraced_calls_make_no_span_current(spans):
    seen: list[int] = []
    gateway = FakeGateway([_seen_span(ok("a"), seen)])
    root = tracing.invoke_agent_span("a", "conv", None)
    handler = tracing.GenAITracingCallbacks(root)
    await model(gateway).ainvoke([HumanMessage("hi")], config={"callbacks": [handler], "tags": [tracing.UNTRACED_TAG]})
    tracing.finish_invoke_agent(root, None)
    assert seen == [trace.INVALID_SPAN.get_span_context().span_id]
