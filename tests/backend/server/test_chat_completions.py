"""The built-in OpenAI-compatible chat completions endpoint over the shared run function."""

from __future__ import annotations

import asyncio
import json

import httpx
import httpx2
import openai
import pytest

from backend.server import completions, routes
from backend.server.factory import create_app
from tests.conftest import fake_settings
from tests.fakes.gateway import FakeGateway, ok, say_then_call, stall_mid_stream, status, tool_call
from tests.fakes.runner_rig import FAST, install

URL = "/chat/completions"
ALICE = {"x-user-email": "alice@example.com"}
TASK = tool_call("task", {"description": "Find the time", "subagent_type": "general-purpose"}, "call_task")


@pytest.fixture
async def make(fake, monkeypatch, tmp_path):
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    built = []

    def build():
        app = create_app(fake_settings(**FAST, static_dir=str(tmp_path)), [])
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t.test", headers=ALICE)
        built.append((app, client))
        return gateway, client, app

    yield build
    for app, client in built:
        await client.aclose()
        await app.state.services.memory.aclose()


def ask(text: str, **extra) -> dict:
    return {"model": "unknown", "messages": [{"role": "user", "content": text}], **extra}


async def no_threads(client) -> bool:
    return (await client.get("/api/threads")).json()["threads"] == []


async def sse(client, body: dict) -> tuple[httpx.Response, list[str]]:
    """The response and its SSE lines (data and comment lines; blank lines dropped)."""
    response = await client.post(URL, json=body)
    return response, [line for line in response.text.split("\n") if line]


def data(lines: list[str]) -> list:
    return [
        line.removeprefix("data: ") if line == "data: [DONE]" else json.loads(line.removeprefix("data: "))
        for line in lines
        if line.startswith("data: ")
    ]


# --- always on ---


async def test_served_with_no_plugins(make):
    gateway, client, _ = make()
    gateway.script(ok("Paris."))
    assert (await client.post(URL, json=ask("hi"))).status_code == 200


# --- non-streaming ---


async def test_returns_the_agent_answer_and_leaves_no_thread(make):
    gateway, client, _ = make()
    gateway.script(ok("Paris."))
    response = await client.post(URL, json=ask("Capital of France?"))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "unknown"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Paris."}
    assert body["usage"] == {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
    assert gateway.user_texts() == ["Capital of France?"]
    assert await no_threads(client)


async def test_answer_is_the_last_message_after_a_tool_call(make):
    gateway, client, _ = make()
    gateway.script(tool_call("get_current_time", {"timezone": "UTC"}), ok("It is noon."))
    body = (await client.post(URL, json=ask("What time is it?"))).json()
    assert body["choices"][0]["message"]["content"] == "It is noon."
    # Both main-agent model calls are counted.
    assert body["usage"] == {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16}


async def test_subagent_text_is_left_out(make):
    gateway, client, _ = make()
    gateway.script(TASK, ok("Subagent says noon."), ok("It is noon."))
    body = (await client.post(URL, json=ask("Delegate the time."))).json()
    assert body["choices"][0]["message"]["content"] == "It is noon."


async def test_system_messages_follow_the_agent_prompt(make):
    gateway, client, _ = make()
    gateway.script(ok("Paris."))
    request = {
        "messages": [
            {"role": "system", "content": "Answer in one word."},
            {"role": "developer", "content": [{"type": "text", "text": "No punctuation."}]},
            {"role": "user", "content": "Capital of France?"},
        ]
    }
    assert (await client.post(URL, json=request)).status_code == 200
    sent = gateway.requests[-1]["messages"]
    systems = [m["content"] for m in sent if m["role"] == "system"]
    assert len(systems) == 3 and systems[-2:] == ["Answer in one word.", "No punctuation."]
    assert sent[0]["role"] == "system" and sent[0]["content"] not in systems[-2:]
    assert [m["role"] for m in sent][-1] == "user"


async def test_approval_pause_is_a_409(make):
    gateway, client, _ = make()
    gateway.script(tool_call("send_message", {"to": "ada@example.com", "body": "hi"}))
    response = await client.post(URL, json=ask("Tell Ada hi"))
    assert response.status_code == 409
    assert await no_threads(client)


async def test_gateway_failure_is_a_502(make):
    gateway, client, _ = make()
    gateway.default = status(500)
    response = await client.post(URL, json=ask("hi"))
    assert response.status_code == 502
    assert response.json()["error"]["type"] == "agent_error"
    assert await no_threads(client)


@pytest.mark.parametrize("stream", [False, True])
async def test_rejects_a_non_user_last_message(make, stream):
    _, client, _ = make()
    no_user = {"messages": [{"role": "system", "content": "be terse"}], "stream": stream}
    response = await client.post(URL, json=no_user)
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


# --- streaming ---


async def test_streams_chunks_and_done(make):
    gateway, client, _ = make()
    gateway.script(ok("The capital is Paris."))
    response, lines = await sse(client, ask("Capital of France?", stream=True))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = data(lines)
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert len({(c["id"], c["created"], c["model"]) for c in chunks}) == 1
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == "The capital is Paris."
    assert len(chunks) > 3  # streamed in pieces, not one chunk
    assert chunks[-1]["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "stop"}
    assert all("usage" not in c for c in chunks)
    assert await no_threads(client)


def streamed_text(lines: list[str]) -> str:
    return "".join(c["choices"][0]["delta"].get("content", "") for c in data(lines)[:-1])


async def test_stream_carries_every_main_agent_message(make):
    gateway, client, _ = make()
    gateway.script(say_then_call("Let me check.", "get_current_time", {"timezone": "UTC"}), ok("It is noon."))
    _, lines = await sse(client, ask("Time?", stream=True))
    assert streamed_text(lines) == "Let me check.\n\nIt is noon."
    # Non-streaming keeps only the last message.
    gateway.script(say_then_call("Let me check.", "get_current_time", {"timezone": "UTC"}), ok("It is noon."))
    body = (await client.post(URL, json=ask("Time?"))).json()
    assert body["choices"][0]["message"]["content"] == "It is noon."


async def test_stream_skips_subagent_text(make):
    gateway, client, _ = make()
    gateway.script(TASK, ok("Subagent says noon."), ok("It is noon."))
    _, lines = await sse(client, ask("Delegate the time.", stream=True))
    assert streamed_text(lines) == "It is noon."


async def test_stream_usage_chunk(make):
    gateway, client, _ = make()
    gateway.script(ok("Paris."))
    _, lines = await sse(client, ask("hi", stream=True, stream_options={"include_usage": True}))
    events = data(lines)
    assert events[-1] == "[DONE]"
    assert events[-2]["choices"] == []
    assert events[-2]["usage"] == {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
    assert events[-3]["choices"][0]["finish_reason"] == "stop"


async def test_stream_error_after_start(make):
    gateway, client, _ = make()
    gateway.default = status(500)
    response, lines = await sse(client, ask("hi", stream=True))
    assert response.status_code == 200
    events = data(lines)
    assert events[-1] == "[DONE]"
    assert events[-2]["error"]["type"] == "agent_error"
    assert not any(c.get("choices") and c["choices"][0].get("finish_reason") for c in events[:-1])
    assert await no_threads(client)


async def test_stream_approval_pause_is_an_error_event(make):
    gateway, client, _ = make()
    gateway.script(tool_call("send_message", {"to": "ada@example.com", "body": "hi"}))
    _, lines = await sse(client, ask("Tell Ada hi", stream=True))
    events = data(lines)
    assert events[-1] == "[DONE]"
    assert "approval" in events[-2]["error"]["message"]
    assert await no_threads(client)


async def test_stream_keepalive_and_openai_sdk(make, monkeypatch):
    monkeypatch.setattr(routes, "KEEPALIVE_SECONDS", 0.02)
    gateway, client, app = make()

    async def slow(request):
        await asyncio.sleep(0.2)
        return ok("Slow but sure.")(request)

    gateway.script(slow, slow)
    _, lines = await sse(client, ask("hi", stream=True))
    assert ": keepalive" in lines
    sdk = openai.AsyncOpenAI(
        base_url="http://t.test",
        api_key="unused",
        default_headers=ALICE,
        http_client=httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)),
    )
    text = ""
    async for chunk in await sdk.chat.completions.create(
        model="m", messages=[{"role": "user", "content": "hi"}], stream=True
    ):
        if chunk.choices:
            text += chunk.choices[0].delta.content or ""
    await sdk.close()
    assert text == "Slow but sure."


async def test_disconnect_mid_stream_deletes_the_thread(make, monkeypatch):
    gateway, _, app = make()
    gateway.script(stall_mid_stream("Partial answer"))
    runner = app.state.services.runner
    deleted = []
    real_delete = runner.delete_thread

    async def spy(caller, thread_id):
        result = await real_delete(caller, thread_id)
        deleted.append(thread_id)
        return result

    monkeypatch.setattr(runner, "delete_thread", spy)

    gone = asyncio.Event()
    started = False

    async def receive():
        nonlocal started
        if not started:
            started = True
            return {"type": "http.request", "body": json.dumps(ask("hi", stream=True)).encode(), "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and b"Partial" in message.get("body", b""):
            gone.set()  # the client goes away once the text starts arriving

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": URL,
        "raw_path": URL.encode(),
        "query_string": b"",
        "root_path": "",
        "client": ("c", 1),
        "server": ("t.test", 80),
        "headers": [(b"content-type", b"application/json"), (b"x-user-email", b"alice@example.com")],
    }
    started_at = asyncio.get_running_loop().time()
    await asyncio.wait_for(app(scope, receive, send), 5)
    assert gone.is_set()
    # Cancelled at the disconnect, not left to run into the gateway's 1 s read timeout.
    assert asyncio.get_running_loop().time() - started_at < 0.8
    for _ in range(100):
        if deleted:
            break
        await asyncio.sleep(0.01)
    assert len(deleted) == 1 and deleted[0].startswith("openai-")
    assert not completions._deleting


# --- slash commands reach the graph on this transport too ---


async def test_skill_command_pins_the_skill(make):
    gateway, client, _ = make()
    gateway.script(ok("Three slots."))
    assert (await client.post(URL, json=ask("/meeting-times Tokyo, Paris"))).status_code == 200
    users = gateway.user_texts()
    assert users[0] == "/meeting-times Tokyo, Paris"
    assert users[1].startswith('<skill name="meeting-times"') and "# Meeting times" in users[1]


async def test_path_like_message_passes_through(make):
    gateway, client, _ = make()
    gateway.script(ok("It's a file."))
    assert (await client.post(URL, json=ask("/etc/hosts is what?"))).status_code == 200
    assert gateway.user_texts() == ["/etc/hosts is what?"]
