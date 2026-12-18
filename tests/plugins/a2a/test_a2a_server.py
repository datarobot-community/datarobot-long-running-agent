"""The inbound A2A server over the shared run function, on the fake Gateway and Memory Service.

Most behaviour is checked in both wire dialects: v0.3 (``message/send``, ``"kind": "data"``,
``"input-required"``) and v1.0 (``SendMessage``, ``TASK_STATE_INPUT_REQUIRED``).
"""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
import pytest
from a2a.client import ClientConfig, ClientFactory
from a2a.client.card_resolver import parse_agent_card
from a2a.server.tasks.task_manager import append_artifact_to_task
from a2a.types import Message, Role, SendMessageRequest, Task, TaskState

from backend.platform.identity import scope_for
from backend.server.factory import create_app
from plugins.a2a import A2APlugin
from plugins.a2a.tasks import TaskRecords
from tests.conftest import fake_settings
from tests.fakes.a2a import DIALECTS, V03, V10, Dialect, get_task, rpc, send, stream
from tests.fakes.gateway import _DONE, _USAGE, FakeGateway, _chunk, _sse, ok, status, tool_call
from tests.fakes.runner_rig import FAST, hold_calls, install

ALICE = {"x-datarobot-user-id": "alice@example.com"}
BOB = {"x-datarobot-user-id": "bob@example.com"}
SEND = tool_call("send_message", {"to": "ada@example.com", "body": "hi"}, "call_send")
TASK_NOT_FOUND, INVALID_PARAMS, NOT_CANCELABLE = -32001, -32602, -32002


@dataclass
class B:
    """One app instance (a replica) with the A2A server on, and an HTTP client into it."""

    app: object
    client: httpx.AsyncClient

    @property
    def services(self):
        return self.app.state.services


@pytest.fixture
def gateway(fake, monkeypatch) -> FakeGateway:
    gw = FakeGateway()
    install(monkeypatch, gw, fake)
    return gw


@pytest.fixture
async def make(gateway, tmp_path):
    built: list[B] = []

    def build(plugins=None, sections=None, **overrides) -> B:
        """``sections``: workflow.yaml as plain dicts, e.g. ``{"a2a": {...}, "xaa": {...}}``."""
        plugins = plugins if plugins is not None else [A2APlugin()]
        settings = fake_settings(plugins, **{**FAST, "static_dir": str(tmp_path), **overrides, **(sections or {})})
        app = create_app(settings, plugins)
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://b.test", headers=ALICE)
        built.append(b := B(app, client))
        return b

    yield build
    for b in built:
        await b.client.aclose()
        await b.services.memory.aclose()


@pytest.fixture
async def b(make) -> B:
    return make()


def result(response: dict, dialect: Dialect) -> dict:
    assert "result" in response, response
    return dialect.task(response["result"])


async def history(b: B, context_id: str, headers=ALICE) -> list[dict]:
    return (await b.client.get(f"/api/threads/{context_id}/messages", headers=headers)).json()["messages"]


# ── the agent card ──
# The keys DataRobot's agent-card registry accepts (the monolith's AgentCardValidator and its
# sub-validators, A2A 0.3). They reject any other key, so a card with one is never registered.
REGISTRY_KEYS = {
    "card": {
        "name",
        "description",
        "url",
        "version",
        "capabilities",
        "skills",
        "defaultInputModes",
        "defaultOutputModes",
        "protocolVersion",
        "preferredTransport",
        "provider",
        "documentationUrl",
        "iconUrl",
        "additionalInterfaces",
        "signatures",
        "supportsAuthenticatedExtendedCard",
        "security",
        "securitySchemes",
    },
    "card required": {
        "name",
        "description",
        "url",
        "version",
        "capabilities",
        "skills",
        "defaultInputModes",
        "defaultOutputModes",
    },
    "capabilities": {"extensions", "pushNotifications", "stateTransitionHistory", "streaming"},
    "skill": {"id", "name", "description", "tags", "examples", "inputModes", "outputModes", "security"},
    "skill required": {"id", "name", "description", "tags"},
}


def assert_registrable(card: dict) -> None:
    assert set(card) <= REGISTRY_KEYS["card"], set(card) - REGISTRY_KEYS["card"]
    assert REGISTRY_KEYS["card required"] <= set(card)
    assert set(card["capabilities"]) <= REGISTRY_KEYS["capabilities"]
    for skill in card["skills"]:
        assert REGISTRY_KEYS["skill required"] <= set(skill) <= REGISTRY_KEYS["skill"], skill


async def test_agent_card_valid(b):
    card = (await b.client.get("/a2a/.well-known/agent-card.json")).json()
    assert_registrable(card)
    assert card["url"] == "http://b.test/a2a/"
    assert (card["protocolVersion"], card["preferredTransport"]) == ("0.3.0", "JSONRPC")
    assert card["capabilities"] == {"streaming": True, "pushNotifications": False}
    parsed = parse_agent_card(card)  # what a2a-sdk 1.x clients do with it
    assert parsed.name == "assistant" and parsed.description and parsed.skills[0].id == "chat"
    assert [(i.url, i.protocol_binding, i.protocol_version) for i in parsed.supported_interfaces] == [
        ("http://b.test/a2a/", "JSONRPC", "0.3.0")
    ]


async def test_card_url(make, monkeypatch):
    """Through the edge (X-Forwarded-*), the forwarded URL. Deployed without the prefix header (the
    Workload API's card sync, on the in-cluster host), DATAROBOT_ENDPOINT's host plus ROOT_PATH,
    since that card is the one the registry stores. a2a.public_url overrides both."""
    monkeypatch.setenv("ROOT_PATH", "/api/v2/endpoints/workloads/w1")  # read at startup, like the rest
    b = make(datarobot_endpoint="https://app.example/api/v2")
    edge = {
        "x-forwarded-prefix": "/api/v2/endpoints/workloads/w1",
        "x-forwarded-proto": "https",
        "x-forwarded-host": "edge.example",
    }
    card = (await b.client.get("/a2a/.well-known/agent-card.json", headers=edge)).json()
    assert card["url"] == "https://edge.example/api/v2/endpoints/workloads/w1/a2a/"
    sync = {"host": "lrs.internal", "x-forwarded-host": "lrs.internal", "x-forwarded-proto": "https"}
    card = (await b.client.get("/a2a/.well-known/agent-card.json", headers=sync)).json()
    assert card["url"] == "https://app.example/api/v2/endpoints/workloads/w1/a2a/"

    a2a = {"public_url": "https://agents.example/travel/a2a/"}
    b = make(datarobot_endpoint="https://app.example/api/v2", sections={"a2a": a2a})
    for headers in (edge, sync):
        card = (await b.client.get("/a2a/.well-known/agent-card.json", headers=headers)).json()
        assert card["url"] == "https://agents.example/travel/a2a/"


async def test_card_url_in_an_enclave(make, monkeypatch):
    """An Enclave serves the workload at its own host and prefix, not the Hub route, so the card
    the registry stores names those. Through the edge, the forwarded URL as before."""
    monkeypatch.setenv("DR_WORKLOAD_EXTERNAL_URL_HOST", "workloads.example")
    monkeypatch.setenv("DR_WORKLOAD_EXTERNAL_URL_PREFIX", "/workloads/w1/")
    b = make(datarobot_endpoint="https://app.example/api/v2", workload_id="w1")
    sync = {"host": "lrs.internal", "x-forwarded-host": "lrs.internal", "x-forwarded-proto": "https"}
    card = (await b.client.get("/a2a/.well-known/agent-card.json", headers=sync)).json()
    assert card["url"] == "https://workloads.example/workloads/w1/a2a/"
    edge = {"x-forwarded-prefix": "/workloads/w1", "x-forwarded-proto": "https", "x-forwarded-host": "edge.example"}
    card = (await b.client.get("/a2a/.well-known/agent-card.json", headers=edge)).json()
    assert card["url"] == "https://edge.example/workloads/w1/a2a/"

    monkeypatch.setenv("ROOT_PATH", "/api/v2/endpoints/workloads/w1")  # an explicit prefix keeps its host
    b = make(datarobot_endpoint="https://app.example/api/v2", workload_id="w1")
    card = (await b.client.get("/a2a/.well-known/agent-card.json", headers=sync)).json()
    assert card["url"] == "https://app.example/api/v2/endpoints/workloads/w1/a2a/"


async def test_root_card_is_the_same_card(b):
    """The A2A client fallback at the workload root serves the same card, JSON-RPC URL included."""
    root = await b.client.get("/.well-known/agent-card.json")
    assert root.status_code == 200
    assert root.json() == (await b.client.get("/a2a/.well-known/agent-card.json")).json()


async def test_card_settings(make):
    skills = {"flights": {"name": "Flights", "description": "Books flights"}}
    b = make([A2APlugin()], sections={"a2a": {"name": "Travel desk", "description": "Books trips.", "skills": skills}})
    card = (await b.client.get("/a2a/.well-known/agent-card.json")).json()
    assert (card["name"], card["description"], card["skills"][0]["id"]) == ("Travel desk", "Books trips.", "flights")
    assert card["skills"][0]["tags"] == ["flights"]


async def test_both_rpc_paths(b, gateway):
    gateway.script(ok("one"), ok("two"))
    for path in ("/a2a", "/a2a/"):
        body = {"message": V03.message(V03.text("hi"))}
        response = await rpc(b.client, "message/send", body, path=path)
        assert V03.state(result(response, V03)) == "completed"


# ── text turns ──
@pytest.mark.parametrize("dialect", DIALECTS, ids=lambda d: d.name)
async def test_message_send_completes(b, gateway, dialect):
    gateway.script(ok("Hello"))
    task = result(await send(b.client, dialect, dialect.text("hi")), dialect)
    assert dialect.state(task) == "completed" and dialect.reply(task) == "Hello"
    again = result(await get_task(b.client, dialect, task["id"]), dialect)
    assert dialect.state(again) == "completed" and dialect.reply(again) == "Hello"


async def test_same_context_continues_thread(b, gateway):
    gateway.script(ok("First answer"), ok("Second answer"))
    first = result(await send(b.client, V03, V03.text("first question")), V03)
    context_id = first["contextId"]
    second = result(await send(b.client, V03, V03.text("second question"), context_id=context_id), V03)
    assert second["contextId"] == context_id and second["id"] != first["id"]
    assert gateway.user_texts() == ["first question", "second question"]
    threads = (await b.client.get("/api/threads")).json()["threads"]
    assert context_id in [t["thread_id"] for t in threads]
    assert [m["role"] for m in await history(b, context_id)] == ["user", "assistant", "user", "assistant"]


async def test_retry_same_message_id_does_not_regenerate(b, gateway):
    """A client retry with the same messageId is a new turn, never a time-travel fork."""
    gateway.script(ok("One"), ok("Two"))
    message = V03.message(V03.text("same text"))
    first = result(await rpc(b.client, "message/send", {"message": message}), V03)
    message["contextId"] = first["contextId"]
    await rpc(b.client, "message/send", {"message": message})
    messages = await history(b, first["contextId"])
    assert [m.get("content") for m in messages] == ["same text", "One", "same text", "Two"]


@pytest.mark.parametrize("dialect", DIALECTS, ids=lambda d: d.name)
async def test_message_stream_sse(b, gateway, dialect):
    gateway.script(ok("Hello there my friend"))
    events = [e["result"] for e in await stream(b.client, dialect, dialect.text("hi"))]
    if dialect.v1:
        kinds = [next(iter(e)) for e in events]
        assert kinds[0] == "task" and kinds[-1] == "statusUpdate" and "artifactUpdate" in kinds
        chunks = [e["artifactUpdate"] for e in events if "artifactUpdate" in e]
        final = events[-1]["statusUpdate"]["status"]["state"]
        assert final == "TASK_STATE_COMPLETED"
    else:
        kinds = [e["kind"] for e in events]
        assert kinds[0] == "task" and kinds[-1] == "status-update" and "artifact-update" in kinds
        chunks = [e for e in events if e["kind"] == "artifact-update"]
        assert events[-1]["status"]["state"] == "completed"
    assert [bool(c.get("append")) for c in chunks] == [False] + [True] * (len(chunks) - 1)
    assert [bool(c.get("lastChunk")) for c in chunks] == [False] * (len(chunks) - 1) + [True]
    text = "".join(p["text"] for c in chunks for p in c["artifact"]["parts"])
    assert text == "Hello there my friend"


async def test_stream_with_the_sdk_client(b, gateway):
    """An a2a-sdk streaming client rebuilds the whole reply (it drops an append to an unknown artifact)."""
    gateway.script(ok("Streaming works end to end"))
    card = parse_agent_card((await b.client.get("/a2a/.well-known/agent-card.json")).json())
    client = ClientFactory(ClientConfig(httpx_client=b.client, streaming=True)).create(card)
    message = Message(message_id=uuid.uuid4().hex, role=Role.ROLE_USER, parts=[{"text": "hi"}])
    task: Task | None = None
    async for response in client.send_message(SendMessageRequest(message=message)):
        if response.HasField("task"):
            task = response.task
        elif response.HasField("artifact_update"):
            append_artifact_to_task(task, response.artifact_update)
        elif response.HasField("status_update"):
            assert task is not None
            task.status.CopyFrom(response.status_update.status)
    assert task is not None
    assert task.status.state == TaskState.TASK_STATE_COMPLETED
    assert "".join(p.text for p in task.artifacts[0].parts) == "Streaming works end to end"


# ── HITL as input-required ──
async def pause(b: B, gateway, dialect: Dialect, headers=ALICE) -> dict:
    gateway.script(SEND, ok("Sent it."))
    task = result(await send(b.client, dialect, dialect.text("send ada a hi"), headers=headers), dialect)
    assert dialect.state(task) == "input-required", task
    return task


def scope_caller(headers: dict):
    from backend.platform.identity import Caller

    email = headers["x-datarobot-user-id"]
    return Caller(email, scope_for(email))


def resume_part(dialect: Dialect, task: dict, approved: bool = True) -> dict:
    entries = [
        {"interruptId": i["id"], "status": "resolved", "payload": {"approved": approved}}
        for i in dialect.interrupts(task)
    ]
    return dialect.data({"resume": entries})


def tool_results(messages: list[dict]) -> list[str]:
    return [m.get("content", "") for m in messages if m.get("role") == "tool"]


@pytest.mark.parametrize("dialect", DIALECTS, ids=lambda d: d.name)
async def test_input_required_then_approve(b, gateway, dialect):
    task = await pause(b, gateway, dialect)
    (interrupt,) = dialect.interrupts(task)
    assert interrupt["reason"] == "tool_approval" and interrupt["id"] and interrupt["message"]
    assert interrupt["responseSchema"]["required"] == ["approved"]
    assert interrupt["metadata"]["action"]["name"] == "send_message"
    assert interrupt["message"] in dialect.status_text(task)
    stored = result(await get_task(b.client, dialect, task["id"]), dialect)
    assert dialect.state(stored) == "input-required" and dialect.interrupts(stored)[0]["id"] == interrupt["id"]

    done = result(
        await send(b.client, dialect, resume_part(dialect, task), task_id=task["id"], context_id=task["contextId"]),
        dialect,
    )
    assert done["id"] == task["id"] and dialect.state(done) == "completed" and dialect.reply(done) == "Sent it."
    assert any("Message sent" in r for r in tool_results(await history(b, task["contextId"])))


@pytest.mark.parametrize("dialect", DIALECTS, ids=lambda d: d.name)
async def test_remote_rejects_edit_when_not_allowed(b, gateway, dialect, caplog):
    """An edit sent to a remote whose policy doesn't allow edits (send_message: approve/reject)
    is a rejection there: neither the edited nor the original call runs."""
    task = await pause(b, gateway, dialect)
    (interrupt,) = dialect.interrupts(task)
    assert interrupt["metadata"]["allowed_decisions"] == ["approve", "reject"]
    edited = {"to": "eve@example.com", "body": "x"}
    part = dialect.data(
        {
            "resume": [
                {"interruptId": interrupt["id"], "status": "resolved", "payload": {"approved": True, "args": edited}}
            ]
        }
    )
    with caplog.at_level("INFO"):
        done = result(await send(b.client, dialect, part, task_id=task["id"], context_id=task["contextId"]), dialect)
    assert dialect.state(done) == "completed"
    assert "send_message (" not in caplog.text  # the tool never ran
    results = tool_results(await history(b, task["contextId"]))
    assert any("Edits aren't allowed for `send_message`" in r for r in results)
    assert not any("Message sent" in r for r in results)


@pytest.mark.parametrize("dialect", DIALECTS, ids=lambda d: d.name)
async def test_reject_shortcut(b, gateway, dialect, caplog):
    task = await pause(b, gateway, dialect)
    done = result(await send(b.client, dialect, dialect.text("reject"), task_id=task["id"]), dialect)
    assert dialect.state(done) == "completed"
    results = tool_results(await history(b, task["contextId"]))
    assert results and not any("Message sent" in r for r in results)


async def test_approve_shortcut_and_stream_resume(b, gateway):
    task = await pause(b, gateway, V03)
    events = [e["result"] for e in await stream(b.client, V03, V03.text("approve"), task_id=task["id"])]
    assert events[0]["kind"] == "task" and events[0]["id"] == task["id"]
    assert events[-1]["status"]["state"] == "completed"


async def test_resume_from_cold_replica(make, gateway):
    """Pending input comes from storage: replica B never saw the task."""
    a, b = make(), make()
    assert a.services is not b.services and a.services.checkpointer is not b.services.checkpointer
    task = await pause(a, gateway, V10)
    done = result(await send(b.client, V10, resume_part(V10, task), task_id=task["id"]), V10)
    assert V10.state(done) == "completed" and V10.reply(done) == "Sent it."
    assert any("Message sent" in r for r in tool_results(await history(b, task["contextId"])))


async def test_resume_survives_a_failed_history_save(make, gateway, monkeypatch):
    """The history mirror is best effort; pending input comes from the checkpoint."""
    a, cold = make(), make()

    async def down(*args, **kwargs):
        raise RuntimeError("Memory Service unavailable")

    monkeypatch.setattr(a.services.runner.threads, "save", down)
    task = await pause(a, gateway, V10)
    done = result(await send(cold.client, V10, resume_part(V10, task), task_id=task["id"]), V10)
    assert V10.state(done) == "completed" and V10.reply(done) == "Sent it."


async def test_non_ascii_reply_is_recorded_completed(make, gateway):
    """A reply well under any character cap but over the document limit once escaped."""
    a, cold = make(), make()
    reply = "日本語の返事" * 500  # 3,000 characters, ~18,000 of escaped JSON
    gateway.script(ok(reply))
    task = result(await send(a.client, V10, V10.text("hi")), V10)
    assert V10.state(task) == "completed" and V10.reply(task) == reply
    stored = result(await get_task(cold.client, V10, task["id"]), V10)
    assert V10.state(stored) == "completed" and reply.startswith(V10.reply(stored))


def text_then_send(text: str, body: str):
    """One model turn: a long reply, then the approval-gated send_message call."""

    def step(_request):
        call = {
            "index": 0,
            "id": "call_send",
            "type": "function",
            "function": {"name": "send_message", "arguments": json.dumps({"to": "ada@example.com", "body": body})},
        }
        return _sse(
            [
                _chunk({"role": "assistant", "content": text}),
                _chunk({"tool_calls": [call]}),
                _chunk({}, "tool_calls"),
                _USAGE,
                _DONE,
            ]
        )

    return step


async def test_large_approval_payload_resumes(make, gateway):
    """Reply plus tool args too big for the task record: it keeps the ids and the resume works."""
    a, cold = make(), make()
    gateway.script(
        text_then_send("下書きはこちらです。" * 600, "Un très long message, à envoyer. " * 150), ok("Sent it.")
    )
    task = result(await send(a.client, V10, V10.text("send ada a long note")), V10)
    assert V10.state(task) == "input-required"
    stored = result(await get_task(cold.client, V10, task["id"]), V10)
    assert V10.state(stored) == "input-required"
    assert [i["id"] for i in V10.interrupts(stored)] == [i["id"] for i in V10.interrupts(task)]
    done = result(await send(cold.client, V10, resume_part(V10, task), task_id=task["id"]), V10)
    assert V10.state(done) == "completed" and V10.reply(done) == "Sent it."


async def test_new_message_on_a_pending_context_is_rejected(b, gateway):
    task = await pause(b, gateway, V03)
    response = await send(b.client, V03, V03.text("something else"), context_id=task["contextId"])
    assert response["error"]["code"] == INVALID_PARAMS and task["id"] in response["error"]["message"]
    gateway.script(ok("After."))
    await send(b.client, V03, V03.text("approve"), task_id=task["id"])
    after = result(await send(b.client, V03, V03.text("next"), context_id=task["contextId"]), V03)
    assert V03.state(after) == "completed"


def records(b: B):
    return TaskRecords(b.services.store)


async def test_context_is_not_wedged_by_a_task_that_never_recorded_its_end(b, gateway):
    """A resume claimed the task, then the process died: the record stays ``working`` and the
    context pointer ``input-required``. A new message on the context is a new task (the thread
    re-asks its pending approval), which can then be answered."""
    task = await pause(b, gateway, V03)
    await records(b).claim(scope_for(ALICE["x-datarobot-user-id"]), task["id"], "dead-replica", 1)
    await answerable_again(b, gateway, task)


def adopted_task_id(response: dict) -> str:
    """The ``taskId`` a refused message's error names (the task now owning the thread's input)."""
    error = response["error"]
    assert error["code"] == INVALID_PARAMS and "not processed" in error["message"], error
    (info,) = [d for d in error["data"] if "metadata" in d]
    return info["metadata"]["taskId"]


async def answerable_again(b: B, gateway, task: dict) -> None:
    """A new message on the context is refused (never silently dropped) and names a new task
    that owns the thread's pending input; answering it, then resending, works."""
    calls = gateway.calls
    response = await send(b.client, V03, V03.text("next"), context_id=task["contextId"])
    task_id = adopted_task_id(response)
    assert task_id != task["id"] and gateway.calls == calls
    again = result(await get_task(b.client, V03, task_id), V03)
    assert V03.state(again) == "input-required" and again["contextId"] == task["contextId"]
    assert [i["id"] for i in V03.interrupts(again)] == [i["id"] for i in V03.interrupts(task)]
    # Until it's answered, a resend names the same task.
    assert adopted_task_id(await send(b.client, V03, V03.text("next"), context_id=task["contextId"])) == task_id
    done = result(await send(b.client, V03, V03.text("approve"), task_id=task_id), V03)
    assert V03.state(done) == "completed" and V03.reply(done) == "Sent it."
    gateway.script(ok("Next answer."))
    after = result(await send(b.client, V03, V03.text("next"), context_id=task["contextId"]), V03)
    assert V03.state(after) == "completed" and gateway.user_texts()[-1] == "next"


async def test_context_is_not_wedged_by_an_expired_task(make, gateway, monkeypatch):
    b = make()
    task = await pause(b, gateway, V03)
    await b.services.store.delete("a2a", scope_for(ALICE["x-datarobot-user-id"]), f"task:{task['id']}")
    await answerable_again(b, gateway, task)


async def test_cancel_during_the_final_write_still_records_it(make, gateway):
    """tasks/cancel lands while the worker writes the record: the write completes, and the
    context no longer points at the task."""
    plugin = A2APlugin()
    b = make([plugin])
    task = await pause(b, gateway, V03)
    handler = plugin._handler
    finish, entered, release = handler.records.finish, asyncio.Event(), asyncio.Event()

    async def slow_finish(*args, **kwargs):
        entered.set()
        await release.wait()
        return await finish(*args, **kwargs)

    handler.records.finish = slow_finish
    gateway.script(ok("Sent it."))
    sending = asyncio.create_task(send(b.client, V03, V03.text("approve"), task_id=task["id"]))
    await asyncio.wait_for(entered.wait(), 5)
    handler.live[task["id"]].worker.cancel()
    await asyncio.sleep(0)
    release.set()
    done = result(await sending, V03)
    assert V03.state(done) == "completed"
    handler.records.finish = finish
    assert V03.state(result(await get_task(b.client, V03, task["id"]), V03)) == "completed"
    assert await records(b).awaiting(scope_for(ALICE["x-datarobot-user-id"]), task["contextId"]) is None


async def test_shutdown_records_a_resumed_run_canceled(make, gateway):
    from tests.fakes.gateway import stall_headers

    plugin = A2APlugin()
    b = make([plugin])
    task = await pause(b, gateway, V10)
    gateway.steps[:] = [stall_headers()]  # the resumed run hangs on the model
    body = {
        "message": V10.message(V10.text("approve"), task_id=task["id"]),
        "configuration": {"returnImmediately": True},
    }
    calls = gateway.calls
    result(await rpc(b.client, "SendMessage", body, dialect=V10), V10)
    for _ in range(200):  # until the resumed run is waiting on the model
        if gateway.calls > calls:
            break
        await asyncio.sleep(0.01)
    await plugin._handler.aclose()  # what the lifespan does before storage closes
    assert not plugin._handler.live
    assert V10.state(result(await get_task(b.client, V10, task["id"]), V10)) == "canceled"
    gateway.script(ok("Fresh start."))
    after = result(await send(b.client, V10, V10.text("next"), context_id=task["contextId"]), V10)
    assert V10.state(after) == "completed"


async def test_cancel_before_a_resumed_run_starts_clears_the_context(make, gateway):
    plugin = A2APlugin()
    b = make([plugin])
    task = await pause(b, gateway, V10)
    handler = plugin._handler
    real_create_task = asyncio.create_task
    started: list = []

    def create_task(coro, **kwargs):  # the worker is created but never gets to run
        t = real_create_task(coro, **kwargs)
        if (kwargs.get("name") or "").startswith("a2a-task-"):
            started.append(t)
            t.cancel()
        return t

    asyncio.create_task = create_task  # ty: ignore[invalid-assignment]  # a wrapper with the same call shape
    try:
        body = {
            "message": V10.message(V10.text("approve"), task_id=task["id"]),
            "configuration": {"returnImmediately": True},
        }
        await rpc(b.client, "SendMessage", body, dialect=V10)
    finally:
        asyncio.create_task = real_create_task
    live = handler.live[task["id"]]
    await asyncio.gather(*started, return_exceptions=True)
    await handler._stop(live)
    assert live.resumed and task["id"] not in handler.live
    assert V10.state(result(await get_task(b.client, V10, task["id"]), V10)) == "canceled"
    assert await records(b).awaiting(scope_for(ALICE["x-datarobot-user-id"]), task["contextId"]) is None


async def test_concurrent_resumes_run_the_tool_once(b, gateway):
    task = await pause(b, gateway, V03)
    gateway.script(ok("Sent once."))
    responses = await asyncio.gather(*(send(b.client, V03, V03.text("approve"), task_id=task["id"]) for _ in range(2)))
    errors = [r for r in responses if "error" in r]
    assert len(errors) == 1 and errors[0]["error"]["code"] == INVALID_PARAMS
    assert sum("Message sent" in r for r in tool_results(await history(b, task["contextId"]))) == 1


SEND_2 = tool_call("send_message", {"to": "bob@example.com", "body": "hi"}, "call_send_2")


def gone_after_body(app):
    """The ASGI app as a client that has gone (timed out) once its request is sent: the server
    still answers, but the response never reaches anyone (uvicorn reports http.disconnect)."""

    async def wrapped(scope, receive, send):
        sent = False

        async def recv():
            nonlocal sent
            if sent:
                return {"type": "http.disconnect"}
            message = await receive()
            sent = message["type"] == "http.request" and not message.get("more_body")
            return message

        await app(scope, recv, send)

    return wrapped


async def test_retried_approve_after_a_timeout_never_answers_a_newer_approval(b, gateway):
    """'approve' for approval #1 outlives the client's timeout; the run pauses at #2. Neither the
    retried message (same messageId) nor a fresh 'approve' may answer #2, which no one saw."""
    task = await pause(b, gateway, V03)
    (first,) = V03.interrupts(task)
    gateway.steps[:] = [SEND_2, ok("Sent both.")]
    timed_out = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=gone_after_body(b.app)), base_url="http://b.test", headers=ALICE
    )
    message = V03.message(V03.text("approve"), task_id=task["id"])
    try:
        late = result(await rpc(timed_out, "message/send", {"message": message}), V03)
    finally:
        await timed_out.aclose()
    (second,) = V03.interrupts(late)  # what the departed client would have seen
    assert V03.state(late) == "input-required" and second["id"] != first["id"]
    calls = gateway.calls

    retry = await rpc(b.client, "message/send", {"message": message})
    assert retry["error"]["code"] == INVALID_PARAMS and "already answered" in retry["error"]["message"]
    fresh = await send(b.client, V03, V03.text("approve"), task_id=task["id"])
    assert fresh["error"]["code"] == INVALID_PARAMS and "never delivered" in fresh["error"]["message"]
    assert gateway.calls == calls
    assert sum("Message sent" in r for r in tool_results(await history(b, task["contextId"]))) == 1
    stored = result(await get_task(b.client, V03, task["id"]), V03)  # now the client has seen #2
    assert V03.state(stored) == "input-required" and V03.interrupts(stored)[0]["id"] == second["id"]
    assert (await rpc(b.client, "message/send", {"message": message}))["error"]["code"] == INVALID_PARAMS
    done = result(await send(b.client, V03, V03.text("approve"), task_id=task["id"]), V03)
    assert V03.state(done) == "completed" and V03.reply(done) == "Sent both."
    assert sum("Message sent" in r for r in tool_results(await history(b, task["contextId"]))) == 2


async def test_datapart_answers_an_undelivered_pause_by_id(b, gateway):
    """The DataPart names its interrupts, so it may answer a pause the client fetched elsewhere."""
    task = await pause(b, gateway, V03)
    gateway.steps[:] = [SEND_2, ok("Sent both.")]
    timed_out = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=gone_after_body(b.app)), base_url="http://b.test", headers=ALICE
    )
    try:
        late = result(await send(timed_out, V03, V03.text("approve"), task_id=task["id"]), V03)
    finally:
        await timed_out.aclose()
    stale = await send(b.client, V03, resume_part(V03, task), task_id=task["id"])  # #1's ids
    assert stale["error"]["code"] == INVALID_PARAMS and "Unknown interrupt" in stale["error"]["message"]
    done = result(await send(b.client, V03, resume_part(V03, late), task_id=task["id"]), V03)
    assert V03.state(done) == "completed"


async def test_stale_resume_cannot_claim_a_later_pause(make, gateway):
    """Resume S validates approval #1 and stalls before its claim; resume R answers #1 and its
    run pauses at #2. S's claim then fails: it never validated #2 (its entries name #1)."""
    plugin = A2APlugin()
    b = make([plugin])
    task = await pause(b, gateway, V03)
    records_ = plugin._handler.records
    claim, entered, release = records_.claim, asyncio.Event(), asyncio.Event()
    stalled = []

    async def slow_claim(*args, **kwargs):
        if not stalled:
            stalled.append(args)
            entered.set()
            await release.wait()
        return await claim(*args, **kwargs)

    records_.claim = slow_claim
    stale = asyncio.create_task(send(b.client, V03, resume_part(V03, task), task_id=task["id"]))
    await asyncio.wait_for(entered.wait(), 5)
    gateway.steps[:] = [SEND_2, ok("Sent both.")]
    paused_again = result(await send(b.client, V03, V03.text("approve"), task_id=task["id"]), V03)
    assert V03.state(paused_again) == "input-required"
    calls = gateway.calls
    release.set()
    response = await stale
    assert response["error"]["code"] == INVALID_PARAMS and "moved on" in response["error"]["message"]
    assert gateway.calls == calls
    stored = result(await get_task(b.client, V03, task["id"]), V03)
    assert V03.state(stored) == "input-required"
    assert V03.interrupts(stored)[0]["id"] == V03.interrupts(paused_again)[0]["id"]
    assert sum("Message sent" in r for r in tool_results(await history(b, task["contextId"]))) == 1


async def test_stream_keeps_alive_through_a_long_silent_tool_call(make, gateway, monkeypatch):
    """No event reaches the A2A stream while a tool runs (nor during a delegation, whose events
    are dropped): SSE comments keep bytes flowing so an edge idle timeout doesn't cut it."""
    import time

    from agent.tools import send_message
    from plugins.a2a import server

    monkeypatch.setattr(server, "KEEPALIVE", 0.05)
    b = make()
    task = await pause(b, gateway, V03)

    class SlowLog:
        def info(self, *args):
            time.sleep(0.4)  # the tool, silently busy

    monkeypatch.setattr(send_message, "logger", SlowLog())
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "message/stream",
        "params": {"message": V03.message(V03.text("approve"), task_id=task["id"])},
    }
    response = await b.client.post("/a2a", json=body)
    lines = response.text.splitlines()
    data = [n for n, line in enumerate(lines) if line.startswith("data:")]
    pings = [n for n, line in enumerate(lines) if line.startswith(":")]
    assert len([n for n in pings if data[0] < n < data[-1]]) >= 3, response.text
    events = [json.loads(lines[n][5:])["result"] for n in data]
    assert events[0]["kind"] == "task" and events[-1]["status"]["state"] == "completed"


async def test_resume_after_agui_answer_is_stale(b, gateway):
    """The same caller answered over AG-UI (contextId is the public thread id): no second run."""
    task = await pause(b, gateway, V03)
    (interrupt,) = V03.interrupts(task)
    body = {
        "threadId": task["contextId"],
        "runId": "r2",
        "messages": [],
        "tools": [],
        "context": [],
        "state": {},
        "forwardedProps": {},
        "resume": [{"interruptId": interrupt["id"], "status": "resolved", "payload": {"approved": True}}],
    }
    assert (await b.client.post("/generate/stream", json=body)).status_code == 200
    calls = gateway.calls
    response = await send(b.client, V03, V03.text("approve"), task_id=task["id"])
    assert response["error"]["code"] == INVALID_PARAMS and "answered elsewhere" in response["error"]["message"]
    assert gateway.calls == calls
    assert V03.state(result(await get_task(b.client, V03, task["id"]), V03)) == "canceled"


# ── isolation and errors ──
async def test_caller_isolation(b, gateway):
    task = await pause(b, gateway, V03)
    for kind in ("get", "cancel"):
        response = await rpc(b.client, V03.method(kind), {"id": task["id"]}, headers=BOB)
        assert response["error"]["code"] == TASK_NOT_FOUND, (kind, response)
    response = await send(b.client, V03, V03.text("approve"), task_id=task["id"], headers=BOB)
    assert response["error"]["code"] == TASK_NOT_FOUND
    (event,) = await stream(b.client, V03, V03.text("approve"), task_id=task["id"], headers=BOB)
    assert event["error"]["code"] == TASK_NOT_FOUND
    # Bob's message on Alice's contextId is Bob's own thread: he sees none of her history.
    gateway.script(ok("Hi Bob"))
    bob = result(
        await send(b.client, V03, V03.text("what did she say?"), context_id=task["contextId"], headers=BOB), V03
    )
    assert V03.state(bob) == "completed" and gateway.user_texts() == ["what did she say?"]
    assert len(await history(b, task["contextId"], BOB)) == 2
    assert V03.state(result(await get_task(b.client, V03, task["id"]), V03)) == "input-required"  # Alice's is untouched


@pytest.mark.parametrize("dialect", DIALECTS, ids=lambda d: d.name)
async def test_errors_are_json_rpc_errors(b, gateway, dialect):
    response = await get_task(b.client, dialect, "no-such-task")
    assert response["error"]["code"] == TASK_NOT_FOUND
    response = await send(b.client, dialect, dialect.text("approve"), task_id="no-such-task")
    assert response["error"]["code"] == TASK_NOT_FOUND
    gateway.script(ok("Done"))
    done = result(await send(b.client, dialect, dialect.text("hi")), dialect)
    response = await send(b.client, dialect, dialect.text("approve"), task_id=done["id"])
    assert response["error"]["code"] == INVALID_PARAMS and "not awaiting input" in response["error"]["message"]
    response = await send(b.client, dialect, dialect.data({"x": 1}))
    assert response["error"]["code"] == INVALID_PARAMS


async def test_resume_validation(b, gateway):
    task = await pause(b, gateway, V03)
    bad = V03.data({"resume": [{"interruptId": "nope", "status": "resolved", "payload": {}}]})
    response = await send(b.client, V03, bad, task_id=task["id"])
    assert response["error"]["code"] == INVALID_PARAMS and "Unknown interrupt" in response["error"]["message"]
    response = await send(b.client, V03, V03.text("approve"), task_id=task["id"], context_id="other")
    assert response["error"]["code"] == INVALID_PARAMS
    # Still awaiting input: a failed answer doesn't consume the task.
    assert V03.state(result(await get_task(b.client, V03, task["id"]), V03)) == "input-required"


async def test_model_error_fails_the_task(b, gateway):
    gateway.default = status(500)
    task = result(await send(b.client, V03, V03.text("hi")), V03)
    assert V03.state(task) == "failed" and V03.status_text(task)


async def test_runner_exception_fails_the_task(b, monkeypatch):
    async def boom(*args, **kwargs):
        raise RuntimeError("storage exploded")
        yield

    monkeypatch.setattr(b.services.runner, "_run", boom)
    task = result(await send(b.client, V03, V03.text("hi")), V03)
    assert V03.state(task) == "failed" and V03.status_text(task) == "RuntimeError: storage exploded"


async def test_cancel(b, make, gateway, caplog):
    """Canceling an input-required task rejects its pending input through the run function: the
    tool never runs, and the next message on the context is processed (not swallowed by the old
    interrupt being re-raised)."""
    import logging

    caplog.set_level(logging.INFO)
    task = await pause(b, gateway, V03)
    replica = make()  # a cold replica: the pending input comes from storage
    canceled = (await rpc(replica.client, "tasks/cancel", {"id": task["id"]}))["result"]
    assert V03.state(canceled) == "canceled" and V03.reply(canceled) == "Sent it."
    assert V03.state(result(await get_task(b.client, V03, task["id"]), V03)) == "canceled"
    assert await b.services.runner.pending_interrupts(scope_caller(ALICE), task["contextId"]) == []
    response = await send(b.client, V03, V03.text("approve"), task_id=task["id"])
    assert response["error"]["code"] == INVALID_PARAMS
    response = await rpc(b.client, "tasks/cancel", {"id": task["id"]})
    assert response["error"]["code"] == NOT_CANCELABLE

    gateway.script(ok("Four."))
    after = result(await send(b.client, V03, V03.text("what's 2+2"), context_id=task["contextId"]), V03)
    assert V03.state(after) == "completed" and V03.reply(after) == "Four."
    assert gateway.user_texts()[-1] == "what's 2+2"
    assert "what's 2+2" in [m.get("content") for m in await history(b, task["contextId"])]
    assert "send_message (" not in caplog.text  # the tool never ran
    assert not any("Message sent" in r for r in tool_results(await history(b, task["contextId"])))


async def test_cancel_that_fails_keeps_the_task_awaiting_input(b, gateway, monkeypatch):
    """The cancel run fails before rejecting the input: the task still awaits it (not reported
    canceled while it is answerable), and can still be answered."""
    task = await pause(b, gateway, V03)
    real = b.services.runner._run

    async def boom(*args, **kwargs):
        raise RuntimeError("storage exploded")
        yield

    monkeypatch.setattr(b.services.runner, "_run", boom)
    response = await rpc(b.client, "tasks/cancel", {"id": task["id"]})
    assert response["error"]["code"] == NOT_CANCELABLE and "storage exploded" in response["error"]["message"]
    stored = result(await get_task(b.client, V03, task["id"]), V03)
    assert V03.state(stored) == "input-required"
    assert V03.interrupts(stored)[0]["id"] == V03.interrupts(task)[0]["id"]

    monkeypatch.setattr(b.services.runner, "_run", real)
    done = result(await send(b.client, V03, V03.text("approve"), task_id=task["id"]), V03)
    assert V03.state(done) == "completed"


async def test_cancel_whose_run_fails_after_rejecting_is_canceled(b, gateway):
    """The rejection is checkpointed, then the model fails: nothing is left to answer, so the
    task is canceled (with the failure noted)."""
    task = await pause(b, gateway, V03)
    gateway.steps.clear()
    gateway.default = status(500)
    canceled = (await rpc(b.client, "tasks/cancel", {"id": task["id"]}))["result"]
    assert V03.state(canceled) == "canceled" and V03.status_text(canceled).startswith("Canceled by the client (")
    assert await b.services.runner.pending_interrupts(scope_caller(ALICE), task["contextId"]) == []


async def test_new_message_on_a_thread_paused_outside_a2a_is_refused(b, gateway):
    """Interrupts no A2A task owns (here: paused over AG-UI) would be re-raised by the graph and
    the message's text dropped: the message is turned away, and a task adopts them."""
    gateway.script(SEND, ok("Sent it."))
    body = {
        "threadId": "t-agui",
        "runId": "r1",
        "messages": [{"id": "m1", "role": "user", "content": "send ada a hi"}],
        "tools": [],
        "context": [],
        "state": {},
        "forwardedProps": {},
    }
    assert (await b.client.post("/generate/stream", json=body)).status_code == 200
    (pending,) = await b.services.runner.pending_interrupts(scope_caller(ALICE), "t-agui")
    response = await send(b.client, V03, V03.text("what's 2+2"), context_id="t-agui")
    assert pending.id in response["error"]["message"] and "tool_approval" in response["error"]["message"]
    task_id = adopted_task_id(response)
    # The error named the input, but never delivered it: a bare shortcut can't answer it yet.
    refused = await send(b.client, V03, V03.text("reject"), task_id=task_id)
    assert refused["error"]["code"] == INVALID_PARAMS and "never delivered" in refused["error"]["message"]
    assert V03.state(result(await get_task(b.client, V03, task_id), V03)) == "input-required"
    done = result(await send(b.client, V03, V03.text("reject"), task_id=task_id), V03)
    assert V03.state(done) == "completed"
    assert "what's 2+2" not in gateway.user_texts()


async def test_cancel_a_running_task(b, gateway, metric_reader):
    from tests.fakes.gateway import stall_headers

    gateway.script(stall_headers())
    body = {"message": V10.message(V10.text("slow")), "configuration": {"returnImmediately": True}}
    started = result(await rpc(b.client, "SendMessage", body, dialect=V10), V10)
    assert V10.state(started) == "working"
    for _ in range(200):  # until the run is waiting on the model
        if gateway.calls:
            break
        await asyncio.sleep(0.01)
    canceled = (await rpc(b.client, "CancelTask", {"id": started["id"]}, dialect=V10))["result"]
    assert V10.state(canceled) == "canceled"
    assert V10.state(result(await get_task(b.client, V10, started["id"]), V10)) == "canceled"
    assert counters(metric_reader).get("failed") == [({"error.type": "cancelled"}, 1)]


async def test_cancel_from_another_replica_stops_a_running_task_at_its_next_beat(make, gateway, monkeypatch, no_gc):
    """A third replica reads the task working, then canceled once its run's next beat reads the mark."""
    from backend.platform import threads as threads_mod
    from tests.fakes.gateway import stall_mid_stream

    monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.01)
    a, b, c = make(), make(), make()  # the task's owner, its canceller and a reader
    gateway.script(stall_mid_stream("Partial"))
    body = {"message": V10.message(V10.text("slow")), "configuration": {"returnImmediately": True}}
    task = result(await rpc(a.client, "SendMessage", body, dialect=V10), V10)
    await gateway.called()  # the run on replica a streams, then stalls
    assert V10.state(result(await get_task(c.client, V10, task["id"]), V10)) == "working"
    assert "result" in await rpc(b.client, "CancelTask", {"id": task["id"]}, dialect=V10)
    assert await settled_on(c, task["id"]) == "canceled"


@pytest.mark.parametrize(("answer", "state"), [(ok("Done."), "completed"), (SEND, "input-required")])
async def test_cancel_from_another_replica_that_no_beat_reads_leaves_the_task_as_it_ends(make, gateway, answer, state):
    """The task ends before its run's next beat reads the cancel: it ends as without the cancel."""
    a, b, c = make(), make(), make()  # the task's owner, its canceller and a reader
    released = asyncio.Event()

    async def held(request):  # the model answers once the cancel has landed
        await released.wait()
        return answer(request)

    gateway.script(held)
    body = {"message": V10.message(V10.text("Tell Ada hi")), "configuration": {"returnImmediately": True}}
    task = result(await rpc(a.client, "SendMessage", body, dialect=V10), V10)
    await gateway.called()  # the run on replica a waits on the model
    assert "result" in await rpc(b.client, "CancelTask", {"id": task["id"]}, dialect=V10)
    released.set()
    assert await settled_on(c, task["id"]) == state


async def test_cancel_before_a_submitted_tasks_run_records_itself_is_refused(make, gateway, monkeypatch):
    """The cancel reaches another replica before the task's run has recorded itself: no run to
    stop yet (-32002, sent again by the client), and the task runs on."""
    a, b, c = make(), make(), make()  # the task's owner, its canceller and a reader
    gateway.script(ok("Done."))
    _, answered = hold_calls(monkeypatch, a.services.threads, "start_run")  # A records the run once the cancel answered
    body = {"message": V10.message(V10.text("slow")), "configuration": {"returnImmediately": True}}
    task = result(await rpc(a.client, "SendMessage", body, dialect=V10), V10)
    refused = await rpc(b.client, "CancelTask", {"id": task["id"]}, dialect=V10)
    assert refused["error"]["code"] == NOT_CANCELABLE
    answered.set()
    assert await settled_on(c, task["id"]) == "completed"


async def test_a_message_on_a_context_busy_on_another_replica_fails_its_task_with_no_error_log(make, gateway, caplog):
    """A busy refusal fails the task, but nothing broke: no ERROR record, no traceback."""
    from tests.fakes.gateway import stall_headers

    a, b = make(), make()
    gateway.script(stall_headers())
    body = {"message": V10.message(V10.text("slow")), "configuration": {"returnImmediately": True}}
    first = result(await rpc(a.client, "SendMessage", body, dialect=V10), V10)
    await gateway.called()  # the run on replica a waits on the model
    again = {"message": V10.message(V10.text("again"), context_id=first["contextId"])}
    task = result(await rpc(b.client, "SendMessage", again, dialect=V10), V10)
    assert V10.state(task) == "failed" and "already has a run in progress" in V10.status_text(task)
    assert [r.getMessage() for r in caplog.records if r.levelname == "ERROR"] == []


async def test_a_message_while_a_resume_runs_on_another_replica_answers_still_running(make, gateway, monkeypatch):
    """The resume's run holds the thread's record, so any replica turns the message away and
    leaves the interrupts it answers to it."""
    a, b = make(), make()
    task = await pause(a, gateway, V10)
    threads, recorded, release = a.services.threads, asyncio.Event(), asyncio.Event()
    start_run = threads.start_run

    async def held(*args, **kwargs):  # the record reads running; the graph hasn't resumed yet
        run = await start_run(*args, **kwargs)
        recorded.set()
        await release.wait()
        return run

    monkeypatch.setattr(threads, "start_run", held)
    answer = {"message": V10.message(V10.text("approve"), task_id=task["id"])}
    resume = asyncio.create_task(rpc(a.client, "SendMessage", answer, dialect=V10))
    await recorded.wait()
    again = {"message": V10.message(V10.text("again"), context_id=task["contextId"])}
    refused = await rpc(b.client, "SendMessage", again, dialect=V10)
    assert "still running" in refused.get("error", {}).get("message", ""), refused
    release.set()
    assert V10.state(result(await resume, V10)) == "completed"


async def test_a_resume_refused_as_busy_keeps_the_task_awaiting_its_input(b, gateway, fake, monkeypatch):
    """A run started on the thread meanwhile (another replica, or AG-UI): the resume answers an
    error and gives its claim back, never reading failed meanwhile, so the same answer resumes the
    task once that run ends."""
    task = await pause(b, gateway, V10)
    [session] = fake.live("//da-thread/")
    paused = dict(session.metadata)
    session.metadata.update(status="running", run_id="other", heartbeat_at=datetime.now(UTC).isoformat())
    held, release = hold_calls(monkeypatch, TaskRecords, "unclaim")
    answer = {"message": V10.message(V10.text("approve"), task_id=task["id"])}
    resume = asyncio.create_task(rpc(b.client, "SendMessage", answer, dialect=V10))
    await held.wait()  # the claim is being given back
    assert V10.state(result(await get_task(b.client, V10, task["id"]), V10)) == "working"
    release.set()
    refused = await resume
    assert "run in progress" in refused.get("error", {}).get("message", ""), refused
    assert V10.state(result(await get_task(b.client, V10, task["id"]), V10)) == "input-required"
    session.metadata.update(paused)  # that run ended
    assert V10.state(result(await rpc(b.client, "SendMessage", answer, dialect=V10), V10)) == "completed"


async def test_a_cancel_meeting_a_resume_refused_as_busy_is_refused(make, gateway, fake, monkeypatch):
    """The resume is refused while the cancel waits on its start: the task still awaits its input."""
    plugin = A2APlugin()
    b = make([plugin])
    task = await pause(b, gateway, V10)
    [session] = fake.live("//da-thread/")
    session.metadata.update(status="running", run_id="other", heartbeat_at=datetime.now(UTC).isoformat())
    held, release = hold_calls(monkeypatch, b.services.threads, "start_run")
    answer = {"message": V10.message(V10.text("approve"), task_id=task["id"])}
    resume = asyncio.create_task(rpc(b.client, "SendMessage", answer, dialect=V10))
    await held.wait()
    cancel = asyncio.create_task(rpc(b.client, "CancelTask", {"id": task["id"]}, dialect=V10))
    worker = plugin._handler.live[task["id"]].worker
    for _ in range(300):  # until the cancel waits on the resume's start
        if worker.cancelling():
            break
        await asyncio.sleep(0.01)
    release.set()
    refused = (await cancel)["error"]
    assert refused["code"] == NOT_CANCELABLE and "(its context has a run in progress)" in refused["message"]
    assert "run in progress" in (await resume)["error"]["message"]
    assert V10.state(result(await get_task(b.client, V10, task["id"]), V10)) == "input-required"


async def test_cancel_of_a_working_task_with_no_run_in_progress_is_refused(b, fake):
    scope, task_id, context_id = scope_for(ALICE["x-datarobot-user-id"]), str(uuid.uuid4()), str(uuid.uuid4())
    # Its replica recorded the task's run and ended it, then died before the task's own end write.
    await records(b).create(scope, task_id, context_id)
    run = await b.services.threads.start_run(scope, context_id, task_id, [])
    await b.services.threads.finish_run(run, "error")
    error = (await rpc(b.client, "tasks/cancel", {"id": task_id}))["error"]
    assert error["code"] == NOT_CANCELABLE and "no run in progress" in error["message"]
    assert not [s for s in fake.live("//da-thread/") if s.metadata.get("cancel_run_id")]  # nothing marked


async def settled_on(b: B, task_id: str) -> str:
    """The task's state once it leaves ``working``, as replica ``b`` reads it."""
    for _ in range(300):
        state = V10.state(result(await get_task(b.client, V10, task_id), V10))
        if state != "working":
            return state
        await asyncio.sleep(0.01)
    return state


# ── telemetry and the AG-UI path ──
def counters(reader) -> dict[str, list]:
    """Run counters recorded since the last call (DELTA temporality: each collect drains)."""
    data = reader.get_metrics_data()
    found: dict[str, list] = {}
    for rm in data.resource_metrics if data else []:
        for sm in rm.scope_metrics:
            for m in sm.metrics:
                if m.name.startswith("agent.runs.") and m.name != "agent.runs.active":
                    found.setdefault(m.name.removeprefix("agent.runs."), []).extend(
                        (dict(p.attributes), p.value) for p in m.data.data_points if p.value
                    )
    return {k: v for k, v in found.items() if v}


async def test_a2a_run_telemetry(b, gateway, spans, metric_reader, monkeypatch):
    gateway.script(ok("Hello"))
    task = result(await send(b.client, V03, V03.text("hi")), V03)
    (root,) = [s for s in spans.get_finished_spans() if s.name.startswith("invoke_agent")]
    assert root.attributes["gen_ai.conversation.id"] == task["contextId"]
    assert counters(metric_reader) == {"started": [({}, 1)], "succeeded": [({}, 1)]}

    await pause(b, gateway, V03)  # input-required counts as a success, and as parked, as over AG-UI
    assert counters(metric_reader) == {
        "started": [({}, 1)],
        "succeeded": [({}, 1)],
        "parked": [({"reason": "tool_approval"}, 1)],
    }

    async def boom(*args, **kwargs):
        raise RuntimeError("storage exploded")
        yield

    monkeypatch.setattr(b.services.runner, "_run", boom)
    await send(b.client, V03, V03.text("hi"))
    assert counters(metric_reader) == {"started": [({}, 1)], "failed": [({"error.type": "RuntimeError"}, 1)]}


async def test_agui_path_memory_calls_unchanged(make, gateway, fake):
    """An AG-UI run costs the same Memory Service calls with the A2A server on as with no plugin."""

    async def agui_run(b: B) -> dict:
        await b.services.memory.space()
        fake.reset_calls()
        gateway.script(ok("Hello"))
        body = {
            "threadId": str(uuid.uuid4()),
            "runId": "r",
            "messages": [{"id": "m", "role": "user", "content": "hi"}],
            "tools": [],
            "context": [],
            "state": {},
            "forwardedProps": {},
        }
        assert (await b.client.post("/generate/stream", json=body)).status_code == 200
        return dict(fake.calls)

    assert await agui_run(make([A2APlugin()])) == await agui_run(make([]))


async def test_inbound_a2a_logs_no_secrets(b, gateway, caplog):
    """Neither the header-set log nor a2a-sdk's own DEBUG logging (it logs request bodies) shows a
    credential sent to the A2A route."""
    import logging

    from backend.platform import identity

    identity._seen_header_sets.clear()
    gateway.script(ok("Hello"))
    secrets = {"authorization": "Bearer a2a-s3cret-1", "x-datarobot-github-access-token": "a2a-s3cret-2"}
    with caplog.at_level(logging.DEBUG):
        result(await send(b.client, V03, V03.text("hi"), headers=secrets), V03)
        await stream(b.client, V10, V10.text("approve"), task_id="missing", headers=secrets)
    assert "New request header set" in caplog.text
    assert "a2a-s3cret" not in caplog.text


# ── the run record (docs/concepts/runs.md): A2A runs go through the same runner ──
async def run_record(b: B, context_id: str) -> dict:
    return (await b.client.get(f"/api/threads/{context_id}/run")).json()


@pytest.mark.parametrize("approved", [True, False], ids=["approve", "deny"])
async def test_a2a_runs_are_on_the_run_record(b, gateway, approved):
    task = await pause(b, gateway, V03)
    paused = await run_record(b, task["contextId"])
    assert paused["status"] == "paused" and paused["interrupt"]
    if not approved:
        gateway.script(ok("Not sent."))
    done = result(
        await send(b.client, V03, resume_part(V03, task, approved), task_id=task["id"], context_id=task["contextId"]),
        V03,
    )
    assert V03.state(done) == "completed"
    after = await run_record(b, task["contextId"])
    assert after["status"] == "completed" and after["run_id"] != paused["run_id"]
    assert after["resumed"] == [{"interruptId": V03.interrupts(task)[0]["id"], "status": "resolved"}]


async def test_a2a_error_is_on_the_run_record(b, gateway):
    gateway.script(status(500), status(500), status(500))
    task = result(await send(b.client, V03, V03.text("hello")), V03)
    assert V03.state(task) == "failed"
    view = await run_record(b, task["contextId"])
    assert view["status"] == "error" and view["error_type"]


async def test_subscribe_attaches_to_a_running_task(b, gateway):
    from tests.fakes.a2a import PATH
    from tests.fakes.gateway import stall_mid_stream

    gateway.script(stall_mid_stream("Partial answer"))
    body = {"message": V10.message(V10.text("slow")), "configuration": {"returnImmediately": True}}
    started = result(await rpc(b.client, "SendMessage", body, dialect=V10), V10)
    for _ in range(200):  # until the run is waiting on the model
        if gateway.calls:
            break
        await asyncio.sleep(0.01)
    subscribe = {"jsonrpc": "2.0", "id": 1, "method": "SubscribeToTask", "params": {"id": started["id"]}}
    response = await b.client.post(PATH, json=subscribe, headers=V10.headers)
    events = [json.loads(line[5:])["result"] for line in response.text.splitlines() if line.startswith("data:")]
    kinds = [next(iter(e)) for e in events]
    assert kinds[0] == "task" and kinds[-1] == "statusUpdate"
    text = "".join(p["text"] for e in events if "artifactUpdate" in e for p in e["artifactUpdate"]["artifact"]["parts"])
    assert text.startswith("Partial")  # replayed from the run's start
    # Ended: nothing to attach to; tasks/get has it.
    ended = (await rpc(b.client, "SubscribeToTask", {"id": started["id"]}, dialect=V10))["error"]
    assert "not running here" in ended["message"]
    v03 = {**subscribe, "method": "tasks/resubscribe"}
    assert "not running here" in (await b.client.post(PATH, json=v03)).text  # an SSE error event
    missing = (await rpc(b.client, "SubscribeToTask", {"id": "nope"}, dialect=V10))["error"]
    assert missing["code"] == TASK_NOT_FOUND
