"""A2A test helpers: JSON-RPC calls in both wire dialects (v0.3 ``message/send``, v1.0
``SendMessage``), an SSE reader, and a scripted stub A2A server for client tests."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx
from a2a.server.request_handlers import RequestHandler
from a2a.server.request_handlers.response_helpers import agent_card_to_dict
from a2a.server.routes import create_jsonrpc_routes
from a2a.types import Message, Task, TaskState, TaskStatus
from a2a.utils.errors import TaskNotCancelableError, TaskNotFoundError, UnsupportedOperationError
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from plugins.a2a.server import CardConfig, agent_card
from plugins.a2a.translate import (
    INTERRUPTS_KEY,
    agent_message,
    data_part,
    data_parts,
    part_data,
    text_of,
    text_part,
)

PATH = "/a2a"


@dataclass(frozen=True)
class Dialect:
    """One A2A JSON-RPC wire dialect, as an external client would speak it."""

    name: str

    @property
    def v1(self) -> bool:
        return self.name == "v1.0"

    @property
    def headers(self) -> dict[str, str]:
        return {"A2A-Version": "1.0"} if self.v1 else {}

    def method(self, kind: str) -> str:
        v1 = {"send": "SendMessage", "stream": "SendStreamingMessage", "get": "GetTask", "cancel": "CancelTask"}
        v03 = {"send": "message/send", "stream": "message/stream", "get": "tasks/get", "cancel": "tasks/cancel"}
        return (v1 if self.v1 else v03)[kind]

    def text(self, text: str) -> dict[str, Any]:
        return {"text": text} if self.v1 else {"kind": "text", "text": text}

    def data(self, data: dict[str, Any]) -> dict[str, Any]:
        return {"data": data} if self.v1 else {"kind": "data", "data": data}

    def message(self, *parts: dict[str, Any], context_id: str | None = None, task_id: str | None = None) -> dict:
        msg: dict[str, Any] = {
            "messageId": uuid.uuid4().hex,
            "role": "ROLE_USER" if self.v1 else "user",
            "parts": list(parts),
        }
        if not self.v1:
            msg["kind"] = "message"
        if context_id:
            msg["contextId"] = context_id
        if task_id:
            msg["taskId"] = task_id
        return msg

    def task(self, result: dict[str, Any]) -> dict[str, Any]:
        """The Task in a send result (v1.0 wraps it in ``task``)."""
        return result.get("task", result) if self.v1 else result

    def state(self, task: dict[str, Any]) -> str:
        state = task["status"]["state"]
        return state.removeprefix("TASK_STATE_").lower().replace("_", "-") if self.v1 else state

    def status_parts(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        return ((task["status"].get("message") or {}).get("parts")) or []

    def interrupts(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        for part in self.status_parts(task):
            data = part.get("data")
            if isinstance(data, dict) and INTERRUPTS_KEY in data:
                return data[INTERRUPTS_KEY]
        return []

    def status_text(self, task: dict[str, Any]) -> str:
        return "\n".join(p["text"] for p in self.status_parts(task) if "text" in p)

    def reply(self, task: dict[str, Any]) -> str:
        return "".join(p.get("text", "") for a in task.get("artifacts") or [] for p in a["parts"])


V03, V10 = Dialect("v0.3"), Dialect("v1.0")
DIALECTS = [V03, V10]


async def rpc(
    client: httpx.AsyncClient,
    method: str,
    params: dict,
    *,
    headers: dict | None = None,
    dialect: Dialect = V03,
    path: str = PATH,
) -> dict[str, Any]:
    body = {"jsonrpc": "2.0", "id": uuid.uuid4().hex, "method": method, "params": params}
    response = await client.post(path, json=body, headers={**dialect.headers, **(headers or {})})
    assert response.status_code == 200, response.text
    return response.json()


async def send(client, dialect: Dialect, *parts, context_id=None, task_id=None, headers=None) -> dict[str, Any]:
    """``message/send`` (or ``SendMessage``); returns the JSON-RPC response (``result`` or ``error``)."""
    params = {"message": dialect.message(*parts, context_id=context_id, task_id=task_id)}
    return await rpc(client, dialect.method("send"), params, headers=headers, dialect=dialect)


async def stream(client, dialect: Dialect, *parts, context_id=None, task_id=None, headers=None) -> list[dict]:
    """``message/stream`` (or ``SendStreamingMessage``): the SSE ``data`` objects in order."""
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": dialect.method("stream"),
        "params": {"message": dialect.message(*parts, context_id=context_id, task_id=task_id)},
    }
    response = await client.post(PATH, json=body, headers={**dialect.headers, **(headers or {})})
    if response.headers.get("content-type", "").startswith("application/json"):
        return [response.json()]
    return [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]


async def get_task(client, dialect: Dialect, task_id: str, headers=None) -> dict[str, Any]:
    return await rpc(client, dialect.method("get"), {"id": task_id}, headers=headers, dialect=dialect)


# ── a scripted stub A2A server (the remote, for client tests) ──
@dataclass
class StubA2AServer(RequestHandler):
    """Answers each SendMessage with the next scripted step: ``("completed", text)``,
    ``("input-required", [interrupt dicts])``, ``("failed", text)``, ``("working", text)`` (then
    ``completed`` on GetTask), ``("stuck", text)`` (``working`` until cancelled), or an exception
    to raise. Records every received message and the
    Authorization header of every call."""

    script: list[Any] = field(default_factory=list)
    received: list[Message] = field(default_factory=list)
    auth: list[str | None] = field(default_factory=list)
    tasks: dict[str, Task] = field(default_factory=dict)
    description: str = "A stub remote agent."
    card_auth: str | None = None  # Authorization the card route requires (401 otherwise)
    card_hits: list[str | None] = field(default_factory=list)  # Authorization of each card request
    advertise: str | None = None  # base URL the card advertises, instead of the one it is served at
    canceled: list[str] = field(default_factory=list)  # task ids of every CancelTask
    cancel_hangs: bool = False  # CancelTask never answers
    xaa: Any = None  # core.xaa.FlowParams: the card advertises XAA
    reject_rpc: int = 0  # this many JSON-RPC posts are answered 401

    def _next(self) -> Any:
        return self.script.pop(0) if self.script else ("completed", "pong")

    async def on_message_send(self, params, context):
        message = params.message
        self.received.append(message)
        self.auth.append(context.state.get("headers", {}).get("authorization"))
        step = self._next()
        if isinstance(step, BaseException):
            raise step
        kind, value = step
        task_id = message.task_id or uuid.uuid4().hex
        context_id = message.context_id or uuid.uuid4().hex
        task = Task(id=task_id, context_id=context_id)
        if kind == "input-required":
            msg = agent_message(
                [text_part("Need input"), data_part({INTERRUPTS_KEY: value})], task_id=task_id, context_id=context_id
            )
            task.status.CopyFrom(TaskStatus(state=TaskState.TASK_STATE_INPUT_REQUIRED, message=msg))
        elif kind == "question":  # input-required with no DataPart: a plain-text question
            msg = agent_message([text_part(value)], task_id=task_id, context_id=context_id)
            task.status.CopyFrom(TaskStatus(state=TaskState.TASK_STATE_INPUT_REQUIRED, message=msg))
        elif kind == "stuck":
            task.status.CopyFrom(TaskStatus(state=TaskState.TASK_STATE_WORKING))
            self.tasks[task_id] = task
        elif kind in ("completed", "working"):
            from a2a.types import Artifact

            task.status.CopyFrom(
                TaskStatus(
                    state=TaskState.TASK_STATE_COMPLETED if kind == "completed" else TaskState.TASK_STATE_WORKING
                )
            )
            if kind == "completed":
                task.artifacts.append(Artifact(artifact_id="reply", parts=[text_part(value)]))
            else:
                done = Task(id=task_id, context_id=context_id, status=TaskStatus(state=TaskState.TASK_STATE_COMPLETED))
                done.artifacts.append(Artifact(artifact_id="reply", parts=[text_part(value)]))
                self.tasks[task_id] = done
        else:
            state = {
                "failed": TaskState.TASK_STATE_FAILED,
                "rejected": TaskState.TASK_STATE_REJECTED,
                "auth-required": TaskState.TASK_STATE_AUTH_REQUIRED,
            }[kind]
            msg = agent_message([text_part(value)], task_id=task_id, context_id=context_id)
            task.status.CopyFrom(TaskStatus(state=state, message=msg))
        return task

    async def on_get_task(self, params, context):
        if params.id not in self.tasks:
            raise TaskNotFoundError
        return self.tasks[params.id]

    def resumes(self) -> list[Any]:
        """The ``resume`` DataParts the stub received, in order."""
        return [d for m in self.received for d in data_parts(m) if isinstance(d, dict) and "resume" in d]

    def texts(self) -> list[str]:
        return [text_of(m) for m in self.received]

    async def on_message_send_stream(self, params, context):
        raise UnsupportedOperationError
        yield

    async def on_cancel_task(self, params, context):
        self.canceled.append(params.id)
        if self.cancel_hangs:
            await asyncio.Event().wait()
        task = self.tasks.get(params.id)
        if task is not None and task.status.state != TaskState.TASK_STATE_WORKING:
            raise TaskNotCancelableError
        canceled = Task(
            id=params.id,
            context_id=task.context_id if task else "",
            status=TaskStatus(state=TaskState.TASK_STATE_CANCELED),
        )
        self.tasks[params.id] = canceled
        return canceled

    async def on_list_tasks(self, params, context):
        raise UnsupportedOperationError

    async def on_create_task_push_notification_config(self, params, context):
        raise UnsupportedOperationError

    async def on_get_task_push_notification_config(self, params, context):
        raise UnsupportedOperationError

    async def on_list_task_push_notification_configs(self, params, context):
        raise UnsupportedOperationError

    async def on_delete_task_push_notification_config(self, params, context):
        raise UnsupportedOperationError

    async def on_subscribe_to_task(self, params, context):
        raise UnsupportedOperationError
        yield

    async def on_get_extended_agent_card(self, params, context):
        raise UnsupportedOperationError

    def app(self, base: str = "http://remote.test") -> Any:
        card = agent_card(
            CardConfig("stub", self.description, [{"id": "echo"}], xaa=self.xaa), (self.advertise or base) + PATH
        )

        async def card_route(request):
            self.card_hits.append(request.headers.get("authorization"))
            if self.card_auth and request.headers.get("authorization") != self.card_auth:
                return JSONResponse({"detail": "unauthorized"}, status_code=401)
            return JSONResponse(agent_card_to_dict(card))

        routes = [Route(PATH + "/.well-known/agent-card.json", card_route), *create_jsonrpc_routes(self, PATH)]
        app = Starlette(routes=routes)

        async def rejecting(scope, receive, send):
            if scope["type"] == "http" and scope["method"] == "POST" and self.reject_rpc > 0:
                self.reject_rpc -= 1
                await JSONResponse({"detail": "unauthorized"}, status_code=401)(scope, receive, send)
                return
            await app(scope, receive, send)

        return rejecting


def sync_transport(app) -> httpx.BaseTransport:
    """A sync transport into an ASGI app (for the startup card fetch)."""
    from starlette.testclient import TestClient

    client = TestClient(app)

    def handle(request: httpx.Request) -> httpx.Response:
        response = client.request(
            request.method, request.url.raw_path.decode(), headers=dict(request.headers), content=request.content
        )
        return httpx.Response(response.status_code, headers=response.headers, content=response.content)

    return httpx.MockTransport(handle)


__all__ = [
    "DIALECTS",
    "V03",
    "V10",
    "Dialect",
    "StubA2AServer",
    "get_task",
    "part_data",
    "rpc",
    "send",
    "stream",
    "sync_transport",
]
