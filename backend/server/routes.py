"""HTTP routes: AG-UI and OpenAI-compatible agent endpoints, thread-list and user-settings APIs, and the
assistant-ui SPA."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator
from html import escape as html_escape
from pathlib import Path
from typing import Any

from ag_ui.core import BaseEvent, RunAgentInput
from ag_ui.encoder import EventEncoder
from fastapi import APIRouter, Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field, ValidationError

from core.storage import DocStore, RunBusy, ThreadStore

from ..config import Settings
from ..platform.doc_store import DocTooLarge
from ..platform.identity import current_caller, current_scope, whoami
from ..platform.memory import MemoryContext
from ..platform.threads import thread_key
from . import completions
from .live import ShuttingDown
from .runs import AgentRunner
from .user_settings import DOC_ID as SETTINGS_DOC
from .user_settings import NAMESPACE as SETTINGS_NS
from .user_settings import UserSettings, effective, finalize, normalize_patch

logger = logging.getLogger(__name__)

KEEPALIVE_SECONDS = 15
# A title is one document of at most 15,000 characters of JSON, where a character can take 12 (an emoji, escaped).
MAX_TITLE_CHARS = 1_000


class CreateThread(BaseModel):
    thread_id: str
    title: str | None = Field(default=None, max_length=MAX_TITLE_CHARS)


class RenameThread(BaseModel):
    title: str = Field(max_length=MAX_TITLE_CHARS)


class CancelRun(BaseModel):
    run_id: str = ""


def threads_router(threads: ThreadStore, runner: AgentRunner) -> APIRouter:
    """Thread list API (backs assistant-ui's RemoteThreadListAdapter)."""
    router = APIRouter(prefix="/api/threads")

    @router.get("")
    async def list_threads() -> dict[str, Any]:
        return {"threads": await threads.list_threads(current_scope())}

    @router.post("")
    async def create_thread(body: CreateThread) -> dict[str, Any]:
        return await threads.ensure_thread(current_scope(), body.thread_id, body.title)

    @router.get("/{thread_id}/messages")
    async def thread_messages(thread_id: str) -> dict[str, Any]:
        return await threads.history(current_scope(), thread_id)

    @router.get("/{thread_id}/run")
    async def thread_run(thread_id: str) -> dict[str, Any]:
        """The thread's run record (docs/concepts/runs.md): poll it for a run's status."""
        record = await threads.run_record(current_scope(), thread_id)
        if record is None:
            raise HTTPException(404, "Thread not found")
        return record

    @router.get("/{thread_id}/run/events")
    async def thread_run_events(thread_id: str, request: Request, after: int | None = None) -> StreamingResponse:
        """The thread's latest run as AG-UI events, then live until it ends. From its start, or
        from where a reconnecting client left off (``_after``). A run live in this process
        streams from memory; otherwise from its event log, on any replica."""
        events = await runner.stream(current_caller(), thread_id, _after(request, after))
        if events is None:
            raise HTTPException(404, "Thread not found or it has no run")
        return _agui_stream(events, request)

    @router.post("/{thread_id}/run/cancel")
    async def cancel_thread_run(thread_id: str, body: CancelRun | None = None):
        """Stop the thread's run: at once when it is an AG-UI run live here (200), else through
        its record, at its next heartbeat on the replica running it (202; A2A and
        chat-completions runs too, even on this replica). A ``run_id`` names the run, so no other
        run is stopped; one not recorded yet answers 404."""
        caller = current_caller()
        live = runner.live.get(caller, thread_id)
        run_id = body.run_id if body else ""
        if live is not None and run_id in ("", live.run_id) and await runner.live.cancel(caller, thread_id):
            if not isinstance(live.error, RunBusy):  # a start the record refused stopped nothing
                return {"cancelled": True}
        if await threads.request_cancel(caller.scope, thread_id, run_id):
            return JSONResponse({"cancel_requested": True}, status_code=202)
        raise HTTPException(404, "No run in progress on this thread")

    @router.patch("/{thread_id}")
    async def rename_thread(thread_id: str, body: RenameThread) -> dict[str, Any]:
        if not await threads.rename(current_scope(), thread_id, body.title):
            raise HTTPException(404, "Thread not found")
        return {"ok": True}

    @router.delete("/{thread_id}")
    async def delete_thread(thread_id: str) -> dict[str, Any]:
        return {"deleted": await runner.delete_thread(current_caller(), thread_id)}

    return router


def settings_router(store: DocStore, model: type[UserSettings] = UserSettings) -> APIRouter:
    """Per-user settings: GET the effective settings, PATCH an RFC 7386 merge patch.

    ``model`` is a test seam (see ``user_settings``), not a plugin settings-fields hook.
    """
    router = APIRouter(prefix="/api/settings")

    @router.get("")
    async def read_user_settings() -> dict[str, Any]:
        return effective(await store.get(SETTINGS_NS, current_scope(), SETTINGS_DOC), model).model_dump()

    @router.patch("")
    async def patch_user_settings(changes: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            changes = normalize_patch(changes, model)
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            doc = await store.patch(
                SETTINGS_NS, current_scope(), SETTINGS_DOC, changes, finalize=lambda d: finalize(d, model)
            )
        except DocTooLarge as exc:  # a ValueError: caught first
            raise HTTPException(413, str(exc)) from exc
        except ValidationError as exc:  # the merged document, from finalize
            raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return effective(doc, model).model_dump()

    return router


_DONE = object()


async def _with_keepalive(source: AsyncIterator[Any], seconds: float) -> AsyncIterator[Any]:
    """Yield ``source`` items, or ``None`` after ``seconds`` of silence.

    The source runs to completion in one task: LangGraph keeps run context in
    contextvars, so its generator must not be stepped from different tasks.
    """
    queue: asyncio.Queue[Any] = asyncio.Queue()

    async def pump() -> None:
        try:
            async for item in source:
                await queue.put(item)
        except Exception as exc:  # re-raised in the consumer
            await queue.put(exc)
        finally:
            await queue.put(_DONE)

    task = asyncio.create_task(pump())
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), seconds)
            except TimeoutError:
                yield None
                continue
            if item is _DONE:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        task.cancel()


def _after(request: Request, after: int | None) -> int:
    """How many of the run's events the client already has: ``?after=N``, or one past the
    ``Last-Event-ID`` a reconnecting SSE client sends."""
    if after is not None:
        return max(after, 0)
    last = request.headers.get("last-event-id", "")
    return int(last) + 1 if last.isdigit() else 0


def _agui_stream(events: AsyncIterator[tuple[int, BaseEvent]], request: Request) -> StreamingResponse:
    """SSE of a run's events, each with its index in the run as the SSE ``id``. A client that
    disconnects detaches; the run carries on."""
    encoder = EventEncoder(accept=request.headers.get("accept", ""))
    sse = encoder.get_content_type().startswith("text/event-stream")

    async def stream() -> AsyncIterator[str]:
        async for item in _with_keepalive(events, KEEPALIVE_SECONDS):
            if item is None:
                if sse:
                    yield ": keepalive\n\n"
                continue
            index, event = item
            yield (f"id: {index}\n" if sse else "") + encoder.encode(event)

    return StreamingResponse(stream(), media_type=encoder.get_content_type())


def agui_router(runner: AgentRunner) -> APIRouter:
    """The AG-UI transport: starts a run that outlives the request (``live``) and streams it."""
    router = APIRouter()

    @router.post("/generate/stream")
    async def run_agent(input_data: RunAgentInput, request: Request):
        if not input_data.run_id:  # every run gets an id, so a cancel from another replica can name it
            input_data = input_data.model_copy(update={"run_id": str(uuid.uuid4())})
        try:
            live = await runner.live.start(current_caller(), input_data)
        except RunBusy:
            return JSONResponse({"detail": "The thread already has a run in progress"}, status_code=409)
        except ShuttingDown:
            return JSONResponse(
                {"detail": "The server is shutting down; try again"}, status_code=503, headers={"Retry-After": "1"}
            )
        caller = current_caller()
        return _agui_stream(runner.attach(caller, input_data.thread_id, live), request)

    return router


def completions_router(runner: AgentRunner) -> APIRouter:
    """The OpenAI-compatible transport: ``POST /chat/completions`` over the run function, so
    OpenAI-style clients (the ``evaluations/`` harness, OpenAI SDKs) can call the agent. Always
    on. Each request is one stateless run:

    * The request's messages start a fresh thread, which is deleted after the run (even when the
      client disconnects mid-stream), so this traffic never shows up in the caller's thread list.
      ``system`` and ``developer`` messages reach the agent as system messages, after its own
      prompt; ``tool`` messages, assistant tool calls and non-text content are dropped.
    * Non-streaming, the reply is the main agent's last text message. With ``stream: true`` it
      is SSE ``chat.completion.chunk`` events ending in ``data: [DONE]``, carrying all of the
      main agent's text as it is produced, with a blank line between messages. Subagent text is
      left out of both.
    * ``usage`` is best effort: the main agent's model calls, read from the thread before it is
      deleted (subagent and guardrail calls are not counted), and left out when no call reported
      any. Streaming sends it in a last chunk only with ``stream_options.include_usage``.
    * ``model`` is echoed back; ``temperature``, ``max_tokens``, ``tools`` and the other sampling
      and tool options are ignored (the agent uses its own LLM settings and tools).
    * 400 for a bad request, 502 when the run fails, 409 when it pauses for approval (the thread
      is deleted with the call unanswered). Once a stream has started these are a
      ``data: {"error": ...}`` event and ``data: [DONE]``, with no ``finish_reason``.
    * The caller comes from the same identity headers as the AG-UI route (``/generate/stream``),
      and the run goes through the same ``AgentRunner.run``: same thread scoping, credentials,
      tools and approvals.

    Mechanics (request and response shapes) are in ``completions``. See docs/reference/chat-completions.md.
    """
    router = APIRouter()

    @router.post("/chat/completions")
    async def chat_completions(body: dict[str, Any] = Body(...)):
        messages = completions.agui_messages(body)
        if messages is None:
            error = completions.error_body("The last message must be a user message", "invalid_request_error")
            return JSONResponse(error, status_code=400)

        caller = current_caller()
        thread_id = f"openai-{uuid.uuid4()}"
        data = RunAgentInput.model_validate(
            {
                "threadId": thread_id,
                "runId": str(uuid.uuid4()),
                "messages": messages,
                "tools": [],
                "context": [],
                "state": {},
                "forwardedProps": {},
            }
        )
        completion = completions.Completion(body.get("model") or "agent")

        async def read_usage() -> dict[str, int] | None:
            config: RunnableConfig = {"configurable": {"thread_id": thread_key(caller.scope, thread_id)}}
            try:
                state = await runner.adapter.graph.aget_state(config)
            except Exception:
                logger.exception("Failed to read usage for thread %s", thread_id)
                return None
            return completions.usage((state.values or {}).get("messages", []))

        def discard():
            return completions.shielded(lambda: runner.delete_thread(caller, thread_id), f"thread {thread_id}")

        if body.get("stream"):
            include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

            async def stream():
                try:
                    events = _with_keepalive(runner.run(caller, data), KEEPALIVE_SECONDS)
                    async for chunk in completion.stream(events, read_usage if include_usage else None):
                        yield chunk
                finally:
                    await discard()

            return StreamingResponse(stream(), media_type="text/event-stream")

        try:
            try:
                content = await completion.answer(runner.run(caller, data))
            except completions.RunFailed as exc:
                return JSONResponse(completions.error_body(exc.message), status_code=exc.status)
            usage = await read_usage()
        finally:
            await discard()
        return completion.body(content, usage)

    return router


def meta_router() -> APIRouter:
    router = APIRouter()

    @router.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @router.get("/api/whoami")
    async def get_whoami() -> dict[str, Any]:
        return whoami()

    return router


def debug_router(memory: MemoryContext) -> APIRouter:
    """Local/test-only diagnostics; ``create_app`` includes it only with MEMORY_CALL_COUNTS=true."""
    router = APIRouter(prefix="/api/debug")

    @router.get("/memory-calls")
    async def memory_calls(reset: bool = False) -> dict[str, Any]:
        calls = memory.calls
        if calls is None:
            raise HTTPException(404, "Memory call counting is off")
        snapshot = calls.snapshot()
        if reset:
            calls.clear()
        return snapshot

    return router


# First path segments that belong to the backend: a request under one that no route answered (a GET
# to a POST-only route, or the card with A2A off) gets a JSON 404, never index.html.
BACKEND_SEGMENTS = frozenset({"api", "a2a", "chat", "generate", "health", ".well-known"})


def mount_spa(
    app: FastAPI,
    settings: Settings,
    plugin_config: dict[str, dict[str, Any]],
    commands: dict[str, Any] | None = None,
) -> None:
    """Serve the built frontend, and its config at ``/api/config`` for the Vite dev server (vite.config.ts).
    Registered last: its catch-all route must not shadow others."""
    static_dir = Path(settings.static_dir)
    commands_config = commands or {"skills": [], "builtins": "all"}
    if (static_dir / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=static_dir / "assets"), name="assets")

    @app.get("/api/config", include_in_schema=False)
    async def app_config() -> dict[str, Any]:
        return {"name": settings.agent_name, "plugins": plugin_config, "commands": commands_config}

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa(full_path: str, request: Request):
        index = static_dir / "index.html"
        if full_path.split("/", 1)[0] in BACKEND_SEGMENTS or not index.is_file():
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        candidate = (static_dir / full_path).resolve()
        if full_path and candidate.is_file() and static_dir.resolve() in candidate.parents:
            return FileResponse(candidate)
        # The DataRobot edge strips the workload prefix (and reports it as X-Forwarded-Prefix),
        # so tell the browser what it is: a <base> for assets, and a config value for API calls.
        base_path = request.headers.get("x-forwarded-prefix", settings.root_path).rstrip("/")
        config = {"basePath": base_path, **await app_config()}
        # Escape "<" so a config value can't close the script element.
        config_js = json.dumps(config).replace("<", "\\u003c")
        head = f'<head><base href="{html_escape(base_path)}/"><script>window.__APP_CONFIG__={config_js}</script>'
        return HTMLResponse(index.read_text().replace("<head>", head, 1))
