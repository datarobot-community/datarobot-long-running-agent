"""The inbound A2A server: a JSON-RPC ``RequestHandler`` over the shared run function, the
agent card, and the router that mounts both under ``/a2a`` (the card also at the root's
``/.well-known/agent-card.json``, where A2A clients fall back to).

Mechanics: the run function, the caller lookup, the thread's pending interrupts and the cancel
come in as callables; nothing here imports ``backend.*``.

a2a-sdk supplies the JSON-RPC dispatcher (v1.0 method names, plus the v0.3 ``message/send``
family on the same endpoint), the types, SSE and error codes. The handler is ours rather than
the SDK's ``DefaultRequestHandler`` + ``TaskStore``, which saves the task on every event (one or
more Memory Service writes per text delta) and keeps active tasks in process memory. Here a
task record is written at submit, at a resume's claim and at the final state; everything else
comes from the thread the run function already persists.

Each A2A message is one run of ``run(caller, RunAgentInput)``:

* ``contextId`` is the public thread id, ``taskId`` names the run. A message without a
  ``taskId`` starts a task; one with the ``taskId`` of an ``input-required`` task resumes it.
* The run is driven by a background task (LangGraph keeps run state in contextvars, so its
  generator is stepped from one task only), which also writes the record. A client that drops
  the stream doesn't stop the run; ``tasks/get`` has the outcome, and ``tasks/resubscribe``
  attaches to it again while it runs on this replica.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, override
from urllib.parse import urlsplit

from ag_ui.core import BaseEvent, RunAgentInput
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from langchain_core.runnables.config import var_child_runnable_config
from sse_starlette.sse import EventSourceResponse
from starlette.routing import Route

from a2a.compat.v0_3.conversions import to_compat_agent_card
from a2a.server.context import ServerCallContext
from a2a.server.request_handlers import RequestHandler
from a2a.server.request_handlers.response_helpers import build_error_response
from a2a.server.routes.common import DefaultServerCallContextBuilder, create_event_source_response

# The v0.3 adapter through the dispatcher's module: importing a2a.compat.v0_3.jsonrpc_adapter
# first, in a fresh interpreter, is a circular import in a2a-sdk 1.2.3.
from a2a.server.routes.jsonrpc_dispatcher import JSONRPC03Adapter, JsonRpcDispatcher
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    CancelTaskRequest,
    GetTaskRequest,
    SendMessageRequest,
    Task,
)
from a2a.utils.errors import (
    A2AError,
    InternalError,
    InvalidParamsError,
    TaskNotCancelableError,
    TaskNotFoundError,
    UnsupportedOperationError,
)
from core.storage import RunBusy
from core.xaa import FlowParams

from .tasks import ClaimLost, TaskRecords, answered, valid_id
from .translate import RESUME_KEY, TaskTranslator, is_shortcut, resume_entry, resume_input, run_input, task_from_record
from .xaa import add_auth, redact

logger = logging.getLogger(__name__)

PREFIX = "/a2a"
CARD_PATH = f"{PREFIX}/.well-known/agent-card.json"
ROOT_CARD_PATH = "/.well-known/agent-card.json"  # the A2A client fallback when CARD_PATH isn't found

RunFn = Callable[[Any, RunAgentInput], AsyncIterator[BaseEvent]]
# (caller, public thread id) -> the thread's pending AG-UI interrupts, from its checkpoint (the state
# of record; the history mirror is best effort).
PendingFn = Callable[[Any, str], Awaitable[list[dict[str, Any]]]]
# (caller, public thread id, run id) -> True once that run, on whichever replica runs it, is asked
# to stop; its replica stops it at its next heartbeat.
CancelFn = Callable[[Any, str, str], Awaitable[bool]]
# (caller, public thread id) -> the run id the thread's record holds while that run runs (a fresh
# heartbeat, on whichever replica), else None.
RunningFn = Callable[[Any, str], Awaitable[str | None]]
_DONE = object()
CANCELED = "Canceled by the client"
KEEPALIVE = 15.0  # seconds of stream silence before an SSE comment (the AG-UI route's interval)


def _ids(interrupts: list[dict[str, Any]] | None) -> set[str | None]:
    return {i.get("id") for i in interrupts or []}


async def _gone(context: ServerCallContext) -> bool:
    """Whether the client of a non-streaming request has disconnected (e.g. timed out), so the
    response it waited for will never reach it. Unknown counts as gone."""
    request = context.state.get("request")
    if request is None:
        return False
    try:
        disconnected: bool = await request.is_disconnected()
        return disconnected
    except Exception:  # noqa: BLE001
        return True


@dataclass
class _Live:
    translator: TaskTranslator
    caller: Any
    resumed: bool = False
    canceling: bool = False  # a tasks/cancel run that rejects the task's pending input
    items: list[Any] = field(default_factory=list)  # every stream item so far, ending in _DONE
    worker: asyncio.Task[None] | None = None
    generation: int | None = None  # the pause the run ended in, once recorded
    claim: tuple[int | None, str] | None = None  # a resume's claim: (pause generation, message id)
    refused: bool = False  # the run's start was refused as busy
    started: asyncio.Event = field(default_factory=asyncio.Event)  # set at the run's first event or the worker's end
    _wake: asyncio.Event = field(default_factory=asyncio.Event)

    def push(self, item: Any) -> None:
        self.items.append(item)
        self._wake.set()
        self._wake = asyncio.Event()

    async def follow(self) -> AsyncIterator[Any]:
        """The task's stream items from its start, until ``_DONE``. Any number may follow it."""
        seen = 0
        while True:
            while seen < len(self.items):
                item = self.items[seen]
                seen += 1
                if item is _DONE:
                    return
                yield item
            await self._wake.wait()


class RunnerRequestHandler(RequestHandler):
    """A2A methods over ``run``: ``SendMessage``/``message/send``, ``SendStreamingMessage``/
    ``message/stream``, ``GetTask``/``tasks/get``, ``CancelTask``/``tasks/cancel`` (on any
    replica), ``SubscribeToTask``/``tasks/resubscribe`` (same replica only) and the extended card
    (``build_router`` sets it). Push notifications and list are unsupported."""

    def __init__(
        self, run: RunFn, pending: PendingFn, records: TaskRecords, cancel: CancelFn, running: RunningFn
    ) -> None:
        self.run = run
        self.pending = pending
        self.records = records
        self.cancel = cancel
        self.running = running
        self.live: dict[str, _Live] = {}  # tasks running in this process, by taskId

    # ── sending ──
    async def _start(self, params: SendMessageRequest, context: ServerCallContext) -> _Live:
        caller = context.state["caller"]
        message = params.message
        if message.task_id:
            task_id, context_id, data, claim = await self._resume(caller, message)
        else:
            task_id, context_id, data, claim = await self._new(caller, message)
        live = self._launch(_Live(TaskTranslator(task_id, context_id), caller, claim is not None, claim=claim), data)
        if claim is not None:  # a resume refused as busy gives its claim back and answers an error
            await live.started.wait()
            if live.refused:
                raise InvalidParamsError(message="The task's context has a run in progress; answer again once it ends")
        return live

    def _launch(self, live: _Live, data: RunAgentInput) -> _Live:
        task_id = live.translator.task_id
        self.live[task_id] = live
        # The run is nobody's child: when the caller is itself a LangGraph run in this process (an
        # agent calling this server in process), its config must not leak into this graph.
        context = contextvars.copy_context()
        context.run(var_child_runnable_config.set, None)
        live.worker = asyncio.create_task(
            self._work(live.caller, data, live), name=f"a2a-task-{task_id}", context=context
        )
        live.worker.add_done_callback(lambda _: live.started.set())
        return live

    async def _new(self, caller: Any, message: Any) -> tuple[str, str, RunAgentInput, None]:
        context_id: str = message.context_id or str(uuid.uuid4())
        if not valid_id(context_id):
            raise InvalidParamsError(message="contextId is too long")
        task_id = str(uuid.uuid4())
        data = run_input(message, thread_id=context_id, run_id=task_id)
        if message.context_id:
            if waiting := await self.records.awaiting(caller.scope, context_id):
                await self._check_context(caller, waiting, context_id)
            await self._check_thread(caller, context_id)
        await self.records.create(caller.scope, task_id, context_id)
        return task_id, context_id, data, None

    async def _check_context(self, caller: Any, waiting: str, context_id: str) -> None:
        """Turn a new message away while task ``waiting`` can still be answered; otherwise clear
        the context's pointer so it never wedges the context. The pointer is only a hint: the
        task may have expired, been canceled, or never recorded its end (a shutdown or crash
        during a resumed run leaves it ``working``)."""
        record = await self.records.get(caller.scope, waiting)
        if record is not None and record["state"] == "input-required":
            if await self._still_pending(caller, record) is not None:
                raise InvalidParamsError(
                    message=f"Task {waiting} on this context is awaiting input; the message was not processed. "
                    f"Answer it with taskId={waiting}",
                    data={"taskId": waiting},
                )
            await self._stale(caller, waiting, context_id)
        elif waiting in self.live or (
            record is not None and await self.running(caller, context_id) == record.get("run_id", waiting)
        ):
            raise InvalidParamsError(message=f"Task {waiting} on this context is still running")
        else:
            await self.records.clear_context(caller.scope, context_id)

    async def _check_thread(self, caller: Any, context_id: str) -> None:
        """Turn a new message away while the thread has open interrupts no A2A task owns (paused
        over AG-UI, or left by a task that expired, went stale or never recorded its end): the
        graph would re-raise them and drop the message's text. So the context isn't wedged, the
        interrupts are adopted by a new ``input-required`` task the error names (``taskId`` in
        its data, too): answer that, then resend the message."""
        if not (pending := await self.pending(caller, context_id)):
            return
        task_id = str(uuid.uuid4())
        await self.records.create(caller.scope, task_id, context_id)
        await self.records.finish(caller.scope, task_id, "input-required", interrupts=pending)
        await self.records.mark_context(caller.scope, context_id, task_id, "input-required")
        names = ", ".join(f"{i.get('id')} ({i.get('reason')})" for i in pending)
        raise InvalidParamsError(
            message=f"The thread on this context is awaiting earlier input ({names}); the message was not "
            f"processed. Answer it with taskId={task_id}, then resend",
            data={"taskId": task_id},
        )

    async def _still_pending(self, caller: Any, record: dict[str, Any]) -> list[dict[str, Any]] | None:
        """The thread's pending interrupts, if they are still the ones the task paused on."""
        pending = await self.pending(caller, record["context_id"])
        return pending if pending and _ids(pending) == _ids(record.get("interrupts")) else None

    async def _resume(self, caller: Any, message: Any) -> tuple[str, str, RunAgentInput, tuple[int | None, str]]:
        task_id: str = message.task_id
        record = await self.records.get(caller.scope, task_id)
        if record is None:
            raise TaskNotFoundError
        context_id: str = record["context_id"]
        if message.context_id and message.context_id != context_id:
            raise InvalidParamsError(message="contextId does not match the task's")
        if record["state"] != "input-required":
            raise InvalidParamsError(message=f"The task is not awaiting input (it is {record['state']})")
        # The thread is the source of truth: the same caller may have answered these
        # interrupts over AG-UI (contextId is the public thread id) since the task paused.
        pending = await self._still_pending(caller, record)
        if pending is None:
            await self._stale(caller, task_id, context_id)
            raise InvalidParamsError(message="The task is not awaiting input: its interrupts were answered elsewhere")
        # Bind the answer to the pause the client saw. A blocking send can outlive the client's
        # timeout: its retry would otherwise answer whatever the resumed run paused on next.
        generation = record.get("awaiting")
        if answered(record, message.message_id):
            raise InvalidParamsError(
                message=f"Message {message.message_id} already answered this task; it now awaits new input. "
                f"Get the task (tasks/get) and answer that with a new message",
                data={"taskId": task_id},
            )
        if is_shortcut(message) and record.get("shown") != generation:
            raise InvalidParamsError(
                message="The task's current pending input was never delivered to you, so 'approve'/'reject' "
                f"can't tell what it answers. Get the task (tasks/get), then answer, or send a '{RESUME_KEY}' "
                "DataPart naming the interrupt ids",
                data={"taskId": task_id},
            )
        run_id = str(uuid.uuid4())
        data = resume_input(message, thread_id=context_id, run_id=run_id, pending=pending)
        try:
            await self.records.claim(caller.scope, task_id, run_id, generation, message_id=message.message_id)
        except ClaimLost:
            raise InvalidParamsError(
                message="The task is not awaiting the input this message answers (another message resumed it, or "
                "it has moved on)",
                data={"taskId": task_id},
            ) from None
        claim: tuple[int | None, str] = (generation, message.message_id)
        return task_id, context_id, data, claim

    async def _stale(self, caller: Any, task_id: str, context_id: str) -> None:
        error = "Canceled: the thread's pending input was answered outside this task"
        await self.records.finish(caller.scope, task_id, "canceled", error=error)
        await self.records.mark_context(caller.scope, context_id, task_id, "canceled")

    async def _work(self, caller: Any, data: RunAgentInput, live: _Live) -> None:
        tr = live.translator
        final: list[Any] = []  # held until the record is written, so tasks/get never lags
        try:
            async for event in self.run(caller, data):
                live.started.set()
                if tr.ended():
                    continue
                out = tr.feed(event)
                if tr.ended():
                    final = out
                    continue
                for item in out:
                    live.push(item)
            if not tr.ended():
                final = tr.fail(RuntimeError("The run ended without RUN_FINISHED"))
        except asyncio.CancelledError:
            final = final if tr.ended() else tr.cancel()
        except RunBusy as exc:  # the thread has a run in progress: nothing broke
            logger.info("A2A task %s refused: %s", tr.task_id, exc)
            live.refused = True
            if live.claim is None:  # a new task (or a cancel run) fails; a resume awaits its input again (_record)
                final = final if tr.ended() else tr.fail(exc)
        except Exception as exc:  # the runner already recorded it (runs_failed, the span)
            logger.exception("A2A task %s failed", tr.task_id)
            final = final if tr.ended() else tr.fail(exc)
        try:
            await self._save(live)
        except Exception:
            logger.exception("Failed to save A2A task %s", tr.task_id)
        finally:
            for item in final:
                live.push(item)
            live.push(_DONE)
            self.live.pop(tr.task_id, None)

    async def _save(self, live: _Live) -> None:
        """``_record``, carried through even if the worker is canceled meanwhile (tasks/cancel or
        shutdown arriving after the run ended): a lost final write would leave the task and its
        context claiming a state the run is no longer in."""
        tr = live.translator
        save = asyncio.ensure_future(self._record(live))
        try:
            await asyncio.shield(save)
        except asyncio.CancelledError:
            await asyncio.wait({save})
            if not save.cancelled() and (exc := save.exception()) is not None:
                logger.error("Failed to save A2A task %s: %s", tr.task_id, type(exc).__name__)
            raise

    async def _record(self, live: _Live) -> None:
        caller, tr = live.caller, live.translator
        if live.refused and live.claim is not None:  # the resume never ran: the task awaits that input again
            generation, message_id = live.claim
            await self.records.unclaim(caller.scope, tr.task_id, generation, message_id=message_id)
            return
        state, interrupts, error = tr.state, tr.interrupts, tr.error
        if live.canceling and state != "input-required":
            # The cancel run rejected the pending input; unless it failed before doing so, the
            # task is canceled. If the input is still open, the task goes on awaiting it.
            pending = await self.pending(caller, tr.context_id) if state != "completed" else []
            if pending:
                state, interrupts = "input-required", pending
            else:
                state, error = "canceled", CANCELED if state == "completed" else f"{CANCELED} ({error})"
        saved = await self.records.finish(
            caller.scope,
            tr.task_id,
            state,
            interrupts=interrupts if state == "input-required" else None,
            reply="".join(tr.reply) or None,
            error=error,
        )
        live.generation = saved.get("awaiting") if state == "input-required" else None
        if state == "input-required" or live.resumed:
            await self.records.mark_context(caller.scope, tr.context_id, tr.task_id, state)

    @override
    async def on_message_send(self, params: SendMessageRequest, context: ServerCallContext) -> Task:
        """Blocking ``message/send`` holds the request for the whole run, and a JSON response
        can't carry a keepalive: behind an idle timeout, long runs should stream or return
        immediately and poll ``tasks/get``. A pause reached after the client left is not marked
        shown, so a retried ``approve`` can't answer it unseen."""
        live = await self._start(params, context)
        if params.configuration.return_immediately:
            return live.translator.submitted()
        async for _ in live.follow():
            pass
        if not await _gone(context):
            await self._shown(live.caller, live.translator.task_id, live.generation)
        return live.translator.task()

    @override
    async def on_message_send_stream(self, params: SendMessageRequest, context: ServerCallContext):
        live = await self._start(params, context)  # errors here are JSON-RPC errors, not SSE
        yield live.translator.submitted()
        async for item in live.follow():
            yield item  # resumes once the transport took it, so a final pause was delivered
        await self._shown(live.caller, live.translator.task_id, live.generation)

    async def _shown(self, caller: Any, task_id: str, generation: int | None) -> None:
        """The client has seen pause ``generation`` of the task: the text shortcut may answer it."""
        if generation is None:
            return
        try:
            await self.records.mark_shown(caller.scope, task_id, generation)
        except Exception as exc:  # noqa: BLE001 - the client then fetches the task before answering in text
            logger.warning("A2A task %s: pause not marked shown (%s)", task_id, type(exc).__name__)

    # ── tasks ──
    @override
    async def on_get_task(self, params: GetTaskRequest, context: ServerCallContext) -> Task | None:
        caller = context.state["caller"]
        record = await self.records.get(caller.scope, params.id)
        if record is None:
            return None
        if (live := self.live.get(params.id)) is not None:
            return live.translator.task()
        task = task_from_record(record)
        if record["state"] == "input-required" and record.get("awaiting") not in (None, record.get("shown")):
            # The client now sees this pause; its 'approve'/'reject' may answer it.
            await self._shown(caller, params.id, record["awaiting"])
        return task

    @override
    async def on_cancel_task(self, params: CancelTaskRequest, context: ServerCallContext) -> Task | None:
        caller = context.state["caller"]
        record = await self.records.get(caller.scope, params.id)
        if record is None:
            return None
        if (live := self.live.get(params.id)) is not None and live.worker is not None:
            await self._stop(live)
            if live.refused and live.claim is not None:  # the resume never ran: the task awaits its input
                raise TaskNotCancelableError(message="The task can't be canceled (its context has a run in progress)")
            return live.translator.task()
        if record["state"] == "input-required":
            return await self._cancel_input(caller, record, context)
        if record["state"] == "working":
            # Running on another replica, under the task's own run id (a resume's, once resumed).
            if await self.cancel(caller, record["context_id"], record.get("run_id") or record["task_id"]):
                return task_from_record(record)  # as it stands: its replica stops it at its next beat
            raise TaskNotCancelableError(message="The task can't be canceled (no run in progress)")
        raise TaskNotCancelableError(message=f"The task can't be canceled ({record['state']})")

    async def _cancel_input(self, caller: Any, record: dict[str, Any], context: ServerCallContext) -> Task:
        """Cancel an ``input-required`` task by answering its pending interrupts ``cancelled``
        (a tool approval is rejected) through the run function. Only rewriting the record would
        leave the interrupts open in the checkpoint: still answerable, and re-raised (dropping
        the text) by the next message on the context.

        Returns the task as it then stands: ``canceled``, or ``input-required`` again if the
        agent asked for new input on the way. Raises ``TaskNotCancelableError`` if the run
        failed before the input was resolved (the task still awaits it)."""
        task_id, context_id = record["task_id"], record["context_id"]
        pending = await self._still_pending(caller, record)
        if pending is None:  # answered elsewhere: nothing left to reject
            await self.records.finish(caller.scope, task_id, "canceled", error=CANCELED)
            await self.records.mark_context(caller.scope, context_id, task_id, "canceled")
            return task_from_record({**record, "state": "canceled", "error": CANCELED})
        run_id = str(uuid.uuid4())
        try:
            await self.records.claim(caller.scope, task_id, run_id, record.get("awaiting"))
        except ClaimLost:
            raise TaskNotCancelableError(message="The task can't be canceled (another message resumed it)") from None
        entries = [resume_entry(i["id"], "cancelled") for i in pending]
        data = RunAgentInput.model_validate(
            {
                "threadId": context_id,
                "runId": run_id,
                "messages": [],
                "tools": [],
                "context": [],
                "state": {},
                "forwardedProps": {},
                "resume": entries,
            }
        )
        live = self._launch(_Live(TaskTranslator(task_id, context_id), caller, resumed=True, canceling=True), data)
        assert live.worker is not None  # _launch starts it
        await asyncio.gather(live.worker, return_exceptions=True)
        updated = await self.records.get(caller.scope, task_id) or record
        if updated["state"] == "input-required" and _ids(updated.get("interrupts")) == _ids(pending):
            raise TaskNotCancelableError(
                message=f"The task can't be canceled: rejecting its input failed ({live.translator.error})"
            )
        if not await _gone(context):
            await self._shown(
                caller, task_id, live.generation
            )  # the agent asked for new input on the way; the reply shows it
        return task_from_record(updated)

    async def _stop(self, live: _Live) -> None:
        assert live.worker is not None  # only launched runs are stopped
        live.worker.cancel()
        await asyncio.gather(live.worker, return_exceptions=True)
        if not live.translator.ended():  # canceled before it ever ran: _work wrote nothing
            live.translator.cancel()
            await self._record(live)
            live.push(_DONE)
            self.live.pop(live.translator.task_id, None)

    async def aclose(self) -> None:
        """Shutdown: cancel the runs in this process and record them canceled while storage is
        still open, so no task (or its context) is left claiming ``working``."""
        lives = [live for live in self.live.values() if live.worker is not None]
        results = await asyncio.gather(*(self._stop(live) for live in lives), return_exceptions=True)
        for live, result in zip(lives, results, strict=True):
            if isinstance(result, Exception):
                logger.error(
                    "A2A task %s: not recorded at shutdown (%s)", live.translator.task_id, type(result).__name__
                )

    @override
    async def on_list_tasks(self, params, context):
        raise UnsupportedOperationError

    @override
    async def on_create_task_push_notification_config(self, params, context):
        raise UnsupportedOperationError

    @override
    async def on_get_task_push_notification_config(self, params, context):
        raise UnsupportedOperationError

    @override
    async def on_list_task_push_notification_configs(self, params, context):
        raise UnsupportedOperationError

    @override
    async def on_delete_task_push_notification_config(self, params, context):
        raise UnsupportedOperationError

    @override
    async def on_subscribe_to_task(self, params, context):
        """Attach to a task running in this process: its stream from the start, then live.
        A task that ended, paused or runs on another replica has nothing to attach to:
        ``tasks/get`` has its state."""
        caller = context.state["caller"]
        record = await self.records.get(caller.scope, params.id)
        if record is None:
            raise TaskNotFoundError
        live = self.live.get(params.id)
        if live is None or live.caller.scope != caller.scope:
            where = "on another replica" if record["state"] == "working" else record["state"]
            raise UnsupportedOperationError(message=f"The task is not running here ({where}); use tasks/get")
        yield live.translator.submitted()
        async for item in live.follow():
            yield item
        await self._shown(caller, live.translator.task_id, live.generation)

    extended_card: Callable[[Request], AgentCard] | None = None  # set by build_router

    @override
    async def on_get_extended_agent_card(self, params, context):
        """The full card, for a caller with user identity only."""
        if self.extended_card is None:
            raise UnsupportedOperationError
        if not context.state["caller"].stable:
            raise InternalError(message="Authenticated identity required for the extended agent card")
        return self.extended_card(context.state["request"])


class CallerContextBuilder(DefaultServerCallContextBuilder):
    """Resolves the caller while the request is in flight (identity lives in a contextvar)."""

    def __init__(self, caller: Callable[[], Any]) -> None:
        self.caller = caller

    @override
    def build(self, request: Any) -> ServerCallContext:
        context = super().build(request)
        context.state["caller"] = self.caller()
        context.state["request"] = request  # to tell whether a blocking response can still be delivered
        return context


class V03Adapter(JSONRPC03Adapter):
    """a2a-sdk 1.2.3's v0.3 adapter answers every ``A2AError`` with -32603 (internal error), and
    a stream's upfront error as an SSE event. Map them as the v1.0 dispatcher does: the error's
    own code (task not found -32001, invalid params -32602, ...), as a plain JSON-RPC response."""

    @override
    async def _process_non_streaming_request(self, request_id, request_obj, context):
        try:
            return await super()._process_non_streaming_request(request_id, request_obj, context)
        except A2AError as exc:
            return JSONResponse(build_error_response(request_id, exc))

    @override
    async def _process_streaming_request(self, request_id, request_obj, context):
        if request_obj.method != "message/stream":
            return await super()._process_streaming_request(request_id, request_obj, context)
        stream = aiter(self.handler.on_message_send_stream(request_obj, context))
        try:
            first = await anext(stream)
        except A2AError as exc:
            return JSONResponse(build_error_response(request_id, exc))

        async def events() -> AsyncIterator[dict[str, str]]:
            yield {"data": first.model_dump_json(by_alias=True, exclude_none=True)}
            try:
                async for item in stream:
                    yield {"data": item.model_dump_json(by_alias=True, exclude_none=True)}
            except A2AError as exc:
                yield {
                    "event": "error",
                    "data": bytes(JSONResponse(build_error_response(request_id, exc)).body).decode(),
                }

        return create_event_source_response(events())


def jsonrpc_route(
    handler: RequestHandler, path: str, builder: DefaultServerCallContextBuilder, *, keepalive: float = KEEPALIVE
) -> Route:
    """The SDK's JSON-RPC endpoint (v1.0 methods, plus v0.3 through ``V03Adapter``) at ``path``.

    A stream sends an SSE comment after every ``keepalive`` seconds of silence (sse-starlette's
    ping; SSE clients, the a2a-sdk's included, ignore comments). The stream carries only the main
    agent's events, so a long tool call or a delegation would otherwise send nothing for minutes
    and an edge idle timeout would cut it."""
    dispatcher = JsonRpcDispatcher(request_handler=handler, context_builder=builder, enable_v0_3_compat=True)
    dispatcher._v03_adapter = V03Adapter(http_handler=handler, context_builder=builder)  # pinned by the tests

    async def endpoint(request: Request) -> Any:
        response = await dispatcher.handle_requests(request)
        if isinstance(response, EventSourceResponse):
            response.ping_interval = keepalive
        return response

    return Route(path, endpoint, methods=["POST"])


@dataclass(frozen=True)
class CardConfig:
    name: str
    description: str
    skills: list[dict[str, Any]]
    version: str = "0.1.0"
    xaa: FlowParams | None = None  # the xaa section's own flow: the card advertises XAA (see xaa.add_auth)
    external_id: str | None = None  # a2a.external_id
    workload_id: str | None = None  # Settings.workload_id
    public: bool = False  # a2a.public_card: callers without identity get the redacted card, not 404
    public_skills: bool = False  # a2a.public_card_skills: the redacted card keeps the skills


def agent_card(config: CardConfig, url: str) -> AgentCard:
    """JSON-RPC at ``url``, in both protocol versions the endpoint speaks. The app serves only its
    0.3 layout (``card_json``); test stubs serve all of it."""
    skills = [
        AgentSkill(
            id=s["id"],
            name=s.get("name") or s["id"],
            description=s.get("description") or s.get("name") or s["id"],
            tags=list(s.get("tags") or [s["id"]]),
            examples=list(s.get("examples") or []),
        )
        for s in config.skills
    ]
    card = AgentCard(
        name=config.name,
        description=config.description,
        version=config.version,
        supported_interfaces=[
            AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version=version)
            for version in ("1.0", "0.3.0")
        ],
        capabilities=AgentCapabilities(streaming=True, push_notifications=False, extended_agent_card=True),
        default_input_modes=["text/plain", "application/json"],
        default_output_modes=["text/plain", "application/json"],
        skills=skills,
    )
    return add_auth(card, config.xaa, config.external_id, config.workload_id)


def card_json(card: AgentCard) -> dict[str, Any]:
    """The card as served: the A2A 0.3 layout only (``url``, ``preferredTransport``,
    ``protocolVersion``), without 1.0's ``supportedInterfaces``. DataRobot's agent-card registry
    validates cards against the 0.3 schema and rejects unknown keys, so a card with
    ``supportedInterfaces`` is never registered (the Workload API's sync gets a 4xx). a2a-sdk 1.x
    clients read this layout as one 0.3 JSON-RPC interface, which ``/a2a/`` serves."""
    data = to_compat_agent_card(card).model_dump(by_alias=True, exclude_none=True)
    if not data.get("supportsAuthenticatedExtendedCard"):
        data.pop("supportsAuthenticatedExtendedCard", None)
    return data


def public_base(request: Request, root_path: str, endpoint: str = "") -> str:
    """Scheme, host and path prefix as the client sees them (the edge strips the prefix and
    reports it as X-Forwarded-Prefix, as ``mount_spa`` reads it).

    A deployed request without X-Forwarded-Prefix didn't come through the edge: the Workload
    API's agent-card sync calls the container directly, with the in-cluster host. Its card is the
    one the registry stores, so it names the edge instead: ``endpoint``'s (``Settings.public_endpoint``)
    scheme and host, plus ``root_path``."""
    headers = request.headers
    if endpoint and root_path and "x-forwarded-prefix" not in headers:
        edge = urlsplit(endpoint)
        if edge.scheme and edge.netloc:
            return f"{edge.scheme}://{edge.netloc}{root_path.rstrip('/')}"
    proto = headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    host = headers.get("x-forwarded-host") or headers.get("host") or request.url.netloc
    prefix = headers.get("x-forwarded-prefix", root_path).rstrip("/")
    return f"{proto}://{host}{prefix}"


def build_router(
    handler: RunnerRequestHandler,
    card: CardConfig,
    *,
    root_path: str,
    caller: Callable[[], Any],
    keepalive: float = KEEPALIVE,
    endpoint: str = "",
    public_url: str = "",
) -> APIRouter:
    """``public_url`` (``a2a.public_url``), when set, is the JSON-RPC URL the card advertises;
    otherwise it is derived per request (``public_base``)."""
    router = APIRouter()

    def full_card(request: Request) -> AgentCard:
        # Advertise the JSON-RPC URL with the slash, as the spec and v1 write it; both forms are served.
        return agent_card(card, public_url or f"{public_base(request, root_path, endpoint)}{PREFIX}/")

    async def agent_card_json(request: Request) -> JSONResponse:
        served = full_card(request)
        if not caller().stable:  # no x-datarobot-user-id: email or login headers don't count
            if not card.public:
                # The same answer as for no agent, so a scanner can't find live agents.
                logger.info("Agent card refused: no user identity, and a2a.public_card is off")
                return JSONResponse({"detail": "Not Found"}, status_code=404)
            redact(served, skills=card.public_skills)
        return JSONResponse(card_json(served))

    handler.extended_card = full_card

    for path in (CARD_PATH, ROOT_CARD_PATH):
        router.add_api_route(path, agent_card_json, methods=["GET"], include_in_schema=False)

    builder = CallerContextBuilder(caller)
    # Raw Starlette routes (an APIRouter prefix wouldn't apply to them), with and without the
    # slash: a redirect would drop the POST body on some clients.
    router.routes.extend(jsonrpc_route(handler, path, builder, keepalive=keepalive) for path in (PREFIX, f"{PREFIX}/"))
    return router


def no_caller() -> Any:
    """Stands in for ``PluginContext.caller`` when the app gave none (some tests)."""
    raise RuntimeError("The a2a plugin's routes need the app's caller")
