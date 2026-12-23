"""The run function: one agent run for one caller and thread, independent of transport.

Every transport (the AG-UI route here; A2A or MCP servers added by plugins) calls
``AgentRunner.run`` so that thread scoping, per-run context and the chat-history mirror
apply the same way to all of them. Transports only translate their protocol to and from
AG-UI ``RunAgentInput`` and events.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from typing import Any

from ag_ui.core import BaseEvent, Event, EventType, RunAgentInput, RunErrorEvent, TextInputContent
from ag_ui.core import Interrupt as AGUIInterrupt
from langchain_core.runnables import RunnableConfig
from pydantic import TypeAdapter

from core.hooks import EventFilter
from core.storage import CheckpointStore, RunBusy, RunRecord, ThreadStore, VersionMismatch, stamp

from ..platform import telemetry, tracing
from ..platform import threads as thread_store
from ..platform.checkpointer import run_scope
from ..platform.credentials import CredentialChain, RunCredentials, stored_of
from ..platform.identity import Caller
from ..platform.threads import interrupt_reasons, thread_key
from .agui import AgentAdapter
from .context import RunContext
from .live import Behind, LiveRun, LiveRuns

logger = logging.getLogger(__name__)

# How often a reader on another replica polls a running run's event log.
FOLLOW_SECONDS = 1.0
_EVENT: TypeAdapter[Event] = TypeAdapter(Event)
# What a reader is told about a run that ended without a final event, by run status.
ENDED_EARLY = {
    "interrupted": ("The server restarted while the agent was working. Send a message to continue.", "RUN_INTERRUPTED"),
    "stale": ("The agent stopped responding. Send a message to continue.", "RUN_STALE"),
    "cancelled": ("The run was cancelled.", "RUN_CANCELLED"),
    "error": ("The run failed.", "RUN_ERROR"),
}


def last_user_text(input_data: RunAgentInput) -> str | None:
    """The text of the run's last user message, or None (a resume carries none)."""
    for message in reversed(input_data.messages):
        if message.role == "user":
            content = message.content
            if isinstance(content, str):
                return content or None
            return " ".join(part.text for part in content if isinstance(part, TextInputContent)) or None
    return None


class AgentRunner:
    def __init__(
        self,
        adapter: AgentAdapter,
        threads: ThreadStore,
        checkpointer: CheckpointStore,
        credentials: CredentialChain | None = None,
        agent_name: str = "agent",
        provider: str | None = None,
        llm_gateway: bool = False,
        version: str = "",
        refuse_version_mismatch: bool = False,
        capture_content: bool = False,
        event_filters: Sequence[EventFilter] = (),
    ) -> None:
        self.adapter = adapter
        self.threads = threads
        self.checkpointer = checkpointer
        self.credentials = credentials or CredentialChain()
        self.agent_name = agent_name
        self.provider = provider
        self.llm_gateway = llm_gateway
        self.version = version
        self.refuse_version_mismatch = refuse_version_mismatch
        self.capture_content = capture_content  # OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT
        self.event_filters = list(event_filters)
        self.live = LiveRuns(self.run)

    def context(self, caller: Caller, thread_id: str, run_id: str = "") -> RunContext:
        return RunContext(caller, thread_id, RunCredentials(self.credentials), run_id)

    async def run(self, caller: Caller, input_data: RunAgentInput) -> AsyncGenerator[BaseEvent]:
        """Run (or resume) the agent and yield its AG-UI events.

        The LangGraph thread id is derived from the caller's scope, so one user can never
        load or resume another user's thread by guessing its id. Events carry the public
        thread id. The run is recorded on the thread before the agent starts, and the chat
        history is saved (and the record finished) before ``RUN_FINISHED`` is yielded.
        ``RunBusy`` is raised before any event while the thread's run is live on any replica.
        """
        public_id = input_data.thread_id
        graph_id = thread_key(caller.scope, public_id)
        run_input = input_data.model_copy(update={"thread_id": graph_id})

        started = time.perf_counter()
        first_token = False
        last_event: str | None = None
        error_type: str | None = "cancelled"
        refused = False  # refused as busy at its start: counted as started, never as succeeded or failed
        telemetry.runs_started.add(1)
        telemetry.runs_active.add(1)
        # gen_ai.conversation.id is the public thread id, never the scoped graph id.
        span = tracing.invoke_agent_span(self.agent_name, public_id, self.provider, self.llm_gateway)
        # chat / execute_tool spans for every model and tool call in the graph, under span.
        genai = tracing.GenAITracingCallbacks(span, self.capture_content, self.llm_gateway, self.agent_name)
        completion: list[str] | None = None  # the run's text messages, newline between them
        completion_message: str | None = None
        if self.capture_content:
            completion = []
            if prompt := last_user_text(input_data):
                span.set_attribute(tracing.PROMPT, prompt)
        agent = self.adapter.for_run(self.context(caller, public_id, input_data.run_id), callbacks=[genai])
        events = self._run(caller, agent, input_data, run_input, graph_id, span)
        try:
            with run_scope(stamp(public_id, input_data.run_id, caller.scope)):
                async for event in tracing.bind(span, events):
                    if event.type == EventType.TEXT_MESSAGE_CONTENT:
                        if not first_token:
                            first_token = True
                            telemetry.run_ttft.record(time.perf_counter() - started)
                        if completion is not None:
                            if completion and event.message_id != completion_message:
                                completion.append("\n")
                            completion_message = event.message_id
                            completion.append(event.delta)
                    elif event.type == EventType.RUN_FINISHED:
                        error_type = None
                    elif event.type == EventType.RUN_ERROR:
                        error_type = "run_error"
                    last_event = event.type.value
                    yield event
        except RunBusy:
            refused = True
            raise
        except Exception as exc:
            error_type = type(exc).__name__
            raise
        finally:
            await events.aclose()  # a consumer that stopped early: _run records the cancel
            telemetry.runs_active.add(-1)
            genai.close()
            if completion:
                span.set_attribute(tracing.COMPLETION, "".join(completion))
            if refused:  # the chat UI resends a 409, so refusals can outnumber runs in traces
                span.set_attribute(tracing.RUN_REFUSED, True)
            tracing.finish_invoke_agent(span, None if refused else error_type)
            if not refused:
                elapsed = time.perf_counter() - started
                outcome = "success" if error_type is None else "error"
                telemetry.run_duration.record(elapsed, {"outcome": outcome})
                if error_type is not None:
                    logger.warning(
                        "Run %s on thread %s ended without RUN_FINISHED (%s) after %.1fs; last event %s",
                        input_data.run_id,
                        public_id,
                        error_type,
                        elapsed,
                        last_event,
                    )
                if error_type is None:
                    telemetry.runs_succeeded.add(1)
                else:
                    telemetry.runs_failed.add(1, {tracing.ERROR_TYPE: error_type})

    async def _start(self, caller: Caller, input_data: RunAgentInput, span: Any) -> RunRecord:
        messages = [m.model_dump(mode="json", by_alias=True, exclude_none=True) for m in input_data.messages]
        resumed = [{"interruptId": r.interrupt_id, "status": r.status} for r in input_data.resume or []] or None
        with telemetry.timed_persistence("run_start"):
            record = await self.threads.start_run(
                caller.scope,
                input_data.thread_id,
                input_data.run_id,
                messages,
                resumed,
                version=self.version,
                refuse_mismatch=self.refuse_version_mismatch,
                trace_origin=tracing.traceparent(span),
            )
        if mismatch := record.version_mismatch:
            logger.warning(
                "Run %s resumes thread %s paused under agent version %s, now %s",
                input_data.run_id,
                input_data.thread_id,
                mismatch["from"],
                mismatch["to"],
            )
        if parked := record.parked:
            tracing.mark_resumed(span, parked.trace_origin, parked.seconds)
            for reason in parked.reasons:
                telemetry.runs_resumed.add(1, {"reason": reason})
                if parked.seconds is not None:
                    telemetry.run_parked_duration.record(parked.seconds, {"reason": reason})
        return record

    async def _run(
        self,
        caller: Caller,
        agent: Any,
        input_data: RunAgentInput,
        run_input: RunAgentInput,
        graph_id: str,
        span: Any,
    ) -> AsyncGenerator[BaseEvent]:
        public_id = input_data.thread_id
        # A cancel or shutdown during the start write waits for it, through any number of
        # cancels, so a record it wrote is ended below instead of left running.
        start = asyncio.ensure_future(self._start(caller, input_data, span))
        cancelled = await _wait_through_cancel(start)
        # A refusal stays RunBusy (raised below) even when stopped meanwhile: not a failure.
        if cancelled and (exc := start.exception()) is not None and not isinstance(exc, RunBusy):
            logger.warning(
                "Run %s on thread %s stopped while its start failed: %s",
                input_data.run_id,
                public_id,
                type(exc).__name__,
            )
            raise asyncio.CancelledError  # a failed start leaves no record to end
        try:
            record = start.result()
        except VersionMismatch as exc:
            # RUN_VERSION_MISMATCH=refuse: the thread stays paused, untouched.
            logger.warning("Refused run %s on thread %s: %s", input_data.run_id, public_id, exc)
            yield RunErrorEvent(
                message="This conversation was paused under a different version of the agent and can't be resumed.",
                code="RUN_VERSION_MISMATCH",
            )
            return
        except RunBusy:
            raise  # the transport answers it before any event (409 over AG-UI)
        except Exception:
            # Accepted input must be durable before the agent runs: no record, no run.
            logger.exception("Failed to record run %s on thread %s", input_data.run_id, public_id)
            yield RunErrorEvent(message="The run could not be recorded; try again.", code="RUN_RECORD_FAILED")
            return
        messages: list[dict[str, Any]] | None = None
        # Attributed subagent runs, by subagent_run_id: the history mirror records which
        # tool call each run answers, so a reloaded thread can nest its messages there.
        subagents: dict[str, dict[str, Any]] = {}
        # How the record ends unless the history save finishes it: a run that stops without
        # RUN_FINISHED or RUN_ERROR was cancelled (client disconnect, shutdown).
        status, error_code = "cancelled", ""
        ended = ""  # the outcome, kept because status is "" once the history save ends the record
        ending = asyncio.Event()  # set at RUN_FINISHED: a cancel mark no longer stops the history save
        heartbeat = asyncio.create_task(self._heartbeat(record, asyncio.current_task(), ending))
        log = EventLog(self.threads, record)
        try:  # opens right after the start: a stop from here on ends the record
            if cancelled:
                raise asyncio.CancelledError
            await self._tokens(caller, public_id, keep=True)
            async for event in self._filtered(agent.run(run_input), run_input):
                if getattr(event, "thread_id", None) == graph_id:
                    event = event.model_copy(update={"thread_id": public_id})
                log.add(event.model_dump(mode="json", by_alias=True, exclude_none=True))
                if event.type == EventType.SUBAGENT_STARTED:
                    subagents[event.subagent_run_id] = event.model_dump(
                        mode="json",
                        by_alias=True,
                        exclude_none=True,
                        include={"name", "description", "parent_tool_call_id"},
                    )
                elif event.type == EventType.MESSAGES_SNAPSHOT:
                    messages = [_with_subagent(m, subagents) for m in event.messages]
                elif event.type == EventType.RUN_FINISHED:
                    ending.set()  # the run's work is done: a cancel its beats read from here on is too late
                    outcome = getattr(event, "outcome", None)
                    interrupts = getattr(outcome, "interrupts", None)
                    pending = [i.model_dump(mode="json", by_alias=True, exclude_none=True) for i in interrupts or []]
                    status = ended = "paused" if pending else "completed"
                    if reasons := interrupt_reasons(pending):
                        span.set_attribute(tracing.RUN_PARKED, reasons)
                        for reason in reasons:
                            telemetry.runs_parked.add(1, {"reason": reason})
                    if messages is not None:
                        await log.close()  # every event is in the log before the record ends
                        try:
                            with telemetry.timed_persistence("thread_save"):
                                await self.threads.save(caller.scope, public_id, messages, pending or None, run=record)
                            status = ""  # the save finished the record
                        except Exception:
                            # The checkpoint is the state of record; the next run re-mirrors history.
                            logger.exception("Failed to save chat history for thread %s", public_id)
                elif event.type == EventType.RUN_ERROR:
                    status, error_code = "error", getattr(event, "code", None) or "RUN_ERROR"
                yield event
        except Exception as exc:
            status, error_code = "error", type(exc).__name__
            raise
        finally:
            ending.set()
            if status == "cancelled" and self.live.closing:
                status = "interrupted"  # stopped by the shutdown, not by the user
            await self._finish(record, log, heartbeat, status, error_code)
            if (ended or status) in ("completed", "error", "cancelled"):
                try:  # shielded, so a second cancel still drops the tokens
                    await asyncio.shield(self._tokens(caller, public_id, keep=False))
                except asyncio.CancelledError:
                    pass

    async def _tokens(self, caller: Caller, thread_id: str, *, keep: bool) -> None:
        """Store the request's tokens with the thread (``keep``), or drop them when the run is
        over (``StoredTokens``). Best effort: a failure is logged, the run goes on."""
        if (stored := stored_of(self.credentials)) is None:
            return
        try:
            await (stored.remember(caller, thread_id) if keep else stored.forget(caller.scope, thread_id))
        except Exception as exc:
            logger.warning(
                "Request tokens for thread %s not %s: %s",
                thread_id,
                "stored" if keep else "dropped",
                type(exc).__name__,
            )

    def _filtered(self, events: AsyncIterator[Any], run_input: RunAgentInput) -> AsyncIterator[Any]:
        """The graph's events wrapped in the plugins' event filters (``run_event_filters``)."""
        for wrap in reversed(self.event_filters):
            events = wrap(run_input, events)
        return events

    async def _heartbeat(self, record: RunRecord, run: asyncio.Task[Any] | None, ending: asyncio.Event) -> None:
        """Keep the record fresh, and stop ``run`` (the task driving it), as a local cancel does,
        when a beat says the record asks it to: a cancel mark, another run holding it, or the
        thread gone."""
        while True:
            await asyncio.sleep(thread_store.HEARTBEAT_SECONDS)
            try:
                stop = await self.threads.heartbeat(record)
            except Exception as exc:  # a missed beat reads as stale at worst, and never fails the run
                logger.warning("Run heartbeat failed on thread %s: %s", record.thread_id, type(exc).__name__)
                continue
            if stop and run is not None and not ending.is_set():
                logger.info("Run %s on thread %s stopped through its record", record.run_id, record.thread_id)
                run.cancel()  # never awaited: the run's end stops this task

    async def _finish(
        self, record: RunRecord, log: EventLog, heartbeat: asyncio.Task[None], status: str, error_code: str
    ) -> None:
        """Close the event log, write the record's end unless the history save already did
        (``status`` empty), then stop the heartbeat. Waited for through any number of cancels:
        a cancelled run is recorded as ``cancelled`` even when stopped again meanwhile."""

        async def end() -> None:
            try:
                await log.close()
                if status:
                    await self.threads.finish_run(record, status, error_code)
            finally:
                await _stop(heartbeat)  # only now: a record gone stale before its end could be taken over

        write = asyncio.ensure_future(end())
        await _wait_through_cancel(write)
        if (exc := write.exception()) is not None:
            logger.error("Failed to finish the run record on thread %s: %s", record.thread_id, type(exc).__name__)

    async def pending_interrupts(self, caller: Caller, thread_id: str) -> list[AGUIInterrupt]:
        """The caller's thread's open interrupts, as AG-UI interrupts (what a resume answers).

        Read from the checkpoint, the state of record (the history mirror's copy is best
        effort), under the same thread scoping as ``run``: another caller's thread id reads as
        a thread with nothing pending. For transports that resume runs (e.g. A2A).
        """
        config: RunnableConfig = {"configurable": {"thread_id": thread_key(caller.scope, thread_id)}}
        state = await self.adapter.graph.aget_state(config)
        return self.adapter._interrupts_to_agui(state.interrupts)

    async def stream(
        self, caller: Caller, thread_id: str, after: int = 0
    ) -> AsyncIterator[tuple[int, BaseEvent]] | None:
        """The thread's latest run as ``(index, event)`` from index ``after``, until it ends. An
        event's index is its position in the run, the same on every replica, so a client that
        lost its stream asks for the events after the last one it has. ``None`` if the thread
        has no run."""
        live = self.live.get(caller, thread_id)
        if live is not None:
            await live.started()  # a start here may yet be refused: then the record shows the run
            if live.count:
                return self.attach(caller, thread_id, live, after)
        record = await self.threads.run_record(caller.scope, thread_id)
        if record is None or not record["run_id"]:
            return None
        return self._follow(caller.scope, thread_id, record["run_id"], record["status"], after)

    async def attach(
        self, caller: Caller, thread_id: str, live: LiveRun, after: int = 0
    ) -> AsyncIterator[tuple[int, BaseEvent]]:
        """``stream`` for a run live in this process: from memory, or from the run's log for a
        reader that memory no longer reaches back to (``LiveRun.KEEP``)."""
        seen = after
        try:
            async for event in live.attach(seen):
                yield seen, event
                seen += 1
            return
        except Behind:
            pass
        record = await self.threads.run_record(caller.scope, thread_id)
        if record is not None and record["run_id"] == live.run_id:
            async for item in self._follow(caller.scope, thread_id, live.run_id, record["status"], seen):
                yield item

    async def _follow(
        self, scope: str, thread_id: str, run_id: str, status: str, after: int
    ) -> AsyncIterator[tuple[int, BaseEvent]]:
        """The run from its event log, polled while it runs. A run that ended without a final
        event (stopped by a rollout, its process killed, cancelled) ends here with a
        ``RUN_ERROR`` that says so, so every stream a client follows ends in a final event."""
        # The status is read before the events: a run ends only after its log is complete
        # (see EventLog), so once a read follows a finished status, nothing is left.
        cursor, index, final = 0, 0, False
        while True:
            records, cursor = await self.threads.read_events(scope, thread_id, run_id, cursor)
            for record in records:
                # A log written before events carried ``seq`` holds bare events, in order.
                seq, event = record.get("seq", index), record.get("event", record)
                if seq < index:
                    continue  # written twice by a retried append
                index = seq + 1
                final = event["type"] in ("RUN_FINISHED", "RUN_ERROR")
                if index > after:
                    yield index - 1, _EVENT.validate_python(event)
            if status != "running":
                if not final and index >= after and status in ENDED_EARLY:
                    message, code = ENDED_EARLY[status]
                    yield index, RunErrorEvent(message=message, code=code)
                return
            if self.live.closing:
                return  # this process is going away; the client reconnects elsewhere
            await asyncio.sleep(FOLLOW_SECONDS)
            record = await self.threads.run_record(scope, thread_id)
            if record is None or record["run_id"] != run_id:
                return  # deleted, or a newer run replaced this one and its log
            status = record["status"]

    async def delete_thread(self, caller: Caller, thread_id: str) -> bool:
        await self.live.cancel(caller, thread_id)
        await self._tokens(caller, thread_id, keep=False)
        deleted = await self.threads.delete(caller.scope, thread_id)
        await self.checkpointer.adelete_thread(thread_key(caller.scope, thread_id))
        return deleted


class EventLog:
    """Writes a run's AG-UI events to its log in the background, so streaming never waits on
    storage: a batch every ``FLUSH_EVENTS`` events or ``FLUSH_SECONDS``, whichever comes first.

    Each event is stored as ``{"seq", "event"}``; ``seq`` is the event's index in the run. A
    failed write is retried with the next batch, and a reader drops a ``seq`` it has already
    seen, so a write that half succeeded costs nothing. While storage stays down at most
    ``MAX_PENDING`` events wait; older ones are dropped, and readers on other replicas miss them.
    ``close`` writes what is left and is safe to call twice.
    """

    FLUSH_EVENTS = 50
    FLUSH_SECONDS = 1.0
    MAX_PENDING = 10_000
    CLOSE_ATTEMPTS = 3

    def __init__(self, threads: ThreadStore, record: RunRecord) -> None:
        self._threads, self._record = threads, record
        self._buffer: list[dict[str, Any]] = []
        self._seq = 0
        self._wake = asyncio.Event()
        self._closing = False
        self._task = asyncio.create_task(self._loop())

    def add(self, event: dict[str, Any]) -> None:
        self._buffer.append({"seq": self._seq, "event": event})
        self._seq += 1
        if len(self._buffer) >= self.FLUSH_EVENTS:
            self._wake.set()

    async def close(self) -> None:
        self._closing = True
        self._wake.set()
        await asyncio.wait({self._task})

    async def _loop(self) -> None:
        while not self._closing:
            try:
                await asyncio.wait_for(self._wake.wait(), self.FLUSH_SECONDS)
            except TimeoutError:
                pass
            self._wake.clear()
            await self._write()
        for _ in range(self.CLOSE_ATTEMPTS):
            if await self._write():
                return
        logger.error("Lost %d run events on thread %s", len(self._buffer), self._record.thread_id)

    async def _write(self) -> bool:
        """Write what is buffered. False if it failed and is kept for the next attempt."""
        batch, self._buffer = self._buffer, []
        if not batch:
            return True
        try:
            await self._threads.append_events(self._record, batch)
            return True
        except Exception as exc:
            self._buffer[:0] = batch[-self.MAX_PENDING :]
            logger.warning(
                "Run event write failed on thread %s, %d events wait: %s",
                self._record.thread_id,
                len(self._buffer),
                type(exc).__name__,
            )
            return False


async def _stop(task: asyncio.Task[None]) -> None:
    task.cancel()
    await asyncio.wait({task})


async def _wait_through_cancel(future: asyncio.Future[Any]) -> bool:
    """Wait for ``future`` even if the waiting task is cancelled meanwhile, any number of
    times. True if it was."""
    cancelled = False
    while not future.done():
        try:
            await asyncio.wait({future})
        except asyncio.CancelledError:
            cancelled = True
    return cancelled


def _with_subagent(message: Any, subagents: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """A snapshot message as stored; a subagent's message also gets ``subagent`` (its name,
    description and parentToolCallId), when this run started that subagent."""
    data = message.model_dump(mode="json", by_alias=True, exclude_none=True)
    run_id = getattr(message, "subagent_run_id", None)
    if run_id is not None and run_id in subagents:
        data["subagent"] = subagents[run_id]
    return data
