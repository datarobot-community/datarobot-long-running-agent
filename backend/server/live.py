"""Runs in this process that outlive the request that started them.

A request starts a run here, or attaches to the one already live on its thread, and streams
it. A client that disconnects only detaches: the run carries on and its record shows how it
ended. ``cancel`` stops it.

Each run is driven by one background task, because LangGraph keeps run state in contextvars
and its generator must be stepped from one task only. Attaching here replays the events the
run has produced so far from memory, then follows it live. Other replicas, and a reader too far
behind for memory, read the run's event log instead (``AgentRunner.stream``).
"""

from __future__ import annotations

import asyncio
import contextvars
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable

from ag_ui.core import BaseEvent, RunAgentInput
from langchain_core.runnables.config import var_child_runnable_config

from core.storage import RunBusy

from ..platform.identity import Caller

RunFn = Callable[[Caller, RunAgentInput], AsyncGenerator[BaseEvent]]


class ShuttingDown(Exception):
    """The process is shutting down and takes no new runs."""


class Behind(Exception):
    """The reader wants events this process no longer holds in memory; they are in the run's log."""


class LiveRun:
    KEEP = 2000  # events held in memory; older ones are read from the run's log

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.events: deque[BaseEvent] = deque(maxlen=self.KEEP)  # the latest events
        self.count = 0  # events published so far; an event's index is its position in the run
        self.done = False
        self.error: BaseException | None = None
        self.task: asyncio.Task[None] | None = None
        self._changed = asyncio.Condition()

    async def _publish(self, event: BaseEvent | None = None, error: BaseException | None = None) -> None:
        async with self._changed:
            if event is None:
                self.done, self.error = True, error
            else:
                self.events.append(event)
                self.count += 1
            self._changed.notify_all()

    async def started(self) -> None:
        """Wait for the run's first event or its end."""
        async with self._changed:
            await self._changed.wait_for(lambda: self.done or self.count > 0)

    async def attach(self, after: int = 0) -> AsyncIterator[BaseEvent]:
        """The run's events from index ``after`` until it ends. Re-raises what the run raised.
        ``Behind`` if the next event has left memory."""
        seen = after
        while True:
            async with self._changed:
                await self._changed.wait_for(lambda: self.done or self.count > seen)
                first = self.count - len(self.events)
                if seen < first:
                    raise Behind
                batch, done, error = list(self.events)[seen - first :], self.done, self.error
            seen += len(batch)
            for event in batch:
                yield event
            if done:
                if error is not None:
                    raise error
                return


class LiveRuns:
    """The live runs of this process, one per caller's thread."""

    def __init__(self, run: RunFn) -> None:
        self._run = run
        self._runs: dict[tuple[str, str], LiveRun] = {}
        self.closing = False

    def get(self, caller: Caller, thread_id: str) -> LiveRun | None:
        return self._runs.get((caller.scope, thread_id))

    async def start(self, caller: Caller, input_data: RunAgentInput) -> LiveRun:
        """Start the run and wait for its first event or its end, so a start the run record
        refuses raises ``RunBusy`` here, before any stream. ``ShuttingDown`` once the
        process takes no new runs, a shutdown during the wait included."""
        if self.closing:
            raise ShuttingDown
        key = (caller.scope, input_data.thread_id)
        if key in self._runs:
            raise RunBusy(input_data.thread_id)
        live = LiveRun(input_data.run_id)
        self._runs[key] = live
        # The run is nobody's child: a caller that is itself a LangGraph run in this process
        # must not leak its config into this graph.
        context = contextvars.copy_context()
        context.run(var_child_runnable_config.set, None)
        live.task = asyncio.create_task(
            self._drive(key, live, caller, input_data), name=f"run-{input_data.run_id}", context=context
        )
        started = asyncio.ensure_future(live.started())
        try:
            await asyncio.wait({started, live.task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            started.cancel()
        if live.task.done() and not live.done:
            # Cancelled before its first step, or again in _drive's last publish, after its cleanup.
            if self._runs.get(key) is live:
                del self._runs[key]
            await live._publish()
        if live.count == 0 and self.closing:
            raise ShuttingDown
        if isinstance(live.error, RunBusy):
            raise live.error
        return live

    async def _drive(self, key: tuple[str, str], live: LiveRun, caller: Caller, input_data: RunAgentInput) -> None:
        error: BaseException | None = None
        events = self._run(caller, input_data)
        try:
            async for event in events:
                await live._publish(event)
        except asyncio.CancelledError:
            pass  # cancel or shutdown: attached streams just end
        except Exception as exc:  # the runner already logged and recorded it, or refused the start (RunBusy)
            error = exc
        finally:
            # A cancel can land in _publish, outside the generator; closing it here, in this
            # task, still stops the run and records it.
            await events.aclose()
            del self._runs[key]
            await asyncio.shield(live._publish(error=error))

    async def cancel(self, caller: Caller, thread_id: str) -> bool:
        """Stop the thread's live run; the runner records it ``cancelled``. False if none is live here."""
        live = self.get(caller, thread_id)
        if live is None or live.task is None:
            return False
        live.task.cancel()
        await asyncio.gather(live.task, return_exceptions=True)
        return True

    def shutdown(self) -> None:
        """Take no new runs and cancel the live ones; the runner records them ``interrupted``.
        Their attached streams end, so the server has no open request left to wait for."""
        self.closing = True
        for live in self._runs.values():
            if live.task is not None:
                live.task.cancel()

    async def aclose(self) -> None:
        """``shutdown``, then wait while storage is still open, so each run is recorded."""
        self.shutdown()
        tasks = [live.task for live in self._runs.values() if live.task is not None]
        await asyncio.gather(*tasks, return_exceptions=True)
