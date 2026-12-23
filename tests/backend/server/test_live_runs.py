"""Runs that outlive their request (``backend/server/live.py``): detach, attach, cancel."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable

import httpx
import pytest
from ag_ui.core import EventType, RunAgentInput, TextMessageContentEvent

from backend.platform import threads as threads_mod
from backend.platform.identity import Caller, scope_for
from backend.server.factory import create_app
from backend.server.live import LiveRun, LiveRuns, ShuttingDown
from backend.server.routes import MAX_TITLE_CHARS
from core.storage import RunBusy
from tests.conftest import fake_settings
from tests.fakes.gateway import FakeGateway, ok, stall_mid_stream
from tests.fakes.runner_rig import CALLER, FAST, Rig, hold_calls, install


@pytest.fixture
async def rig(fake, monkeypatch):
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    rig = Rig(gateway, fake, {"agent_profile": "default"})
    yield rig
    await rig.aclose()


@pytest.fixture
async def replicas(fake, monkeypatch, tmp_path):
    """Three app instances (replicas) on one fake Memory Service, a client into each, and the gateway."""
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    apps = [create_app(fake_settings(**{**FAST, "static_dir": str(tmp_path)}), []) for _ in range(3)]
    headers = {"x-user-email": "alice@example.com"}
    clients = [
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", headers=headers) for app in apps
    ]
    yield gateway, apps, clients
    for app, client in zip(apps, clients, strict=True):
        await client.aclose()
        await app.state.services.memory.aclose()


def _gate() -> tuple[asyncio.Event, asyncio.Event, Callable[[], Awaitable[None]]]:
    """A hold point: ``hold()`` sets ``held``, then waits for ``release``."""
    held, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        held.set()
        await release.wait()

    return held, release, hold


def _body(thread_id: str, run_id: str | None = None) -> dict:
    data = _input(thread_id).model_dump(mode="json", by_alias=True)
    return data if run_id is None else {**data, "runId": run_id}


def _input(thread_id: str, text: str = "hello") -> RunAgentInput:
    return RunAgentInput.model_validate(
        {
            "threadId": thread_id,
            "runId": str(uuid.uuid4()),
            "messages": [{"id": uuid.uuid4().hex, "role": "user", "content": text}],
            "tools": [],
            "context": [],
            "state": {},
            "forwardedProps": {},
        }
    )


def _delta(text: str) -> TextMessageContentEvent:
    return TextMessageContentEvent(message_id="m", delta=text)


async def test_attach_replays_then_follows():
    gate = asyncio.Event()

    async def run(_caller, _input_data):
        yield _delta("a")
        await gate.wait()
        yield _delta("b")

    live_runs = LiveRuns(run)
    live = await live_runs.start(CALLER, _input("t1"))
    first = live.attach()
    assert (await anext(first)).delta == "a"
    with pytest.raises(RunBusy):
        await live_runs.start(CALLER, _input("t1"))
    late = live.attach()  # attaches after "a": gets it replayed
    gate.set()
    assert [e.delta async for e in late] == ["a", "b"]
    assert [e.delta async for e in first] == ["b"]
    assert live_runs.get(CALLER, "t1") is None  # gone once it ends


async def test_attach_re_raises_what_the_run_raised():
    async def run(_caller, _input_data):
        yield _delta("a")
        raise RuntimeError("boom")

    live = await LiveRuns(run).start(CALLER, _input("t1"))
    with pytest.raises(RuntimeError, match="boom"):
        async for _ in live.attach():
            pass


async def test_disconnect_detaches_and_the_run_completes(rig):
    rig.gateway.script(ok("A long answer."))
    services = rig.services()
    live = await services.runner.live.start(CALLER, _input("t1"))
    stream = live.attach()
    async for event in stream:
        if event.type == EventType.TEXT_MESSAGE_CONTENT:
            break
    await stream.aclose()  # the client went away
    await live.task
    view = await services.threads.run_record(CALLER.scope, "t1")
    assert view["status"] == "completed"
    assert live.events[-1].type == EventType.RUN_FINISHED


async def test_cancel_stops_the_run_and_records_it(rig):
    rig.gateway.script(stall_mid_stream("Partial"))
    services = rig.services()
    live = await services.runner.live.start(CALLER, _input("t1"))
    async for event in live.attach():
        if event.type == EventType.TEXT_MESSAGE_CONTENT:
            break
    assert await services.runner.live.cancel(CALLER, "t1")
    assert not await services.runner.live.cancel(CALLER, "t1")  # nothing live any more
    view = await services.threads.run_record(CALLER.scope, "t1")
    assert view["status"] == "cancelled"


async def test_routes(fake, monkeypatch, tmp_path):
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    app = create_app(fake_settings(**{**FAST, "static_dir": str(tmp_path)}), [])
    headers = {"x-user-email": "alice@example.com"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://t", headers=headers
    ) as client:
        try:
            gateway.script(ok("Hi."))
            body = _input("t1").model_dump(mode="json", by_alias=True)
            response = await client.post("/generate/stream", json=body)
            assert response.status_code == 200 and "RUN_FINISHED" in response.text
            # J5: the run ended and left this process; its log replays it, start to result.
            replay = await client.get("/api/threads/t1/run/events")
            assert replay.status_code == 200
            assert replay.text.count("data: ") == response.text.count("data: ")
            assert "Hi." in replay.text and "RUN_FINISHED" in replay.text
            assert (await client.get("/api/threads/nope/run/events")).status_code == 404
            assert (await client.post("/api/threads/t1/run/cancel")).status_code == 404
            title = "\N{GRINNING FACE}" * MAX_TITLE_CHARS  # the most JSON a title can take
            assert (await client.patch("/api/threads/t1", json={"title": title})).status_code == 200
            assert (await client.patch("/api/threads/t1", json={"title": title + "x"})).status_code == 422
            new = {"thread_id": "t2", "title": title + "x"}
            assert (await client.post("/api/threads", json=new)).status_code == 422
            assert len((await client.get("/api/threads")).json()["threads"]) == 1
        finally:
            await app.state.services.memory.aclose()


async def test_a_second_message_on_any_other_replica_gets_409(replicas):
    gateway, apps, clients = replicas
    gateway.script(stall_mid_stream("Partial"))
    first = asyncio.create_task(clients[0].post("/generate/stream", json=_body("t1")))
    await gateway.called()
    for app, client in zip(apps[1:], clients[1:], strict=True):
        response = await client.post("/generate/stream", json=_body("t1"))
        assert response.status_code == 409, response.text
        assert app.state.services.runner.live._runs == {}
    assert gateway.calls == 1  # no other replica ran the agent
    assert (await clients[0].post("/api/threads/t1/run/cancel")).status_code == 200
    assert (await first).status_code == 200


@pytest.mark.parametrize("run_id", [None, ""])  # an empty run id is given one at the input
async def test_a_cancel_from_any_other_replica_stops_the_run(replicas, monkeypatch, no_gc, run_id):
    monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.01)
    gateway, _, clients = replicas
    for other in (1, 2):
        gateway.script(stall_mid_stream("Partial"))
        calls = gateway.calls
        first = asyncio.create_task(clients[0].post("/generate/stream", json=_body(f"t{other}", run_id)))
        await gateway.called(calls)
        assert (await clients[other].get(f"/api/threads/t{other}/run")).json()["run_id"]
        cancel = await clients[other].post(f"/api/threads/t{other}/run/cancel")
        assert (cancel.status_code, cancel.json()) == (202, {"cancel_requested": True})
        assert (await asyncio.wait_for(first, 5)).status_code == 200  # replica 0's stream ends: its run stopped
        assert (await clients[other].get(f"/api/threads/t{other}/run")).json()["status"] == "cancelled"
        assert (await clients[other].post(f"/api/threads/t{other}/run/cancel")).status_code == 404


@pytest.mark.parametrize("run_id", [None, "r1"])
async def test_a_cancel_on_a_replica_refusing_a_second_start_stops_the_run(replicas, monkeypatch, no_gc, run_id):
    """The cancel meets that replica's own start of a second message, or of the named run's retry,
    which the run record then refuses: that stopped nothing, so the cancel goes through the record
    and stops the run on replica A."""
    monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.01)
    gateway, apps, clients = replicas
    gateway.script(stall_mid_stream("Partial"))
    first = asyncio.create_task(clients[0].post("/generate/stream", json=_body("t1", run_id)))
    await gateway.called()
    held, release = hold_calls(monkeypatch, apps[1].state.services.threads, "start_run")
    second = asyncio.create_task(clients[1].post("/generate/stream", json=_body("t1", run_id)))
    await held.wait()
    cancel = asyncio.create_task(clients[1].post("/api/threads/t1/run/cancel", json=run_id and {"run_id": run_id}))
    await asyncio.sleep(0.01)  # the cancel reaches the second start while it is pending
    release.set()
    cancel = await cancel
    assert (cancel.status_code, cancel.json()) == (202, {"cancel_requested": True})
    assert (await second).status_code == 409
    assert (await asyncio.wait_for(first, 5)).status_code == 200
    assert (await clients[1].get("/api/threads/t1/run")).json()["status"] == "cancelled"


async def test_a_message_sent_right_after_a_stop_keeps_its_run(replicas, fake, monkeypatch, no_gc):
    """A stop during replica B's own start, then the message sent again on replica C before B's
    cancel has answered: the cancel stops only B's start, so the new run completes."""
    monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.01)
    gateway, apps, clients = replicas

    async def slow(request):
        await asyncio.sleep(0.1)  # about ten beats
        return ok("Hi.")(request)

    gateway.script(ok("One."), slow)
    assert (await clients[0].post("/generate/stream", json=_body("t1"))).status_code == 200  # an earlier run
    held, release, hold = _gate()

    fake.before_patch(hold)  # B's start's record write
    alice = Caller("alice@example.com", scope_for("alice@example.com"))
    live_runs, resent = apps[1].state.services.runner.live, []
    stop_here = live_runs.cancel

    async def stop_then_resend(caller, thread_id):
        stopped = await stop_here(caller, thread_id)
        resent.append(await apps[2].state.services.runner.live.start(alice, _input("t1")))  # in the gap
        return stopped

    monkeypatch.setattr(live_runs, "cancel", stop_then_resend)
    second = asyncio.create_task(clients[1].post("/generate/stream", json=_body("t1")))
    await held.wait()
    cancel = asyncio.create_task(clients[1].post("/api/threads/t1/run/cancel"))
    await asyncio.sleep(0.01)  # the cancel reaches B's start while its record write is held
    release.set()
    assert ((await cancel).status_code, (await second).status_code) == (200, 200)
    [run] = resent
    await asyncio.wait_for(run.task, 5)
    assert run.events[-1].type == EventType.RUN_FINISHED
    assert (await clients[2].get("/api/threads/t1/run")).json()["status"] == "completed"


async def test_a_delete_on_another_replica_stops_the_run(replicas, monkeypatch, caplog):
    """A delete stops the thread's run from any replica: its next beat finds no record."""
    monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.01)
    gateway, _, clients = replicas
    gateway.script(stall_mid_stream("Partial"))
    first = asyncio.create_task(clients[0].post("/generate/stream", json=_body("t1")))
    await gateway.called()
    assert (await clients[1].delete("/api/threads/t1")).status_code == 200
    assert "RUN_FINISHED" not in (await asyncio.wait_for(first, 5)).text
    assert [r.getMessage() for r in caplog.records if r.levelname == "ERROR"] == []


@pytest.mark.parametrize("run_id", [None, "r1"])
async def test_a_stop_of_a_run_live_here_needs_no_storage(replicas, fake, run_id):
    """The run had started on the replica the stop reaches: the local stop answers it, so a Memory
    Service outage doesn't turn the stop into an error."""
    gateway, _, clients = replicas
    gateway.script(stall_mid_stream("Partial"))
    first = asyncio.create_task(clients[1].post("/generate/stream", json=_body("t1", run_id)))
    await gateway.called()
    fake.fault("GET", "sessions/", status=500, times=None)  # reads fail from here on
    stop = await clients[1].post("/api/threads/t1/run/cancel", json=run_id and {"run_id": run_id})
    assert (stop.status_code, stop.json()) == (200, {"cancelled": True})
    assert (await asyncio.wait_for(first, 5)).status_code == 200


async def test_a_cancel_naming_another_run_leaves_the_run_live_here(replicas, monkeypatch, no_gc):
    monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.01)
    gateway, _, clients = replicas
    gateway.script(stall_mid_stream("Partial"))
    first = asyncio.create_task(clients[1].post("/generate/stream", json=_body("t1", "r2")))
    await gateway.called()
    assert (await clients[1].post("/api/threads/t1/run/cancel", json={"run_id": "r1"})).status_code == 404
    await asyncio.sleep(0.05)  # several beats: nothing was marked
    assert not first.done()
    assert (await clients[1].post("/api/threads/t1/run/cancel", json={"run_id": "r2"})).status_code == 200
    assert (await asyncio.wait_for(first, 5)).status_code == 200


async def test_a_cancel_naming_a_run_not_recorded_yet_finds_no_run_and_makes_no_thread(replicas):
    """The chat UI sends that Stop again until the run's record exists."""
    _, _, clients = replicas
    assert (await clients[0].post("/api/threads/t1/run/cancel", json={"run_id": "r1"})).status_code == 404
    assert (await clients[0].get("/api/threads")).json()["threads"] == []


async def test_a_run_cancelled_before_its_first_step_frees_the_thread(monkeypatch):
    """The cancel reaches the run's task before it ever ran, so the task's own cleanup never
    runs: the start cleans up instead, or the thread is busy here until a restart."""
    real = asyncio.create_task

    def cancelled_at_once(coro, **kwargs):
        task = real(coro, **kwargs)
        if (kwargs.get("name") or "").startswith("run-"):
            task.cancel()
        return task

    async def run(_caller, _input_data):
        yield _delta("a")

    monkeypatch.setattr(asyncio, "create_task", cancelled_at_once)
    live_runs = LiveRuns(run)
    live = await live_runs.start(CALLER, _input("t1"))
    assert live.done and live_runs.get(CALLER, "t1") is None
    monkeypatch.setattr(asyncio, "create_task", real)
    assert [e.delta async for e in (await live_runs.start(CALLER, _input("t1"))).attach()] == ["a"]


async def test_events_reader_waits_for_a_start_here_then_follows_that_run(rig, monkeypatch):
    """A reload during a follow-up's start follows the new run, not the thread's previous one."""
    rig.gateway.script(ok("One."), ok("Two."))
    services = rig.services()
    first = await services.runner.live.start(CALLER, _input("t1"))
    await first.task
    held, release = hold_calls(monkeypatch, services.threads, "start_run")
    starting = asyncio.create_task(services.runner.live.start(CALLER, _input("t1", "again")))
    await held.wait()
    reader = asyncio.create_task(services.runner.stream(CALLER, "t1"))
    await asyncio.sleep(0.01)  # the reader comes in while the start waits
    release.set()
    second = await starting
    events = [e async for _, e in await reader]
    assert events[0].run_id == second.run_id != first.run_id
    assert events[-1].type == EventType.RUN_FINISHED


async def test_events_reader_follows_the_run_on_record_once_a_start_here_is_refused(rig, monkeypatch):
    """The start loses the thread to a run on another replica: the reader follows that run."""
    rig.gateway.script(stall_mid_stream("Partial"))
    there, here = rig.services(), rig.services()
    other = await there.runner.live.start(CALLER, _input("t1"))
    held, release = hold_calls(monkeypatch, here.threads, "start_run")
    starting = asyncio.create_task(here.runner.live.start(CALLER, _input("t1", "again")))
    await held.wait()
    reader = asyncio.create_task(here.runner.stream(CALLER, "t1"))
    await asyncio.sleep(0.01)  # the reader comes in while the start waits
    release.set()
    with pytest.raises(RunBusy):
        await starting
    events = await reader
    assert (await asyncio.wait_for(anext(events), 5))[1].run_id == other.run_id
    await events.aclose()
    await there.runner.live.cancel(CALLER, "t1")


def _hold_start(rig, services, where: str) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold the run's start at ``where``: its record write, or after it, before the first event."""
    held, release, hold = _gate()
    if where == "record write":
        rig.fake.before_patch(hold)
    else:
        tokens = services.runner._tokens

        async def slow_tokens(caller, thread_id, *, keep):
            if keep:
                await hold()
            await tokens(caller, thread_id, keep=keep)

        services.runner._tokens = slow_tokens
    return held, release


@pytest.mark.parametrize("where", ["record write", "after it"])
@pytest.mark.parametrize("stop", ["cancel", "shutdown"])
async def test_a_stop_during_the_start_leaves_no_running_record(rig, stop, where):
    rig.gateway.script(ok("Hi."))
    services = rig.services()
    await services.threads.ensure_thread(CALLER.scope, "t1")
    held, release = _hold_start(rig, services, where)
    starting = asyncio.create_task(services.runner.live.start(CALLER, _input("t1")))
    await held.wait()
    if stop == "cancel":
        stopping = asyncio.create_task(services.runner.live.cancel(CALLER, "t1"))
    else:
        services.runner.live.shutdown()
        stopping = asyncio.create_task(services.runner.live.aclose())
    await asyncio.sleep(0.01)  # the stop reaches the run while its start is held
    release.set()
    await stopping
    if stop == "cancel":
        assert (await starting).done
    else:
        with pytest.raises(ShuttingDown):
            await starting
    view = await services.threads.run_record(CALLER.scope, "t1")
    assert view["status"] == ("cancelled" if stop == "cancel" else "interrupted")
    assert services.runner.live.get(CALLER, "t1") is None
    assert rig.gateway.calls == 0


async def test_a_second_stop_during_the_start_write_still_ends_the_record(rig):
    services = rig.services()
    await services.threads.ensure_thread(CALLER.scope, "t1")
    held, release = _hold_start(rig, services, "record write")
    starting = asyncio.create_task(services.runner.live.start(CALLER, _input("t1")))
    await held.wait()
    cancelling = asyncio.create_task(services.runner.live.cancel(CALLER, "t1"))
    await asyncio.sleep(0.01)
    services.runner.live.shutdown()  # cancels the run's task again, while it waits for the write
    await asyncio.sleep(0.01)
    release.set()
    await cancelling
    with pytest.raises(ShuttingDown):
        await starting
    assert (await services.threads.run_record(CALLER.scope, "t1"))["status"] == "interrupted"
    assert services.runner.live.get(CALLER, "t1") is None


async def test_a_cancel_during_a_start_that_fails_is_logged(rig, caplog):
    services = rig.services()
    await services.threads.ensure_thread(CALLER.scope, "t1")
    held, release = _hold_start(rig, services, "record write")
    rig.fake.fault("POST", "sessions/{id}/events/batch/", status=500)  # the message post, after the record write
    starting = asyncio.create_task(services.runner.live.start(CALLER, _input("t1")))
    await held.wait()
    stopping = asyncio.create_task(services.runner.live.cancel(CALLER, "t1"))
    await asyncio.sleep(0.01)  # the cancel reaches the run while its start is held
    release.set()
    await stopping
    live = await starting
    assert live.done and live.count == 0  # ended as cancelled, with no error event
    assert "stopped while its start failed" in caplog.text
    assert (await services.threads.run_record(CALLER.scope, "t1"))["status"] == "error"


async def test_cancel_outside_the_run_still_closes_it():
    """A cancel that lands while an event is being published, not inside the run, still
    closes the run's generator, in the run's own task (LangGraph keeps run state in
    contextvars), before ``cancel`` returns."""
    closed_in: list[asyncio.Task | None] = []

    async def run(_caller, _input_data):
        try:
            while True:
                yield _delta("a")
                await asyncio.sleep(0)  # a real run awaits between events; start waits for the first
        finally:
            closed_in.append(asyncio.current_task())

    live_runs = LiveRuns(run)
    live = await live_runs.start(CALLER, _input("t1"))
    published = asyncio.Event()

    async def stuck_publish(event=None, error=None):
        if event is None:
            return
        published.set()
        await asyncio.Event().wait()  # the cancel lands here

    live._publish = stuck_publish
    await published.wait()
    assert await live_runs.cancel(CALLER, "t1")
    assert closed_in == [live.task]


async def test_a_second_stop_in_a_starts_cleanup_leaves_a_newer_run_in_place():
    """The second cancel ends the task in its last publish, after its entry is gone."""

    async def run(_caller, _input_data):
        await asyncio.Event().wait()
        yield _delta("a")

    async def turns():
        for _ in range(10):
            await asyncio.sleep(0)

    live_runs = LiveRuns(run)
    start = asyncio.create_task(live_runs.start(CALLER, _input("t1")))
    await turns()
    live = live_runs.get(CALLER, "t1")
    assert live is not None and live.task is not None
    async with live._changed:  # holds the last publish
        live.task.cancel()
        await turns()
        assert live_runs.get(CALLER, "t1") is None
        live.task.cancel()
        live_runs._runs[(CALLER.scope, "t1")] = newer = LiveRun("r2")  # a newer start took the thread
        await turns()
    await start
    assert live_runs.get(CALLER, "t1") is newer


async def test_deleting_a_thread_cancels_its_live_run(rig):
    rig.gateway.script(stall_mid_stream("Partial"))
    services = rig.services()
    live = await services.runner.live.start(CALLER, _input("t1"))
    async for event in live.attach():
        if event.type == EventType.TEXT_MESSAGE_CONTENT:
            break
    assert await services.runner.delete_thread(CALLER, "t1")
    assert live.task.done() and services.runner.live.get(CALLER, "t1") is None
