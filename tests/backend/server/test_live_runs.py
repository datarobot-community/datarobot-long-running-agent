"""Runs that outlive their request (``backend/server/live.py``): detach, attach, cancel."""

from __future__ import annotations

import asyncio
import uuid

import httpx
import pytest
from ag_ui.core import EventType, RunAgentInput, TextMessageContentEvent

from backend.server.factory import create_app
from backend.server.live import LiveRuns, RunBusy
from tests.conftest import fake_settings
from tests.fakes.gateway import FakeGateway, ok, stall_mid_stream
from tests.fakes.runner_rig import CALLER, FAST, Rig, install


@pytest.fixture
async def rig(fake, monkeypatch):
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    rig = Rig(gateway, fake, {"agent_profile": "default"})
    yield rig
    await rig.aclose()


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
    live = live_runs.start(CALLER, _input("t1"))
    first = live.attach()
    assert (await anext(first)).delta == "a"
    with pytest.raises(RunBusy):
        live_runs.start(CALLER, _input("t1"))
    late = live.attach()  # attaches after "a": gets it replayed
    gate.set()
    assert [e.delta async for e in late] == ["a", "b"]
    assert [e.delta async for e in first] == ["b"]
    assert live_runs.get(CALLER, "t1") is None  # gone once it ends


async def test_attach_re_raises_what_the_run_raised():
    async def run(_caller, _input_data):
        yield _delta("a")
        raise RuntimeError("boom")

    live = LiveRuns(run).start(CALLER, _input("t1"))
    with pytest.raises(RuntimeError, match="boom"):
        async for _ in live.attach():
            pass


async def test_disconnect_detaches_and_the_run_completes(rig):
    rig.gateway.script(ok("A long answer."))
    services = rig.services()
    live = services.runner.live.start(CALLER, _input("t1"))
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
    live = services.runner.live.start(CALLER, _input("t1"))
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
        finally:
            await app.state.services.memory.aclose()


async def test_cancel_outside_the_run_still_closes_it():
    """A cancel that lands while an event is being published, not inside the run, still
    closes the run's generator, in the run's own task (LangGraph keeps run state in
    contextvars), before ``cancel`` returns."""
    closed_in: list[asyncio.Task | None] = []

    async def run(_caller, _input_data):
        try:
            while True:
                yield _delta("a")
        finally:
            closed_in.append(asyncio.current_task())

    live_runs = LiveRuns(run)
    live = live_runs.start(CALLER, _input("t1"))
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


async def test_deleting_a_thread_cancels_its_live_run(rig):
    rig.gateway.script(stall_mid_stream("Partial"))
    services = rig.services()
    live = services.runner.live.start(CALLER, _input("t1"))
    async for event in live.attach():
        if event.type == EventType.TEXT_MESSAGE_CONTENT:
            break
    assert await services.runner.delete_thread(CALLER, "t1")
    assert live.task.done() and services.runner.live.get(CALLER, "t1") is None
