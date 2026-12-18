"""Graceful shutdown: no new runs, live runs recorded ``interrupted``, and a real server
process that exits promptly on SIGTERM with a client still attached."""

from __future__ import annotations

import signal
import socket
import subprocess
import sys
import time
import uuid

import httpx
import pytest
from ag_ui.core import EventType, RunAgentInput

from backend.server.live import ShuttingDown
from tests.fakes.gateway import FakeGateway, stall_mid_stream
from tests.fakes.runner_rig import CALLER, Rig, install


def _input(thread_id: str) -> RunAgentInput:
    return RunAgentInput.model_validate(_body(thread_id))


def _body(thread_id: str) -> dict:
    return {
        "threadId": thread_id,
        "runId": str(uuid.uuid4()),
        "messages": [{"id": uuid.uuid4().hex, "role": "user", "content": "hello"}],
        "tools": [],
        "context": [],
        "state": {},
        "forwardedProps": {},
    }


@pytest.fixture
async def rig(fake, monkeypatch):
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    rig = Rig(gateway, fake, {"agent_profile": "default"})
    yield rig
    await rig.aclose()


async def test_shutdown_interrupts_live_runs_and_takes_no_new_ones(rig):
    rig.gateway.script(stall_mid_stream("Partial"))
    services = rig.services()
    live = await services.runner.live.start(CALLER, _input("t1"))
    stream = live.attach()
    async for event in stream:
        if event.type == EventType.TEXT_MESSAGE_CONTENT:
            break

    services.runner.live.shutdown()
    async for _ in stream:  # the attached stream ends
        pass
    with pytest.raises(ShuttingDown):
        await services.runner.live.start(CALLER, _input("t2"))
    await services.runner.live.aclose()
    assert (await services.threads.run_record(CALLER.scope, "t1"))["status"] == "interrupted"
    # Every event the run produced is in its log, for readers on other replicas.
    events, _ = await services.threads.read_events(CALLER.scope, "t1", live.run_id)
    assert len(events) == len(live.events)


def test_sigterm_with_an_attached_client_exits_promptly(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = tmp_path / "server.log"
    with log.open("w") as out:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "tests.fakes.sigterm_app:app", "--port", str(port)],
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    try:
        url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 60
        while True:
            assert proc.poll() is None, log.read_text()[-2000:]
            try:
                if httpx.get(f"{url}/health").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            assert time.monotonic() < deadline, "server did not start"
            time.sleep(0.2)

        headers = {"x-user-email": "alice@example.com"}
        with httpx.stream("POST", f"{url}/generate/stream", json=_body("t1"), headers=headers, timeout=30) as response:
            lines = response.iter_lines()
            for line in lines:
                if "TEXT_MESSAGE_CONTENT" in line:
                    break
            proc.send_signal(signal.SIGTERM)
            started = time.monotonic()
            for _ in lines:  # the server ends the stream itself
                pass
        proc.wait(10)
        assert time.monotonic() - started < 5, "shutdown waited on the attached stream"
        assert 'RUN_STATUSES ["interrupted"]' in log.read_text(), log.read_text()[-2000:]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(10)
