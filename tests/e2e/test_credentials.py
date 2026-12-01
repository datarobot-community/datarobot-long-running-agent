"""End-to-end checks of the credential seam over AG-UI with a real model: pause with
``credential_required``, resume with the credential, decline, cancel, and a rejected token.

Starts its own local server, ``tests/e2e/credential_probe.py``, with the backend's env
(``task smoke`` loads ``.env``). Skipped unless ``E2E_URL`` is set, like ``test_agent.py``.
A real model may not call the tool; each turn is retried once with a blunter prompt.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import uuid

import httpx
import pytest

from tests.e2e.agui import last_interrupts, run_input, stream_run
from tests.e2e.credential_probe import HEADER, fingerprint

PROMPTS = (
    "Call the probe_whoami tool and tell me what it returns.",
    "Call the `probe_whoami` tool now. Do not answer without calling it.",
)
TOKEN = f"s3cret-{uuid.uuid4().hex[:12]}"


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    """The probe app on a free port; yields (client, log path)."""
    if not os.getenv("E2E_URL"):
        pytest.skip("E2E_URL is unset")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = tmp_path_factory.mktemp("probe") / "server.log"
    with log.open("w") as out:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "tests.e2e.credential_probe:app", "--port", str(port)],
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=httpx.Timeout(120, read=300))
    try:
        deadline = time.monotonic() + 60
        while True:
            assert proc.poll() is None, f"probe server exited:\n{log.read_text()[-2000:]}"
            try:
                if client.get("/health").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            assert time.monotonic() < deadline, "probe server did not start in 60s"
            time.sleep(0.5)
        yield client, log
    finally:
        client.close()
        proc.terminate()
        proc.wait(10)


@pytest.fixture
def thread(server):
    client, _ = server
    thread_id = str(uuid.uuid4())
    yield thread_id
    history = client.get(f"/api/threads/{thread_id}/messages").json()
    assert TOKEN not in json.dumps(history), "the token leaked into stored history"
    client.delete(f"/api/threads/{thread_id}")


def results(events: list[dict]) -> list[str]:
    """Tool results: streamed ones, plus those only in the final MESSAGES_SNAPSHOT (an error
    result the middleware returns without running the tool is not streamed as a result)."""
    streamed = [e.get("content", "") for e in events if e["type"] == "TOOL_CALL_RESULT"]
    snapshots = [e for e in events if e["type"] == "MESSAGES_SNAPSHOT"]
    tool_messages = [
        m.get("content", "") for m in (snapshots[-1]["messages"] if snapshots else []) if m["role"] == "tool"
    ]
    return streamed + tool_messages


def turn(client: httpx.Client, thread_id: str, headers: dict[str, str] | None = None) -> list[dict]:
    """A user turn that calls probe_whoami (one blunter retry)."""
    for prompt in PROMPTS:
        message = {"id": str(uuid.uuid4()), "role": "user", "content": prompt}
        events = stream_run(client, run_input(thread_id, [message]), headers=headers)
        if any(e["type"] == "TOOL_CALL_START" and e.get("toolCallName") == "probe_whoami" for e in events):
            return events
    raise AssertionError(f"the model did not call probe_whoami after {len(PROMPTS)} prompts")


def resume(client: httpx.Client, thread_id: str, interrupts: list[dict], payload: dict | None, headers=None):
    # Like the frontend, each answer echoes the credential its interrupt asked for.
    entries = [
        {
            "interruptId": i["id"],
            "status": "resolved",
            "payload": {**payload, "credential": i["metadata"]["langgraph"]["raw"]["credential"]},
        }
        if payload is not None
        else {"interruptId": i["id"], "status": "cancelled"}
        for i in interrupts
    ]
    events = stream_run(client, run_input(thread_id, [], resume=entries), headers=headers)
    assert TOKEN not in json.dumps(events), "the token leaked into AG-UI events"
    return events


def paused(client: httpx.Client, thread_id: str) -> list[dict]:
    """A turn without the credential: one credential_required pause for probe_whoami."""
    interrupts = last_interrupts(turn(client, thread_id))
    assert len(interrupts) == 1, interrupts
    (interrupt,) = interrupts
    raw = interrupt["metadata"]["langgraph"]["raw"]
    assert interrupt["reason"] == raw["reason"] == "credential_required", interrupt
    assert raw["acquire"] == {"method": "probe", "provider": "probe"}, raw
    assert raw["tool"] == "probe_whoami" and raw["tool_call"] == interrupt.get("toolCallId"), raw
    assert raw["credential"] == {"kind": "token", "provider": "probe", "target": None, "scopes": [], "fields": []}, raw
    assert raw["response_schema"]["required"] == ["acquired", "credential"], raw
    return interrupts


def test_resume_with_the_credential_runs_the_tool(server, thread):
    client, _ = server
    events = resume(client, thread, paused(client, thread), {"acquired": True}, headers={HEADER: TOKEN})
    assert not last_interrupts(events), "paused again"
    assert any(fingerprint(TOKEN) in r for r in results(events)), results(events)


@pytest.mark.parametrize("payload", [{"acquired": False}, None], ids=["declined", "cancelled"])
def test_no_credential_is_an_error_result_not_a_second_pause(server, thread, payload):
    client, _ = server
    events = resume(client, thread, paused(client, thread), payload)
    assert not last_interrupts(events), "paused again"
    assert any("did not connect" in r for r in results(events)), results(events)


def test_rejected_token_is_retried_once_then_an_error(server, thread):
    client, _ = server
    events = turn(client, thread, headers={HEADER: "reject"})
    assert not last_interrupts(events), "paused on a rejected header token"
    assert any("rejected" in r for r in results(events)), results(events)


def test_token_is_not_logged(server):
    _, log = server
    assert TOKEN not in log.read_text()
