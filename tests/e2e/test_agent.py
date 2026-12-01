"""End-to-end checks against a running backend (local or a DataRobot workload), with a real model
and the default agent profile. Skipped unless ``E2E_URL`` is set; ``task smoke`` sets it.

    E2E_URL=http://localhost:8765 uv run pytest tests/e2e -s
    E2E_URL=https://app.datarobot.com/api/v2/endpoints/workloads/<id> E2E_TOKEN=$DATAROBOT_API_TOKEN uv run pytest tests/e2e -s

``E2E_PAUSE=1`` (with ``-s``) waits before approving so you can restart the server and check the
run resumes from its stored checkpoint.
"""

from __future__ import annotations

import json
import os
import time
import uuid

import pytest

from tests.e2e.agui import approval_turn, delegate_turn, finished, run_input, stream_run, user

PROMPT = "Answer in one short sentence: what is 2 + 2?"  # needs no tool, so no approval pauses the run


def test_whoami(client):
    response = client.get("/api/whoami")
    response.raise_for_status()
    print(response.json())


def test_spa_serves_the_app_config(client):
    if client.base_url.host in ("localhost", "127.0.0.1"):
        pytest.skip("a local backend serves no built frontend")
    response = client.get("/")
    assert response.status_code == 200, response.text[:200]
    assert response.headers["content-type"].startswith("text/html"), response.headers["content-type"]
    assert "window.__APP_CONFIG__" in response.text, "the page has no app config"


def test_chat_survives_a_client_disconnect(client, thread):
    """A chat whose client drops the stream at the first text: the run carries on and finishes,
    and its record and history say so (docs/concepts/runs.md#live-runs)."""
    prompt = "What time is it in Lisbon? Then give me ten facts about the city, one per line."
    with client.stream(
        "POST", "/generate/stream", json=run_input(thread, user(prompt)), headers={"Accept": "text/event-stream"}
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            assert '"RUN_FINISHED"' not in line, "the run ended with no text"
            if '"TEXT_MESSAGE_CONTENT"' in line:
                break
    deadline = time.monotonic() + 180
    while (status := client.get(f"/api/threads/{thread}/run").json()["status"]) == "running":
        assert time.monotonic() < deadline, "the run did not finish within 180s"
        time.sleep(2)
    assert status == "completed", status
    history = client.get(f"/api/threads/{thread}/messages").json()
    assert any(m["role"] == "assistant" for m in history["messages"]), "the reply was not stored"


def test_approval_resumes_and_history_is_stored(client, thread):
    finished(stream_run(client, run_input(thread, user("What time is it in Lisbon?"))))
    approval_turn(client, thread, pause=os.getenv("E2E_PAUSE") == "1")

    history = client.get(f"/api/threads/{thread}/messages").json()
    roles = [m["role"] for m in history["messages"]]
    assert roles.count("user") >= 2 and "tool" in roles, roles
    assert not history["interrupt"], "an approved thread has no pending interrupt"
    assert thread in [t["thread_id"] for t in client.get("/api/threads").json()["threads"]]


def test_delete_thread(client):
    thread_id = str(uuid.uuid4())
    client.post("/api/threads", json={"thread_id": thread_id}).raise_for_status()
    assert client.delete(f"/api/threads/{thread_id}").json() == {"deleted": True}
    assert thread_id not in [t["thread_id"] for t in client.get("/api/threads").json()["threads"]]


def test_delegation_is_attributed(client, thread):
    delegate_turn(client, thread)
    messages = client.get(f"/api/threads/{thread}/messages").json()["messages"]
    assert any(m.get("subagentRunId") for m in messages), "stored history has no subagent messages"


def test_ag_ui_answers(client, thread):
    events = stream_run(client, run_input(thread, user(PROMPT)))
    finished(events)
    assert "".join(e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT"), "the run streamed no text"


def test_chat_completions_answers(client):
    response = client.post("/chat/completions", json={"messages": [{"role": "user", "content": PROMPT}]})
    assert response.status_code == 200, response.text[:500]
    assert response.json()["choices"][0]["message"]["content"], response.text[:500]


def test_chat_completions_streams_an_answer(client):
    body = {"messages": [{"role": "user", "content": PROMPT}], "stream": True}
    with client.stream("POST", "/chat/completions", json=body) as response:
        assert response.status_code == 200, response.read()[:500]
        chunks = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: {")]
    choices = [chunk["choices"][0] for chunk in chunks if chunk.get("choices")]
    # The stop chunk is sent only when the run succeeds; a failure is an error chunk instead.
    assert any(choice["finish_reason"] == "stop" for choice in choices), chunks
    assert "".join(choice["delta"].get("content") or "" for choice in choices), chunks


@pytest.mark.skipif(os.getenv("E2E_A2A") != "1", reason="E2E_A2A is unset")
def test_a2a_message_send_answers(client, thread):
    message = {
        "kind": "message",
        "messageId": str(uuid.uuid4()),
        "role": "user",
        "contextId": thread,  # the thread fixture deletes it afterwards
        "parts": [{"kind": "text", "text": PROMPT}],
    }
    response = client.post(
        "/a2a/", json={"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": message}}
    )
    assert response.status_code == 200, response.text[:500]
    result = response.json().get("result") or {}
    assert result.get("status", {}).get("state") == "completed", response.text[:500]
    reply = "".join(part.get("text", "") for artifact in result.get("artifacts", []) for part in artifact["parts"])
    assert reply, response.text[:500]
