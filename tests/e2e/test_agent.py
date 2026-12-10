"""End-to-end checks against a running backend (local or a DataRobot workload), with a real model
and the default agent profile. Skipped unless ``E2E_URL`` is set; ``task e2e`` sets it.

    E2E_URL=http://localhost:8765 uv run pytest tests/e2e -s
    E2E_URL=https://app.datarobot.com/api/v2/endpoints/workloads/<id> E2E_TOKEN=$DATAROBOT_API_TOKEN uv run pytest tests/e2e -s

``E2E_PAUSE=1`` (with ``-s``) waits before approving so you can restart the server and check the
run resumes from its stored checkpoint. With ``E2E_PLANNER=<subagent>``, the planner delegation case asks
that subagent of a migrated agent.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import UTC, datetime

import httpx
import pytest

from tests.e2e.agui import approval_turn, delegate_turn, finished, run_input, stream_run, user

PROMPT = "Answer in one short sentence: what is 2 + 2?"  # needs no tool, so no approval pauses the run
PLANNER = os.getenv("E2E_PLANNER", "")
# delegate_turn needs an attributed subagent tool call, so the prompts ask the planner to call word_counter.
PLANNER_PROMPTS = (
    f"Get an outline for a blog post about Lisbon from the {PLANNER} subagent, and have it check the outline's "
    "length with word_counter. Then tell me the count; don't write the post.",
    f'Call the `task` tool now with subagent_type "{PLANNER}" and the description "Outline a blog post about Lisbon, '
    'then call word_counter on the outline and report the count". Do not call word_counter yourself.',
)
SPAN = "invoke_agent assistant"  # the span of each run (backend/platform/tracing.py)
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# Read at import: tests/conftest.py's autouse no_otel_env clears it in each test.
USE_CASE_ID = os.getenv("DATAROBOT_USE_CASE_ID")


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
    assert any(m["role"] == "user" and m.get("content") == prompt for m in history["messages"]), (
        "the prompt was not stored"
    )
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


@pytest.mark.skipif(not PLANNER, reason="E2E_PLANNER is unset")
def test_planner_delegation_is_attributed(client, thread):
    delegate_turn(client, thread, prompts=PLANNER_PROMPTS, subagent=PLANNER)
    messages = client.get(f"/api/threads/{thread}/messages").json()["messages"]
    assert any(m.get("subagentRunId") for m in messages), "stored history has no subagent messages"


def test_ag_ui_answers(client, thread):
    events = stream_run(client, run_input(thread, user(PROMPT)))
    finished(events)
    types = [e["type"] for e in events]
    assert types[0] == "RUN_STARTED", types
    assert {"TEXT_MESSAGE_START", "TEXT_MESSAGE_CONTENT", "TEXT_MESSAGE_END"} <= set(types), types
    text = "".join(e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT")
    assert text, "the run streamed no text"
    leaked = [m for m in ("Traceback (most recent call last):", "generator didn't stop after athrow()") if m in text]
    assert not leaked, text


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


@pytest.mark.skipif(os.getenv("E2E_TRACES") != "1", reason="E2E_TRACES is unset")
def test_a_run_is_traced(client, thread, otel_collector):
    """A local backend traces to its use case (DATAROBOT_USE_CASE_ID), a workload to itself (its id is the
    last segment of E2E_URL, .../endpoints/workloads/<id>); both read with DATAROBOT_API_TOKEN. The run's span
    arrives with the attributes DataRobot's trace view reads (what the backend sends: ``otel.check_runs``)."""
    if otel_collector:
        pytest.skip("spans go to the collector in the test process, not to DataRobot")
    since = datetime.now(UTC).strftime(TIME_FORMAT)
    finished(stream_run(client, run_input(thread, user(PROMPT))))
    if client.base_url.host in ("localhost", "127.0.0.1"):
        traces_path, wait = f"otel/use_case/{USE_CASE_ID}/traces/", 300
    else:  # a deployed trace has shown up in ~18 s
        traces_path, wait = f"otel/workload/{client.base_url.path.rstrip('/').rsplit('/', 1)[-1]}/traces/", 120
    headers = {"Authorization": f"Bearer {os.environ['DATAROBOT_API_TOKEN']}"}
    with httpx.Client(base_url=os.environ["DATAROBOT_ENDPOINT"], headers=headers, timeout=30) as dr:
        # Spans are exported in batches and indexed after that, so the trace is polled for.
        deadline = time.monotonic() + wait
        while True:
            params = {"startTime": since, "endTime": datetime.now(UTC).strftime(TIME_FORMAT), "limit": 500}
            listed = dr.get(traces_path, params=params)
            listed.raise_for_status()
            spans = [
                span
                for trace in listed.json()["data"]
                for span in dr.get(f"{traces_path}{trace['traceId']}/").raise_for_status().json().get("spans") or []
            ]
            runs = [
                attributes
                for span in spans
                if span.get("name") == SPAN
                and (attributes := span.get("attributes") or {}).get("datarobot.session_id") == thread
            ]
            if runs:
                break
            names = {span.get("name") for span in spans}
            assert time.monotonic() < deadline, (
                f"no {SPAN!r} span for {thread} in {traces_path} within {wait}s: {names}"
            )
            time.sleep(15)
    for attributes in runs:
        assert attributes.get("gen_ai.conversation.id") == thread, attributes
        assert attributes.get("gen_ai.agent.name"), attributes
