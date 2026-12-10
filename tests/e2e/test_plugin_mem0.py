"""The mem0 plugin end to end: a fact told in one thread is recalled in a new one. Skipped unless
``E2E_MEM0=1``: the backend lists mem0 in ``PLUGINS`` and the account has the
ENABLE_AGENTIC_MEMORY_API entitlement."""

from __future__ import annotations

import os
import time
import uuid

import pytest

from tests.e2e.agui import finished, run_input, stream_run, user

pytestmark = pytest.mark.skipif(os.getenv("E2E_MEM0") != "1", reason="E2E_MEM0 is unset")

WAIT = 60  # seconds: extraction runs in the background after the first run ends


def answer(client, thread_id: str, text: str) -> str:
    events = stream_run(client, run_input(thread_id, user(text)))
    finished(events)
    return "".join(e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT")


def new_thread(client) -> str:
    thread_id = str(uuid.uuid4())
    client.post("/api/threads", json={"thread_id": thread_id}).raise_for_status()
    return thread_id


def test_a_fact_from_one_thread_is_recalled_in_another(client, thread):
    codename = f"zephyr{uuid.uuid4().hex[:6]}"
    answer(client, thread, f"Please remember: my project's codename is {codename}.")
    deadline, reply, threads = time.monotonic() + WAIT, "", []
    try:
        while codename not in reply.lower() and time.monotonic() < deadline:
            time.sleep(5)
            threads.append(new_thread(client))
            reply = answer(client, threads[-1], "What is my project's codename? Answer with the codename only.")
    finally:
        for t in threads:
            client.delete(f"/api/threads/{t}")
    assert codename in reply.lower(), reply
