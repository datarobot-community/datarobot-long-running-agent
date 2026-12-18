"""Resume after a restart: a run paused for approval is approved on a new backend process, which
has only the thread's checkpoint log in the Memory Service to resume from.

Starts its own backend, ``backend.main:app`` with the env ``task e2e`` loads, and kills it at the
approval. Skipped unless ``E2E_URL`` is a local backend: a deployed one can't be restarted from here.
"""

from __future__ import annotations

import os
import uuid

import httpx
import pytest

from tests.e2e.agui import approval_turn
from tests.e2e.server import free_port, start, stop


def test_approval_survives_a_backend_restart(tmp_path):
    url = os.getenv("E2E_URL")
    if not url:
        pytest.skip("E2E_URL is unset")
    if httpx.URL(url).host not in ("localhost", "127.0.0.1"):
        pytest.skip("E2E_URL is not a local backend")
    port = free_port()
    log = tmp_path / "backend.log"
    servers = [start("backend.main:app", port, log)]

    def restart(_interrupts):
        # A kill, not a shutdown: nothing may depend on the process flushing state on its way out.
        servers[-1].kill()
        servers[-1].wait(10)
        servers.append(start("backend.main:app", port, log))
        print(f"\n== restarted the backend: pid {servers[0].pid} killed, pid {servers[-1].pid} serving")

    thread_id = str(uuid.uuid4())
    # No keep-alive: a pooled connection would still point at the killed process.
    limits = httpx.Limits(max_keepalive_connections=0)
    timeout = httpx.Timeout(120, read=300)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", limits=limits, timeout=timeout) as client:
            client.post("/api/threads", json={"thread_id": thread_id}).raise_for_status()
            try:
                approval_turn(client, thread_id, max_nudges=3, expect_tool="send_message", before_approve=restart)

                history = client.get(f"/api/threads/{thread_id}/messages").json()
                roles = [m["role"] for m in history["messages"]]
                assert "user" in roles and "tool" in roles, roles
                assert not history["interrupt"], "an approved thread has no pending interrupt"
            finally:
                client.delete(f"/api/threads/{thread_id}")
    except BaseException:
        print(f"\n== backend log, last lines\n{log.read_text()[-3000:]}")
        raise
    finally:
        stop(servers[-1])
