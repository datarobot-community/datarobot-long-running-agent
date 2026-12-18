"""The oauth plugin with a real model: a turn that needs the user's GitHub token pauses with
``credential_required`` and resumes once they connect.

Starts its own app, with only the oauth plugin and the env ``task e2e`` loads, against
``tests/plugins/oauth/mock_server.py`` in place of DataRobot's OAuth service and GitHub. Skipped
unless ``E2E_URL`` is set.
"""

from __future__ import annotations

import json
import os
import uuid

import httpx
import pytest

from tests.e2e.agui import last_interrupts
from tests.e2e.server import free_port, start, stop
from tests.plugins.oauth.smoke import (
    ask,
    check_credential_required,
    consent,
    echoed,
    resume,
    tool_results,
)


def test_a_turn_that_needs_github_resumes_once_the_user_connects(tmp_path):
    if not os.getenv("E2E_URL"):
        pytest.skip("E2E_URL is unset")
    log = tmp_path / "servers.log"
    mock_port = free_port()
    mock_url = f"http://127.0.0.1:{mock_port}"
    servers = [start("tests.plugins.oauth.mock_server:app", mock_port, log)]
    # Its own user, so no real user's connection is read or dropped.
    headers = {"x-datarobot-user-id": f"e2e-oauth-{uuid.uuid4().hex}"}
    thread_id = str(uuid.uuid4())
    try:
        app_port = free_port()
        env = {
            "PLUGINS": "oauth",
            "OAUTH_ENDPOINT": f"{mock_url}/api/v2",
            "OAUTH_PROVIDERS": json.dumps({"github": {"id": "mock-github"}}),
            "OAUTH_EXAMPLE_TOOLS": "true",
            "GITHUB_API_URL": mock_url,
            # Blank, so a token in .env can't serve the tool before the user connects.
            "GITHUB_ACCESS_TOKEN": "",
        }
        servers.append(start("backend.main:app", app_port, log, env))
        timeout = httpx.Timeout(120, read=300)
        with (
            httpx.Client(base_url=f"http://127.0.0.1:{app_port}", headers=headers, timeout=timeout) as client,
            httpx.Client(base_url=mock_url) as mock,
        ):
            try:
                interrupts = last_interrupts(ask(client, thread_id, expect_interrupt=True))
                check_credential_required(interrupts, "github")
                page, _ = consent(client, mock, "github")
                assert page.status_code == 200, page.text
                events = resume(client, thread_id, interrupts, echoed(True))
                assert not last_interrupts(events), last_interrupts(events)
                assert any("octocat/agent-demo" in r for r in tool_results(events)), tool_results(events)
            finally:
                client.delete(f"/api/threads/{thread_id}")
                client.delete("/api/oauth/github")
    except BaseException:
        print(f"\n== server logs, last lines\n{log.read_text()[-3000:]}")
        raise
    finally:
        for proc in servers:
            stop(proc)
