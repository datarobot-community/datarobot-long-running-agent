"""The git_repos plugin end to end on its default allowlist, with no token: a public repo clones
anonymously. Skipped unless ``E2E_GIT_REPOS=1``: the backend lists git_repos in ``PLUGINS``."""

from __future__ import annotations

import os

import pytest

from tests.e2e.agui import finished, run_input, stream_run, user

pytestmark = pytest.mark.skipif(os.getenv("E2E_GIT_REPOS") != "1", reason="E2E_GIT_REPOS is unset")

# About 2.4 GB of release archives: files over max_file_mb are never fetched, so it clones in seconds.
REPO = "datarobot-oss/cli"


def test_the_agent_clones_a_public_repo_and_reads_a_file(client, thread):
    prompt = f"Clone {REPO} and read its README.md. Then tell me in one sentence what the repo is for."
    events = stream_run(client, run_input(thread, user(prompt)))
    finished(events)
    names = {e["toolCallId"]: e["toolCallName"] for e in events if e["type"] == "TOOL_CALL_START"}
    clones = {i for i, n in names.items() if n == "clone_repo"}
    results = [str(e.get("content")) for e in events if e["type"] == "TOOL_CALL_RESULT" and e["toolCallId"] in clones]
    assert any(r.startswith(f"Cloned {REPO} at ") for r in results), results
    assert "read_file" in names.values(), names
    progress = [e["value"] for e in events if e["type"] == "CUSTOM" and e.get("name") == "tool_progress"]
    assert any(p["toolCallId"] in clones for p in progress), "no tool_progress for clone_repo"
