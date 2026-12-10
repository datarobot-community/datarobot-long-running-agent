"""The mcp plugin end to end on its default, DataRobot Global MCP. Skipped unless ``E2E_MCP=1``: the
backend lists mcp in ``PLUGINS``."""

from __future__ import annotations

import os

import pytest

from tests.e2e.agui import finished, run_input, stream_run, user

pytestmark = pytest.mark.skipif(os.getenv("E2E_MCP") != "1", reason="E2E_MCP is unset")

TOOL = "datarobot_usecases_list"  # read-only, no arguments; every account has a use case


def test_the_agent_calls_a_global_mcp_tool(client, thread):
    events = stream_run(
        client, run_input(thread, user(f"Call the `{TOOL}` tool and tell me how many use cases I have."))
    )
    finished(events)
    calls = {e["toolCallId"] for e in events if e["type"] == "TOOL_CALL_START" and e["toolCallName"] == TOOL}
    assert calls, f"the agent never called {TOOL}"
    results = [str(e.get("content")) for e in events if e["type"] == "TOOL_CALL_RESULT" and e["toolCallId"] in calls]
    # A failed call's result starts with the tool name (plugins/mcp/middleware.py).
    assert results and not any(r.startswith((TOOL, "DataRobot rejected")) for r in results), results
