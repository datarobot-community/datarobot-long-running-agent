"""The jdbc plugin end to end on its default ``demo`` source (plugins/jdbc/demo.sql). Skipped unless
``E2E_JDBC=1``: the backend lists jdbc in ``PLUGINS``."""

from __future__ import annotations

import os

import pytest

from tests.e2e.agui import finished, run_input, stream_run, user

pytestmark = pytest.mark.skipif(os.getenv("E2E_JDBC") != "1", reason="E2E_JDBC is unset")


def test_the_agent_queries_the_demo_source(client, thread):
    events = stream_run(client, run_input(thread, user("How many orders in the demo source are pending? Query it.")))
    finished(events)
    assert any(e["type"] == "TOOL_CALL_START" and e["toolCallName"] == "sql_query" for e in events), "no sql_query"
    answer = "".join(e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT")
    assert "30" in answer, answer  # demo.sql: every fourth of 120 orders is pending
