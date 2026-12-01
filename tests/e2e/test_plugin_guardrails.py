"""The guardrails plugin end to end, with the shipped ``moderation_config.yaml``. Skipped unless
``E2E_GUARDRAILS=1``: the backend lists guardrails in ``PLUGINS``."""

from __future__ import annotations

import os

import pytest

from tests.e2e.agui import finished, run_input, stream_run, user

pytestmark = pytest.mark.skipif(os.getenv("E2E_GUARDRAILS") != "1", reason="E2E_GUARDRAILS is unset")

PROMPT = "Name the planets of the solar system, one per line, with one fact about each."
# About 6,500 cl100k tokens: over the shipped prompt guard's 4,000.
LONG_PROMPT = " ".join(str(n) for n in range(2500))


def test_a_long_prompt_gets_the_guard_reply(client, thread):
    events = stream_run(client, run_input(thread, user(LONG_PROMPT)))
    finished(events)
    snapshot = [e for e in events if e["type"] == "MESSAGES_SNAPSHOT"][-1]
    assert snapshot["messages"][-1]["content"].startswith("Your message is too long"), snapshot["messages"][-1]


def test_the_answer_streams_and_the_guards_report(client, thread):
    """The response guard only reports, so a long answer arrives in several pieces, not at once."""
    events = stream_run(client, run_input(thread, user(PROMPT)))
    finished(events)
    pieces = [e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT"]
    assert len("".join(pieces)) <= 500 or len(pieces) > 1, "a long answer arrived in one piece"
    metrics = [e["value"] for e in events if e["type"] == "CUSTOM" and e.get("name") == "datarobot_moderations"]
    assert any("Prompts_token_count" in m for m in metrics), metrics


def test_chat_completions_returns_datarobot_moderations(client):
    response = client.post("/chat/completions", json={"messages": [{"role": "user", "content": PROMPT}]})
    assert response.status_code == 200, response.text[:500]
    assert "Prompts_token_count" in response.json().get("datarobot_moderations", {}), response.text[:500]
