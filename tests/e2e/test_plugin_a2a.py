"""The a2a plugin end to end: the agent card is served and its advertised URL answers
``message/send``. Skipped unless ``E2E_A2A=1``: the backend lists a2a in ``PLUGINS``."""

from __future__ import annotations

import os
import uuid

import pytest

pytestmark = pytest.mark.skipif(os.getenv("E2E_A2A") != "1", reason="E2E_A2A is unset")

# The card goes only to a caller with user identity. The DataRobot edge sets this header (and
# overwrites ours); locally there is no edge, so the test sets it.
IDENTITY = {"x-datarobot-user-id": "e2e"}


def test_the_card_is_served_and_its_url_answers(client, thread):
    response = client.get("/a2a/.well-known/agent-card.json", headers=IDENTITY)
    assert response.status_code == 200, response.text[:500]
    card = response.json()
    assert card["name"] and card["url"].endswith("/a2a/"), card
    assert [s["id"] for s in card["skills"]] == ["chat"], card["skills"]

    message = {
        "kind": "message",
        "messageId": str(uuid.uuid4()),
        "role": "user",
        "contextId": thread,  # the thread fixture deletes it afterwards
        "parts": [{"kind": "text", "text": "Answer in one short sentence: what is 2 + 2?"}],
    }
    request = {"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": message}}
    response = client.post(card["url"], json=request)
    assert response.status_code == 200, response.text[:500]
    result = response.json().get("result") or {}
    assert result.get("status", {}).get("state") == "completed", response.text[:500]
    reply = "".join(part.get("text", "") for artifact in result.get("artifacts", []) for part in artifact["parts"])
    assert "4" in reply or "four" in reply.lower(), response.text[:500]
