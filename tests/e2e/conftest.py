"""Fixtures the E2E cases share: a client for ``E2E_URL`` and a thread deleted afterwards."""

from __future__ import annotations

import os
import uuid

import httpx
import pytest


@pytest.fixture(scope="module")
def client():
    url = os.getenv("E2E_URL")
    if not url:
        pytest.skip("E2E_URL is unset")
    token = os.getenv("E2E_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(base_url=url.rstrip("/"), headers=headers, timeout=httpx.Timeout(120, read=300)) as c:
        yield c


@pytest.fixture
def thread(client):
    thread_id = str(uuid.uuid4())
    client.post("/api/threads", json={"thread_id": thread_id}).raise_for_status()
    yield thread_id
    client.delete(f"/api/threads/{thread_id}")
