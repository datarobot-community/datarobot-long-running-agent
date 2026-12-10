"""Fixtures the E2E cases share: a client for ``E2E_URL``, a thread deleted afterwards, and the
span check after every test (``otel.check_runs``)."""

from __future__ import annotations

import os
import uuid
from urllib.parse import urlsplit

import httpx
import pytest

from tests.e2e import agui
from tests.e2e.otel import Collector, check_runs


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


@pytest.fixture(scope="session")
def otel_collector():
    """A collector on the port of a local ``DATAROBOT_OTEL_ENDPOINT``, else None."""
    url = urlsplit(os.getenv("DATAROBOT_OTEL_ENDPOINT", ""))
    if url.hostname not in ("localhost", "127.0.0.1"):
        yield None
        return
    collector = Collector(url.port or 80)
    yield collector
    collector.server.shutdown()


@pytest.fixture(autouse=True)
def check_spans(otel_collector):
    agui.RUNS.clear()
    if otel_collector:
        otel_collector.reset()
    yield
    if otel_collector and agui.RUNS:
        capture = os.getenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "").lower() == "true"
        check_runs(otel_collector, agui.RUNS, capture)
