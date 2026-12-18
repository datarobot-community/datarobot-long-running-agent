"""The MEMORY_CALL_COUNTS debug counter: off by default, per endpoint when on."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.platform.doc_store import MemoryDocStore
from backend.platform.memory import MemoryContext, endpoint_key
from backend.server.factory import create_app
from tests.conftest import fake_settings


async def test_default_client_is_unchanged(fake):
    memory = MemoryContext(fake_settings())
    assert memory.calls is None
    hooks = memory._http.event_hooks
    assert hooks["response"] == [] and [h.__qualname__ for h in hooks["request"]] == ["_app_token_hook.<locals>.hook"]
    assert memory._http._transport.__class__.__name__ != "MockTransport"
    await memory.aclose()


async def test_counts_by_method_and_path(fake):
    memory = MemoryContext(fake_settings(memory_call_counts=True), transport=fake.transport)
    store = MemoryDocStore(memory)
    await store.put("ns", "user:x", "d", {"a": 1})
    await store.get("ns", "user:x", "d")
    assert memory.calls is not None
    assert memory.calls.snapshot() == {
        "total": 3,
        "by_endpoint": {
            "GET /api/v2/memory/{id}/": 1,
            "GET /api/v2/memory/{id}/sessions/": 1,
            "POST /api/v2/memory/{id}/sessions/": 1,
        },
    }
    assert memory.calls == fake.calls  # the counter and the fake agree
    await memory.aclose()


def test_endpoint_key_normalises_ids():
    assert endpoint_key("GET", "/api/v2/memory/4c00eb79-74ce-4adc-9b15-7b644f5e19e6/sessions/") == (
        "GET /api/v2/memory/{id}/sessions/"
    )
    assert endpoint_key(
        "PATCH", "/api/v2/memory/5f0000000000000000000001/sessions/6a1b2c3d4e5f60718293a4b5/events/12/"
    ) == ("PATCH /api/v2/memory/{id}/sessions/{id}/events/{id}/")


def test_debug_route_only_with_the_flag(tmp_path):
    off = TestClient(create_app(fake_settings(static_dir=str(tmp_path))))
    assert off.get("/api/debug/memory-calls").status_code == 404

    app = create_app(fake_settings(static_dir=str(tmp_path), memory_call_counts=True))
    calls = app.state.services.memory.calls
    calls["GET /x"] += 2
    on = TestClient(app)
    assert on.get("/api/debug/memory-calls").json() == {"total": 2, "by_endpoint": {"GET /x": 2}}
    assert on.get("/api/debug/memory-calls?reset=1").json()["total"] == 2
    assert on.get("/api/debug/memory-calls").json() == {"total": 0, "by_endpoint": {}}
