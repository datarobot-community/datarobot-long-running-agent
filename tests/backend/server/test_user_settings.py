"""/api/settings: per-user settings on MemoryDocStore, through create_app and the Memory Service fake."""

from __future__ import annotations

from typing import Literal

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError, model_validator

import backend.server.factory
from backend.platform.doc_store import MAX_DOC_CHARS, MemoryDocStore
from backend.platform.identity import IdentityMiddleware, scope_for
from backend.platform.memory import MemoryContext
from backend.server.factory import create_app
from backend.server.routes import settings_router
from backend.server.user_settings import DOC_ID, NAMESPACE, UserSettings, effective, finalize, normalize_patch
from tests.conftest import fake_settings

ALICE = {"x-datarobot-user-id": "alice"}
BOB = {"x-datarobot-user-id": "bob"}
WRITES = ("POST", "PATCH", "DELETE")


def writes(fake) -> list[str]:
    return [k for k in fake.calls if k.startswith(WRITES)]


@pytest.fixture
def client(monkeypatch, fake, tmp_path):
    monkeypatch.setattr(backend.server.factory, "MemoryContext", lambda s: MemoryContext(s, transport=fake.transport))
    application = create_app(fake_settings(static_dir=str(tmp_path)))
    with TestClient(application) as c:  # runs the lifespan, which resolves the space
        fake.reset_calls()
        store = application.state.services.store
        portal = c.portal
        assert portal is not None
        c.stored = lambda user: portal.call(store.get, NAMESPACE, scope_for(user), DOC_ID)
        c.put_stored = lambda user, data: portal.call(store.put, NAMESPACE, scope_for(user), DOC_ID, data)
        yield c


def test_get_defaults_one_call_no_write(client, fake):
    r = client.get("/api/settings", headers=ALICE)
    assert r.status_code == 200 and r.json() == {"theme": None}
    assert fake.total() == 1
    assert fake.live("//da-app/") == []


def test_patch_then_get(client, fake):
    r = client.patch("/api/settings", json={"theme": "dark"}, headers=ALICE)
    assert r.status_code == 200 and r.json() == {"theme": "dark"}
    assert fake.total() == 2  # get + POST (first write)
    assert client.get("/api/settings", headers=ALICE).json() == {"theme": "dark"}


def test_stored_at_namespace_doc_scope(client):
    client.patch("/api/settings", json={"theme": "dark"}, headers=ALICE)
    assert client.stored("alice") == {"theme": "dark"}
    assert (NAMESPACE, DOC_ID) == ("settings", "user")


def test_merge_patch_content_type(client):
    r = client.patch(
        "/api/settings", content=b'{"theme":"light"}', headers={**ALICE, "content-type": "application/merge-patch+json"}
    )
    assert r.status_code == 200 and r.json() == {"theme": "light"}


def test_null_resets(client, fake):
    client.patch("/api/settings", json={"theme": "dark"}, headers=ALICE)
    r = client.patch("/api/settings", json={"theme": None}, headers=ALICE)
    assert r.status_code == 200 and r.json() == {"theme": None}
    assert client.stored("alice") == {}


def test_null_on_missing_doc_writes_nothing(client, fake):
    r = client.patch("/api/settings", json={"theme": None, "gone": None}, headers=BOB)
    assert r.status_code == 200 and r.json() == {"theme": None}
    assert fake.total() == 1  # the get; nothing to remove, so no write
    assert writes(fake) == []
    assert client.stored("bob") is None


def test_null_removes_unknown_stored_key(client):
    client.put_stored("alice", {"theme": "dark", "legacy": 1})
    r = client.patch("/api/settings", json={"legacy": None}, headers=ALICE)
    assert r.status_code == 200 and r.json() == {"theme": "dark"}
    assert client.stored("alice") == {"theme": "dark"}


def test_patch_drops_stale_stored_keys(client):
    client.put_stored("alice", {"theme": "purple", "legacy": 1})
    r = client.patch("/api/settings", json={}, headers=ALICE)
    assert r.status_code == 200 and r.json() == {"theme": None}
    assert client.stored("alice") == {}


@pytest.mark.parametrize(
    "body",
    [{"theme": "purple"}, {"bogus": 1}, {"bogus": None, "x": 1}, {"theme": 1}, {"theme": "dark", "x": 1}, [], "dark"],
)
def test_invalid_patch_422_and_unchanged(client, fake, body):
    client.patch("/api/settings", json={"theme": "dark"}, headers=ALICE)
    fake.reset_calls()
    r = client.patch("/api/settings", json=body, headers=ALICE)
    assert r.status_code == 422
    assert fake.total() == 0  # rejected before any store call
    assert client.stored("alice") == {"theme": "dark"}


def test_per_user(client):
    client.patch("/api/settings", json={"theme": "dark"}, headers=ALICE)
    assert client.get("/api/settings", headers=BOB).json() == {"theme": None}
    assert client.get("/api/settings", headers=ALICE).json() == {"theme": "dark"}
    assert client.stored("bob") is None


def test_unknown_or_invalid_stored_values_tolerated(client):
    client.put_stored("alice", {"theme": "dark", "legacy": 1})
    assert client.get("/api/settings", headers=ALICE).json() == {"theme": "dark"}
    client.put_stored("alice", {"theme": "purple"})
    r = client.get("/api/settings", headers=ALICE)
    assert r.status_code == 200 and r.json() == {"theme": None}


def test_large_stale_key_no_longer_wedges_patch(client, fake):
    client.put_stored("alice", {"legacy": "x" * (MAX_DOC_CHARS - 20)})  # a merge onto this is oversize
    fake.reset_calls()
    r = client.patch("/api/settings", json={"theme": "light"}, headers=ALICE)
    assert r.status_code == 200, r.text
    assert fake.total() == 2  # get + PATCH
    assert client.stored("alice") == {"theme": "light"}
    assert client.patch("/api/settings", json={"theme": "dark"}, headers=ALICE).status_code == 200


# ── a wider model, to reach paths the base model can't ──────────────────────


class Probe(UserSettings):
    note: str | None = None
    density: Literal["compact", "comfortable"] | None = None
    count: int | None = None


@pytest.fixture
def probe(memory):
    api = FastAPI()
    api.add_middleware(IdentityMiddleware)
    api.include_router(settings_router(MemoryDocStore(memory), Probe))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://t", headers=ALICE)


async def test_oversize_missing_and_existing_doc_413(probe, memory, fake):
    store = MemoryDocStore(memory)
    fake.reset_calls()
    r = await probe.patch("/api/settings", json={"note": "x" * (MAX_DOC_CHARS + 1)})
    assert r.status_code == 413
    assert writes(fake) == [] and fake.total() == 1
    assert await store.get(NAMESPACE, scope_for("alice"), DOC_ID) is None

    await probe.patch("/api/settings", json={"theme": "dark"})
    fake.reset_calls()
    r = await probe.patch("/api/settings", json={"note": "x" * (MAX_DOC_CHARS + 1)})
    assert r.status_code == 413
    assert writes(fake) == []
    assert await store.get(NAMESPACE, scope_for("alice"), DOC_ID) == {"theme": "dark"}


async def test_stores_parsed_values(probe, memory):
    r = await probe.patch("/api/settings", json={"count": "3"})
    assert r.json()["count"] == 3
    assert await MemoryDocStore(memory).get(NAMESPACE, scope_for("alice"), DOC_ID) == {"count": 3}


async def test_concurrent_distinct_keys_survive(probe, memory, fake):
    other = MemoryDocStore(memory)
    scope = scope_for("alice")
    await probe.patch("/api/settings", json={"theme": "dark"})
    fake.before_patch(lambda: other.patch(NAMESPACE, scope, DOC_ID, {"density": "compact"}))
    fake.reset_calls()
    r = await probe.patch("/api/settings", json={"note": "n"})
    want = {"theme": "dark", "note": "n", "density": "compact", "count": None}
    assert r.status_code == 200 and r.json() == want
    assert fake.statuses[409] == 1
    assert (await probe.get("/api/settings")).json() == want


class Paired(UserSettings):
    """Cross-field rule, to show the merged document (not just the patch) is validated."""

    density: Literal["compact", "comfortable"] | None = None

    @model_validator(mode="after")
    def compact_needs_theme(self):
        if self.density == "compact" and self.theme is None:
            raise ValueError("compact density needs a theme")
        return self


async def test_merged_document_validated(memory, fake):
    api = FastAPI()
    api.add_middleware(IdentityMiddleware)
    api.include_router(settings_router(MemoryDocStore(memory), Paired))
    c = httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://t", headers=ALICE)
    assert (await c.patch("/api/settings", json={"theme": "dark", "density": "compact"})).status_code == 200
    fake.reset_calls()
    r = await c.patch("/api/settings", json={"theme": None})  # valid patch, invalid result
    assert r.status_code == 422, r.text
    assert writes(fake) == []
    assert await MemoryDocStore(memory).get(NAMESPACE, scope_for("alice"), DOC_ID) == {
        "theme": "dark",
        "density": "compact",
    }


# ── units ────────────────────────────────────────────────────────────────


def test_effective_and_normalize_patch():
    assert effective(None).model_dump() == {"theme": None}
    assert effective({"theme": "light", "gone": 1}).theme == "light"
    assert effective({"theme": 7}).theme is None
    assert normalize_patch({"theme": "dark"}) == {"theme": "dark"}
    assert normalize_patch({"theme": None}) == {"theme": None}
    assert normalize_patch({}) == {}
    assert normalize_patch({"nope": None}) == {"nope": None}  # RFC 7386 removal of a stale key
    for bad in ({"theme": "purple"}, {"nope": 1}):
        with pytest.raises(ValueError):
            normalize_patch(bad)
    assert finalize({"theme": "dark", "gone": 1}) == {"theme": "dark"}
    assert finalize({"theme": "purple"}) == {}
    with pytest.raises(ValidationError):
        finalize({"density": "compact"}, Paired)
