"""MemoryDocStore against the in-memory Memory Service fake."""

from __future__ import annotations

import re

import pytest

from backend.platform.doc_store import APP_SCOPE, MAX_DOC_CHARS, DocTooLarge, MemoryDocStore, bucket_key, doc_key
from backend.platform.identity import scope_for

ALICE = scope_for("alice@example.com")
BOB = scope_for("bob@example.com")


@pytest.fixture
def store(memory) -> MemoryDocStore:
    return MemoryDocStore(memory)


async def test_round_trip(store, fake):
    assert await store.get("ns", ALICE, "d") is None
    assert await store.put("ns", ALICE, "d", {"a": 1}) == {"a": 1}
    assert await store.get("ns", ALICE, "d") == {"a": 1}
    assert await store.patch("ns", ALICE, "d", {"b": 2}) == {"a": 1, "b": 2}
    assert await store.list("ns", ALICE) == {"d": {"a": 1, "b": 2}}
    assert await store.delete("ns", ALICE, "d") == {"a": 1, "b": 2}
    assert await store.get("ns", ALICE, "d") is None
    assert await store.delete("ns", ALICE, "d") is None
    assert await store.list("ns", ALICE) == {}


async def test_same_doc_id_under_two_scopes_or_namespaces_is_separate(store):
    await store.put("ns", ALICE, "d", {"who": "alice"})
    await store.put("ns", BOB, "d", {"who": "bob"})
    await store.put("other", ALICE, "d", {"who": "alice-other"})
    await store.put("ns", APP_SCOPE, "d", {"who": "app"})
    assert await store.get("ns", ALICE, "d") == {"who": "alice"}
    assert await store.get("ns", BOB, "d") == {"who": "bob"}
    assert await store.get("other", ALICE, "d") == {"who": "alice-other"}
    assert await store.list("ns", ALICE) == {"d": {"who": "alice"}}
    assert await store.list("ns", BOB) == {"d": {"who": "bob"}}
    assert await store.list("ns", APP_SCOPE) == {"d": {"who": "app"}}
    assert await store.list("other", ALICE) == {"d": {"who": "alice-other"}}
    await store.delete("ns", ALICE, "d")
    assert await store.get("ns", BOB, "d") == {"who": "bob"}


async def test_keys_are_hashed_to_fit_the_service_limits(store, fake):
    await store.put("A-Namespace", ALICE, "Some Doc/With:Chars" * 5, {})
    session = fake.live("//da-app/")[0]
    assert re.fullmatch(r"[0-9a-f]{64}", session.dedup)
    assert session.description == f"//da-app/{bucket_key('A-Namespace', ALICE)}/"
    assert re.fullmatch(r"[0-9a-f]{32}", bucket_key("A-Namespace", ALICE))
    assert session.dedup == doc_key("A-Namespace", ALICE, "Some Doc/With:Chars" * 5)
    assert len(session.dedup) <= 72
    # Thread keys are short_hash(scope, thread_id); the "app" prefix keeps the families apart.
    from backend.platform.threads import thread_key

    assert doc_key("ns", ALICE, "t1") != thread_key(ALICE, "t1")


async def test_put_over_an_existing_doc_replaces_it_in_place(store, fake):
    await store.put("ns", ALICE, "d", {"a": 1, "nested": {"x": 1}})
    fake.reset_calls()
    assert await store.put("ns", ALICE, "d", {"b": 2}) == {"b": 2}
    assert fake.total() == 3  # POST (409), GET existing, PATCH
    assert not any(k.startswith("DELETE") for k in fake.calls)
    assert len(fake.live("//da-app/")) == 1
    assert await store.get("ns", ALICE, "d") == {"b": 2}


async def test_concurrent_patch_loses_nothing(store, memory, fake):
    other = MemoryDocStore(memory)
    await store.put("ns", ALICE, "d", {"start": 0})
    fake.before_patch(lambda: other.patch("ns", ALICE, "d", {"b": 2}))
    fake.reset_calls()
    assert await store.patch("ns", ALICE, "d", {"a": 1}) == {"start": 0, "a": 1, "b": 2}
    assert fake.statuses[409] == 1
    assert await store.get("ns", ALICE, "d") == {"start": 0, "a": 1, "b": 2}


async def test_first_patch_racing_a_create_merges_into_it(store, memory, fake):
    other = MemoryDocStore(memory)
    fake.before_post(lambda: other.put("ns", ALICE, "d", {"b": 2}))
    assert await store.patch("ns", ALICE, "d", {"a": 1}) == {"a": 1, "b": 2}
    assert await store.get("ns", ALICE, "d") == {"a": 1, "b": 2}


async def test_merge_patch_semantics(store):
    await store.put("ns", ALICE, "d", {"keep": 1, "drop": 2, "nested": {"x": 1, "y": 2}, "list": [1, 2]})
    result = await store.patch("ns", ALICE, "d", {"drop": None, "nested": {"y": None, "z": 3}, "list": [3]})
    assert result == {"keep": 1, "nested": {"x": 1, "z": 3}, "list": [3]}
    assert await store.patch("ns", ALICE, "new", {"a": None, "b": {"c": None, "d": 1}}) == {"b": {"d": 1}}


async def test_validation(store, fake):
    with pytest.raises(DocTooLarge):
        await store.put("ns", ALICE, "d", {"blob": "x" * MAX_DOC_CHARS})
    with pytest.raises(DocTooLarge):  # counted with non-ASCII escaped, as the service does
        await store.put("ns", ALICE, "d", {"blob": "é" * (MAX_DOC_CHARS // 5)})
    await store.put("ns", ALICE, "d", {"blob": "x" * (MAX_DOC_CHARS - 20)})
    with pytest.raises(DocTooLarge):
        await store.patch("ns", ALICE, "d", {"more": "x" * 100})
    for bad in (
        {"n": float("nan")},
        {"i": float("inf")},
        {1: "int key"},
        {"t": {2: "nested int key"}},
        {"s": {1, 2}},
        {"t": (1, 2)},
    ):
        with pytest.raises(TypeError):
            await store.put("ns", ALICE, "bad", bad)
    with pytest.raises(TypeError):
        await store.put("ns", ALICE, "bad", ["not", "a", "dict"])
    with pytest.raises(TypeError):
        await store.patch("ns", ALICE, "d", {"n": float("nan")})
    for ns, scope, doc_id in (("", ALICE, "d"), ("ns", "", "d"), ("ns", ALICE, ""), ("a\x1fb", ALICE, "d")):
        with pytest.raises(ValueError):
            await store.put(ns, scope, doc_id, {})
    assert fake.live("//da-app/")[0].metadata["data"] == {"blob": "x" * (MAX_DOC_CHARS - 20)}


async def test_values_come_back_as_get_returns_them(store):
    data = {"f": 1.0, "u": "héllo ✓", "n": None, "l": [True, {"x": []}]}
    assert await store.put("ns", ALICE, "d", data) == data == await store.get("ns", ALICE, "d")
    assert await store.patch("ns", ALICE, "d", {"g": 2}) == {**data, "g": 2} == await store.get("ns", ALICE, "d")


async def test_returned_data_is_not_shared_with_the_caller(store):
    data = {"nested": {"x": 1}}
    await store.put("ns", ALICE, "d", data)
    data["nested"]["x"] = 99
    assert await store.get("ns", ALICE, "d") == {"nested": {"x": 1}}


async def test_call_costs(store, fake):
    async def cost(coro) -> int:
        fake.reset_calls()
        await coro
        return fake.total()

    assert await cost(store.put("ns", ALICE, "d", {"a": 1})) == 1
    assert await cost(store.get("ns", ALICE, "d")) == 1
    assert await cost(store.put("ns", ALICE, "d", {"a": 2})) == 3
    assert await cost(store.put("ns", ALICE, "d", {"a": 3}, replace=False)) == 2
    assert await store.get("ns", ALICE, "d") == {"a": 2}
    assert await cost(store.patch("ns", ALICE, "d", {"b": 1})) == 2
    assert await cost(store.patch("ns", ALICE, "missing", {"b": 1})) == 2
    assert await cost(store.patch("ns", ALICE, "absent", {"b": None})) == 1  # nothing to remove
    assert await store.get("ns", ALICE, "absent") is None
    assert await cost(store.delete("ns", ALICE, "d")) == 2
    await store.put("ns", APP_SCOPE, "flow", {"x": 1})
    assert await cost(store.take("ns", APP_SCOPE, "flow")) == 3
    for i in range(150):
        await store.put("many", ALICE, f"d{i}", {"i": i})
    fake.reset_calls()
    listing = await store.list("many", ALICE)
    assert len(listing) == 150 and fake.total() == 2


async def test_delete_then_put_same_key_creates_a_fresh_doc(store, fake):
    await store.put("ns", ALICE, "d", {"v": 1})
    await store.delete("ns", ALICE, "d")
    assert await store.put("ns", ALICE, "d", {"v": 2}) == {"v": 2}
    assert await store.get("ns", ALICE, "d") == {"v": 2}


async def test_take_is_single_use_under_concurrency(store, memory, fake):
    other = MemoryDocStore(memory)
    await store.put("ns", APP_SCOPE, "state", {"x": 1})
    winners = []

    async def competing_take():
        winners.append(await other.take("ns", APP_SCOPE, "state"))

    fake.before_patch(competing_take)
    mine = await store.take("ns", APP_SCOPE, "state")
    results = [mine, *winners]
    assert results.count({"x": 1}) == 1 and results.count(None) == 1
    assert await store.get("ns", APP_SCOPE, "state") is None


async def test_take_retries_a_conflict_from_an_unrelated_write(store, memory, fake):
    other = MemoryDocStore(memory)
    await store.put("ns", APP_SCOPE, "state", {"x": 1})
    fake.before_patch(lambda: other.patch("ns", APP_SCOPE, "state", {"y": 2}))
    assert await store.take("ns", APP_SCOPE, "state") == {"x": 1, "y": 2}
    assert await store.take("ns", APP_SCOPE, "state") is None


# ── the two planned consumers ────────────────────────────────────────────


async def test_consumer_user_settings(store):
    """1e: one settings doc per user, PATCHed by /api/settings."""
    assert await store.get("settings", ALICE, "user") is None
    assert await store.put("settings", ALICE, "user", {"theme": "dark"}) == {"theme": "dark"}
    assert await store.patch("settings", ALICE, "user", {"density": "compact"}) == {
        "theme": "dark",
        "density": "compact",
    }
    assert await store.get("settings", ALICE, "user") == {"theme": "dark", "density": "compact"}
    assert await store.get("settings", BOB, "user") is None
    # A first-ever PATCH (no doc yet) creates it.
    assert await store.patch("settings", BOB, "user", {"theme": "light"}) == {"theme": "light"}


async def test_consumer_oauth_connections_and_flows(store):
    """2.2: a connection per (user, provider), and an app-scope flow per OAuth state."""
    connection = {"authorization_id": "auth-1", "account": "alice-gh", "connected_at": "2026-10-17T00:00:00Z"}
    await store.put("oauth", ALICE, "github", connection)
    await store.put("oauth", ALICE, "google", {**connection, "authorization_id": "auth-2"})
    assert set(await store.list("oauth", ALICE)) == {"github", "google"}
    assert await store.list("oauth", BOB) == {}

    reconnect = {**connection, "authorization_id": "auth-3", "account": "alice-gh-2"}
    assert await store.put("oauth", ALICE, "github", reconnect) == reconnect
    assert (await store.list("oauth", ALICE))["github"] == reconnect

    # The callback only has `state`, so the flow lives in the app scope and carries the user.
    flow = {"scope": ALICE, "provider": "github", "secret": "fernet-sealed-verifier", "created_at": "t"}
    await store.put("oauth-flow", APP_SCOPE, "state-abc", flow)
    assert await store.take("oauth-flow", APP_SCOPE, "state-abc") == flow  # read once
    assert await store.take("oauth-flow", APP_SCOPE, "state-abc") is None
    assert await store.get("oauth-flow", APP_SCOPE, "state-abc") is None

    assert await store.delete("oauth", ALICE, "github") == reconnect  # disconnect
    assert set(await store.list("oauth", ALICE)) == {"google"}


async def test_patch_finalize_runs_on_every_attempt(store, memory, fake):
    other = MemoryDocStore(memory)
    seen: list[dict] = []

    def drop_stale(doc: dict) -> dict:
        seen.append(dict(doc))
        return {k: v for k, v in doc.items() if k != "stale"}

    assert await store.patch("ns", ALICE, "new", {"a": 1, "stale": 1}, finalize=drop_stale) == {"a": 1}
    await store.put("ns", ALICE, "d", {"stale": "x" * (MAX_DOC_CHARS - 20)})  # oversize once merged
    fake.before_patch(lambda: other.patch("ns", ALICE, "d", {"b": 2}, finalize=drop_stale))
    seen.clear()
    assert await store.patch("ns", ALICE, "d", {"a": 1}, finalize=drop_stale) == {"a": 1, "b": 2}
    assert len(seen) == 3 and seen[2]["b"] == 2  # ours, the competing writer's, ours again after the 409

    def reject(doc: dict) -> dict:
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"):
        await store.patch("ns", ALICE, "d", {"a": 2}, finalize=reject)
    assert await store.get("ns", ALICE, "d") == {"a": 1, "b": 2}
