"""DataRobot's agent card registry (plugins/a2a/registry.py), against a fake registry."""

from __future__ import annotations

import asyncio
import logging
import random

import httpx
import pytest

from backend.platform.doc_store import MemoryDocStore
from plugins.a2a.config import Config
from plugins.a2a.registry import Registry, RegistryError, RegistrySettings

KEY = ("workload_id", "wl-1")
CARD = {"name": "remote", "url": "http://remote.test/a2a"}


class FakeRegistry:
    """Answers ``GET /api/v2/agentCards/`` with ``entries`` (``page_size`` per page, with
    ``next`` links), or ``status``; records each call's params without ``limit``."""

    def __init__(self) -> None:
        self.status = 200
        self.entries = [{"agentCard": CARD, "workloadId": "wl-1"}]
        self.page_size = 100
        self.calls: list[tuple[dict, str | None]] = []
        self.reject = set()  # Authorization values answered 401

    def handle(self, request: httpx.Request) -> httpx.Response:
        auth, params = request.headers.get("authorization"), dict(request.url.params)
        assert params.pop("limit") == "100"
        self.calls.append((params, auth))
        if auth in self.reject:
            return httpx.Response(401)
        if self.status != 200:
            return httpx.Response(self.status)
        start = int(params.get("offset", 0))
        end = start + self.page_size
        more = f"http://dr.test/api/v2/agentCards/?limit=100&offset={end}" if end < len(self.entries) else None
        return httpx.Response(200, json={"data": self.entries[start:end], "next": more})


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def dr():
    return FakeRegistry()


@pytest.fixture
def client(dr):
    return httpx.AsyncClient(transport=httpx.MockTransport(dr.handle))


def registry(clock=None, **settings) -> Registry:
    values = {"url": "http://dr.test/api/v2/agentCards/", "token": "app-tok", "hard_ttl": 3600.0, "soft_ttl": 600.0}
    return Registry(RegistrySettings(**{**values, **settings}), clock=clock or Clock(), rng=random.Random(0))


async def test_cached_until_the_soft_ttl(dr, client):
    clock = Clock()
    r = registry(clock)
    assert await r.get(KEY, client) == CARD
    await r.get(KEY, client)
    assert dr.calls == [({"workloadIds": "wl-1"}, "Bearer app-tok")]
    clock.now += 601
    await r.get(KEY, client)
    assert len(dr.calls) == 2


async def test_caller_token_first_then_the_app_token(dr, client, caplog):
    dr.reject = {"Bearer idp-tok"}
    with caplog.at_level(logging.WARNING):
        assert await registry().get(KEY, client, {"Authorization": "Bearer idp-tok"}) == CARD
    assert [auth for _, auth in dr.calls] == ["Bearer idp-tok", "Bearer app-tok"]
    assert "idp-tok" not in caplog.text


async def test_a_rejected_app_token_holds_only_app_token_lookups(dr, client):
    dr.reject = {"Bearer app-tok"}
    clock = Clock()
    r = registry(clock)
    with pytest.raises(RegistryError, match="HTTP 401"):
        await r.get(KEY, client)
    with pytest.raises(RegistryError, match="rejected the app token"):
        await r.get(KEY, client)
    assert len(dr.calls) == 1  # held: no request
    assert await r.get(KEY, client, {"Authorization": "Bearer idp-tok"}) == CARD
    assert dr.calls[-1][1] == "Bearer idp-tok"


async def test_a_failed_refresh_serves_the_old_card_until_the_hard_ttl(dr, client):
    clock = Clock()
    r = registry(clock)
    await r.get(KEY, client)
    dr.status, clock.now = 503, clock.now + 601
    assert await r.get(KEY, client) == CARD  # stale, and a cooldown starts
    assert await r.get(KEY, client) == CARD
    assert len(dr.calls) == 2  # the cooldown skipped the second request
    clock.now += 3600
    with pytest.raises(RegistryError, match="cooldown"):
        await r.get(KEY, client)


async def test_a_card_gone_from_the_registry_is_not_served_stale(dr, client):
    clock = Clock()
    r = registry(clock)
    await r.get(KEY, client)
    dr.entries, clock.now = [], clock.now + 601
    with pytest.raises(LookupError):
        await r.get(KEY, client)
    dr.status = 503
    with pytest.raises(RegistryError):
        await r.get(KEY, client)


async def test_the_card_must_carry_the_id_asked_for(dr, client):
    dr.entries = [{"agentCard": CARD, "workloadId": "wl-2"}]
    with pytest.raises(LookupError, match="wl-1"):
        await registry().get(KEY, client)


async def test_duplicate_ids_take_the_first_card(dr, client):
    dr.entries = [{"agentCard": {"name": n}, "externalId": "cat-1"} for n in ("a", "b")]
    assert (await registry().get(("external_id", "cat-1"), client))["name"] == "a"


async def test_a_new_replica_reads_the_card_from_the_store(dr, client, memory):
    store = MemoryDocStore(memory)
    first = registry()
    first.store = store
    await first.get(KEY, client)
    dr.status = 503
    second = registry()
    second.store = store
    assert await second.get(KEY, client) == CARD


async def test_refresh_fetches_what_is_not_fresh(dr, client):
    clock = Clock()
    r = registry(clock)
    r.register(KEY)
    await r.refresh(client)
    await r.refresh(client)
    assert len(dr.calls) == 1
    clock.now += 601
    dr.status = 503
    with pytest.raises(RegistryError):
        await r.refresh(client)


def test_background_refresh_backs_off_with_jitter():
    r = registry(soft_ttl=600.0)
    assert 150 <= r.sleep_seconds(0) <= 450  # half the soft TTL, +/-50 %
    assert 300 <= r.sleep_seconds(1) <= 900
    assert r.sleep_seconds(10) <= 900 * 1.5  # capped at the soft TTL here


def test_settings(monkeypatch):
    for name in ("DR_WORKLOAD_EXTERNAL_URL_HOST", "DR_WORKLOAD_EXTERNAL_URL_PREFIX"):
        monkeypatch.delenv(name, raising=False)
    settings = RegistrySettings.from_config(Config(), "https://app.test/api/v2", "tok")
    assert (settings.url, settings.hard_ttl, settings.soft_ttl) == ("https://app.test/api/v2/agentCards/", 86400, 86400)
    enclave = Config(registry_source="prefer_enclave", registry_path="/discovery/agentCards/")
    assert RegistrySettings.from_config(enclave, "https://app.test/api/v2", "tok").url == (
        "https://app.test/api/v2/discovery/agentCards/"
    )  # not in an Enclave
    monkeypatch.setenv("DR_WORKLOAD_EXTERNAL_URL_HOST", "enclave.test")
    monkeypatch.setenv("DR_WORKLOAD_EXTERNAL_URL_PREFIX", "/wl/1")
    assert RegistrySettings.from_config(enclave, "https://app.test/api/v2", "tok").url == (
        "https://enclave.test/api/v2/discovery/agentCards/"
    )
    off = RegistrySettings.from_config(Config(registry_cache_ttl=0), "https://app.test/api/v2", "tok")
    assert (off.hard_ttl, off.soft_ttl, off.timeout) == (0, 0, 30)
    for key, value in [
        ("registry_path", "/api/v2/agentCards/"),
        ("registry_soft_cache_ttl", 999999),
        ("registry_source", "hub"),
    ]:
        with pytest.raises(ValueError, match=key):
            Config.model_validate({key: value})


async def test_background_refresh_runs_while_the_app_is_up(dr, client, monkeypatch):
    r = registry()
    r.register(KEY)
    monkeypatch.setattr(r, "sleep_seconds", lambda failures: 0.0)
    async with r.refreshing(client):
        for _ in range(20):
            await asyncio.sleep(0)
            if dr.calls:
                break
    assert dr.calls and r.fresh(KEY) == CARD


async def test_startup_cards_reach_the_store(dr, client, memory):
    r, store = registry(), MemoryDocStore(memory)
    assert r.fetch_sync([KEY], transport=httpx.MockTransport(dr.handle)) == {KEY: CARD}
    await r.attach(store)
    dr.status = 503
    second = registry()
    second.store = store
    assert await second.get(KEY, client) == CARD


async def test_a_card_the_client_cant_use_keeps_the_old_one(dr, client):
    clock = Clock()

    def check(card):
        if "url" not in card:
            raise ValueError("no url")

    r = Registry(
        RegistrySettings("http://dr.test/api/v2/agentCards/", "app-tok", 3600.0, 600.0), clock=clock, check=check
    )
    await r.get(KEY, client)
    dr.entries, clock.now = [{"agentCard": {"name": "broken"}, "workloadId": "wl-1"}], clock.now + 601
    assert await r.get(KEY, client) == CARD  # the old card, still within the hard TTL
    assert await r.get(KEY, client) == CARD


async def test_one_fetch_serves_every_id_of_the_entry(dr, client):
    dr.entries = [{"agentCard": CARD, "workloadId": "wl-1", "externalId": "cat-1"}]
    r = registry()
    await r.get(KEY, client)
    assert await r.get(("external_id", "cat-1"), client) == CARD
    assert len(dr.calls) == 1


def test_startup_batches_ids_by_kind_and_follows_pages(dr):
    workloads = [f"wl-{i}" for i in range(25)]
    dr.entries = [{"agentCard": {"name": w}, "workloadId": w} for w in workloads]
    dr.page_size = 10
    keys = [("workload_id", w) for w in workloads] + [("external_id", "cat-1")]
    found = registry().fetch_sync(keys, transport=httpx.MockTransport(dr.handle))
    assert [found[k] for k in keys[:25]] == [{"name": w} for w in workloads]
    assert isinstance(found[("external_id", "cat-1")], LookupError)
    first_pages = [p for p, _ in dr.calls if "offset" not in p]
    assert first_pages == [
        {"workloadIds": ",".join(workloads[:20])},
        {"workloadIds": ",".join(workloads[20:])},
        {"externalIds": "cat-1"},
    ]  # 20 ids per request, kinds apart
    assert len(dr.calls) == 3 * 3  # each request reads all 25 entries, 3 pages of 10


async def test_refresh_batches_and_drops_a_card_gone_from_the_registry(dr, client):
    clock = Clock()
    r = registry(clock)
    dr.entries = [{"agentCard": CARD, "workloadId": w} for w in ("wl-1", "wl-2")]
    for key in [("workload_id", "wl-1"), ("workload_id", "wl-2")]:
        r.register(key)
    await r.refresh(client)
    assert dr.calls == [({"workloadIds": "wl-1,wl-2"}, "Bearer app-tok")]
    dr.entries, clock.now = dr.entries[:1], clock.now + 601
    with pytest.raises(RegistryError, match="wl-2"):
        await r.refresh(client)
    assert r.fresh(("workload_id", "wl-1")) == CARD and ("workload_id", "wl-2") not in r._cards


async def test_a_memory_miss_reads_the_store_before_the_registry(dr, client, memory):
    store = MemoryDocStore(memory)
    first = registry()
    first.store = store
    await first.get(KEY, client)
    second = registry()
    second.store = store
    assert await second.get(KEY, client) == CARD
    assert len(dr.calls) == 1  # the second replica didn't ask the registry
