"""OAuth flows: callback results name their flow, status() honours dropped
authorizations, abandoned flows are swept, and the callback query stays out of the access log."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime

import pytest

from backend.platform.credentials import PlatformOAuth
from backend.platform.credentials.platform_oauth import NAMESPACE
from backend.platform.doc_store import MemoryDocStore
from core.storage import APP_SCOPE
from plugins.oauth.connections import FLOW_NAMESPACE, FLOW_TTL, DisplayNames, FlowSweep, OAuthConnections, _flow_id
from plugins.oauth.routes import CALLBACK_PATH, CallbackQueryRedactor
from tests.fakes.oauth import (  # noqa: F401 - the oauth_app fixture
    PROVIDER_ID,
    SCOPE_U,
    FakeAsyncOAuth,
    fake_service,
    oauth_app_fixture,
)
from tests.plugins.oauth.test_oauth_connections import REDIRECT, Clock, params_for

A = "user:a"


def page_message(page) -> dict:
    match = re.search(r"const msg = (\{.*?\});", page.text)
    assert match, page.text
    return json.loads(match.group(1))


@pytest.fixture
def rig(oauth_app):
    return oauth_app()


# --- 1. results name their flow ----------------------------------------------------------------


async def test_authorize_returns_the_flow_id_and_server_start_time(rig):
    body = (await rig.call("POST", "/api/oauth/github/authorize")).json()
    state = body["redirect_url"].rsplit("state=", 1)[1]
    assert body["flow"] == _flow_id(state) and body["flow"] != state  # the hash, not the state
    assert datetime.fromisoformat(body["started_at"]).tzinfo is not None


async def test_success_page_names_its_flow_and_provider(rig):
    state = await rig.authorize()
    msg = page_message(await rig.callback(state))
    assert msg == {"type": "agent-oauth", "provider": "github", "flow": _flow_id(state), "ok": True, "error": None}


@pytest.mark.parametrize("case", ["cancelled", "expired", "other-user", "exchange-failed"])
async def test_a_failure_for_a_found_flow_names_that_flow(rig, case):
    state = await rig.authorize()
    who, params = "u", {}
    if case == "cancelled":
        params = {"error": "access_denied"}
    elif case == "expired":
        flow = await rig.services.store.get(FLOW_NAMESPACE, APP_SCOPE, _flow_id(state))
        await rig.services.store.put(
            FLOW_NAMESPACE, APP_SCOPE, _flow_id(state), {**flow, "created_at": flow["created_at"] - FLOW_TTL - 1}
        )
    elif case == "other-user":
        who = "mallory"
    else:

        async def broken(**_):
            raise RuntimeError("upstream said s3cret-body")

        rig.component.exchange_code = broken
    page = await rig.callback(state, who, **params)
    msg = page_message(page)
    assert page.status_code == 400 and msg["ok"] is False
    assert msg["provider"] == "github" and msg["flow"] == _flow_id(state)
    assert "s3cret" not in page.text


@pytest.mark.parametrize("case", ["replayed", "unknown-state", "no-state"])
async def test_a_link_no_flow_matches_names_no_flow(rig, case):
    """A replayed, forged or stateless callback (any tab) must not decline a pending connect."""
    state = await rig.authorize()
    if case == "replayed":
        await rig.callback(state)
    page = await rig.callback({"replayed": state, "unknown-state": "forged", "no-state": None}[case])
    msg = page_message(page)
    assert page.status_code == 400 and msg["ok"] is False
    assert msg["provider"] is None and msg["flow"] is None


async def test_two_pending_flows_get_different_ids(rig):
    first = (await rig.call("POST", "/api/oauth/github/authorize")).json()["flow"]
    second = (await rig.call("POST", "/api/oauth/github/authorize")).json()["flow"]
    assert first != second


# --- 2. status() and dropped authorizations ----------------------------------------------------


@pytest.fixture
def conns(memory):
    store = MemoryDocStore(memory)
    platform = PlatformOAuth(FakeAsyncOAuth([PROVIDER_ID]), {"github": PROVIDER_ID}, store)
    clock = Clock()
    service = fake_service(lambda: platform.component)
    return OAuthConnections(platform, store, DisplayNames(), clock, service=service), store, clock


async def test_status_treats_a_dropped_authorization_as_disconnected(conns, monkeypatch):
    conns, store, _ = conns
    await conns.finish(A, params_for((await conns.start(A, "github", REDIRECT)).url))
    (before,) = await conns.status(A)
    assert before["connected"] is True and before["connected_at"]

    async def failing_delete(*_):
        raise RuntimeError("store down")

    # PlatformOAuth gives up on the authorization but can't delete its doc: it stays in the store.
    monkeypatch.setattr(store, "delete", failing_delete)
    await conns.platform._drop_authorization(A, "github", "auth-2")
    assert (await store.get(NAMESPACE, A, "github"))["authorization_id"] == "auth-2"
    (after,) = await conns.status(A)
    assert after["connected"] is False and after["account"] is None and after["connected_at"] is None


async def test_reconnecting_after_a_drop_is_connected_again(conns, monkeypatch):
    conns, store, _ = conns
    await conns.finish(A, params_for((await conns.start(A, "github", REDIRECT)).url))
    conns.platform._dropped.add((A, "github", "auth-2"))
    await conns.finish(A, params_for((await conns.start(A, "github", REDIRECT)).url))  # a new authorization id
    (status,) = await conns.status(A)
    assert status["connected"] is True


# --- 3. abandoned flows are swept --------------------------------------------------------------


class CountingStore:
    """Wraps MemoryDocStore, counting list/delete calls."""

    def __init__(self, store: MemoryDocStore) -> None:
        self.inner, self.lists, self.deletes = store, 0, 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    async def list(self, *a):
        self.lists += 1
        return await self.inner.list(*a)

    async def delete(self, *a):
        self.deletes += 1
        return await self.inner.delete(*a)


@pytest.fixture
def sweeping(memory):
    store = CountingStore(MemoryDocStore(memory))
    platform = PlatformOAuth(FakeAsyncOAuth([PROVIDER_ID]), {"github": PROVIDER_ID}, store)
    clock = Clock()
    sweep = FlowSweep(every=60, limit=3)
    service = fake_service(lambda: platform.component)
    return OAuthConnections(platform, store, DisplayNames(), clock, sweep, service=service), store, clock


async def flows(store) -> set[str]:
    return set(await store.inner.list(FLOW_NAMESPACE, APP_SCOPE))


async def test_start_sweeps_expired_flows_and_keeps_live_ones(sweeping):
    conns, store, clock = sweeping
    old = (await conns.start(A, "github", REDIRECT)).flow
    clock.now += FLOW_TTL + 1
    fresh = (await conns.start(A, "github", REDIRECT)).flow
    assert await flows(store) == {fresh}  # the abandoned one is gone, the new one stays
    assert old != fresh


async def test_sweep_is_throttled_per_process_and_bounded(sweeping):
    conns, store, clock = sweeping
    for _ in range(5):
        await conns.start(A, "github", REDIRECT)  # sweeps once (nothing expired yet), then throttled
    assert store.lists == 1 and store.deletes == 0
    clock.now += FLOW_TTL + 1
    await conns.start(A, "github", REDIRECT)
    assert store.lists == 2 and store.deletes == 3  # limit 3 of the 5 expired
    assert len(await flows(store)) == 3  # 2 expired left for a later sweep, plus the new one
    await conns.start(A, "github", REDIRECT)
    assert store.lists == 2  # within `every`: no second sweep
    clock.now += 61
    await conns.start(A, "github", REDIRECT)
    assert store.lists == 3 and len(await flows(store)) == 3  # the last 2 expired went; 3 live


async def test_a_failing_sweep_never_fails_start(sweeping, caplog):
    conns, store, _ = sweeping

    async def broken(*_):
        raise RuntimeError("memory service down")

    store.list = broken
    started = await conns.start(A, "github", REDIRECT)
    assert started.url and started.flow in await flows(store)
    assert "Could not sweep expired OAuth flows: RuntimeError" in caplog.text


async def test_routes_share_one_sweep_across_requests(rig, monkeypatch):
    store = rig.services.store
    calls = []
    original = store.list

    async def counting(namespace, scope):
        calls.append(namespace)
        return await original(namespace, scope)

    monkeypatch.setattr(store, "list", counting)
    for _ in range(3):
        await rig.authorize()
    assert calls.count(FLOW_NAMESPACE) == 1


# --- 5. the callback query stays out of the access log -----------------------------------------


def access_record(path: str) -> logging.LogRecord:
    """The record uvicorn's httptools/h11 protocols log for one request."""
    return logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:5000", "GET", path, "1.1", 400),
        None,
    )


@pytest.mark.parametrize("prefix", ["", "/api/v2/endpoints/workloads/w1"])
def test_redactor_drops_the_callback_query(prefix):
    record = access_record(f"{prefix}{CALLBACK_PATH}?code=c0de-s3cret&state=st-s3cret")
    assert CallbackQueryRedactor().filter(record) is True
    assert record.getMessage() == f'127.0.0.1:5000 - "GET {prefix}{CALLBACK_PATH}?[redacted] HTTP/1.1" 400'


@pytest.mark.parametrize(
    "path", ["/api/threads?limit=5", CALLBACK_PATH, "/api/oauth/callbackx?code=1", "/api/oauth/providers"]
)
def test_redactor_leaves_other_lines_alone(path):
    record = access_record(path)
    CallbackQueryRedactor().filter(record)
    assert path in record.getMessage()


async def test_the_plugin_installs_the_redactor_on_uvicorns_access_logger(rig, caplog):
    access = logging.getLogger("uvicorn.access")
    assert sum(isinstance(f, CallbackQueryRedactor) for f in access.filters) == 1
    caplog.set_level(logging.INFO, logger="uvicorn.access")
    access.info(
        '%s - "%s %s HTTP/%s" %d', "127.0.0.1:5000", "GET", f"{CALLBACK_PATH}?code=c0de-s3cret&state=st-1", "1.1", 200
    )
    assert "s3cret" not in caplog.text and f"{CALLBACK_PATH}?[redacted]" in caplog.text
