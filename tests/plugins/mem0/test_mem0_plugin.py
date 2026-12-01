"""Mem0Plugin glue: inert by default, the entitlement pre-flight, a dedicated memory space and a failed startup."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

import httpx
import pytest
import requests
from fastapi.testclient import TestClient

import backend.server.factory
import plugins.mem0 as glue
from backend.extensions import Extensions, PluginContext, create_plugin_manager
from backend.platform import telemetry
from backend.platform.memory import MemoryContext
from backend.platform.resilience import RetryTransport
from backend.server.factory import build_services, create_app
from plugins.mem0 import Mem0Plugin
from plugins.mem0 import client as mem0_client
from tests.conftest import fake_settings
from tests.fakes.mem0 import FakeMem0Gateway, SpaceRoutes, StubMemory
from tests.fakes.memory import ENDPOINT, SPACE_ID

MEM0_ENV = (
    "MEM0_SPACE_ID",
    "MEM0_SPACE_KEY",
    "MEM0_LLM_MODEL",
    "MEM0_AGENT_ID",
    "MEM0_TOP_K",
    "MEM0_MAX_CHARS",
    "MEM0_RECALL_TIMEOUT",
    "MEM0_EXTRACT_TIMEOUT",
)
CHAT_KEY = "my-agent"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in MEM0_ENV:
        monkeypatch.delenv(name, raising=False)


def collect(plugin: Mem0Plugin, memory=None, **settings) -> Extensions:
    context = PluginContext(
        settings=fake_settings(**settings), memory=memory, telemetry=telemetry, retry_transport=RetryTransport
    )
    return Extensions.collect(create_plugin_manager([plugin]), context)


def test_hookimpls_match_the_specs():
    create_plugin_manager([Mem0Plugin()])  # check_pending raises on a misspelled hook


def test_settings_from_the_environment(monkeypatch):
    for name, value in {
        "MEM0_SPACE_KEY": "k",
        "MEM0_LLM_MODEL": "m",
        "MEM0_AGENT_ID": "agent",
        "MEM0_TOP_K": "7",
        "MEM0_MAX_CHARS": "900",
        "MEM0_RECALL_TIMEOUT": "0.5",
        "MEM0_EXTRACT_TIMEOUT": "12",
    }.items():
        monkeypatch.setenv(name, value)
    plugin = Mem0Plugin()
    assert (plugin.space_key, plugin.llm_model, plugin.agent_id) == ("k", "m", "agent")
    assert (plugin.top_k, plugin.max_chars, plugin.recall_timeout, plugin.extract_timeout) == (7, 900, 0.5, 12.0)
    (middleware,) = collect(plugin).middleware
    assert (middleware.agent_id, middleware.top_k, middleware.max_chars, middleware.recall_timeout) == (
        "agent",
        7,
        900,
        0.5,
    )
    assert middleware.scheduler.timeout == 12.0 and middleware.holder is plugin


def test_defaults():
    plugin = Mem0Plugin()
    assert plugin.llm_model == "anthropic/claude-haiku-4-5-20251001"
    assert (plugin.top_k, plugin.max_chars, plugin.recall_timeout, plugin.extract_timeout) == (5, 2000, 1.0, 30.0)
    (middleware,) = collect(plugin, memory_space_id=CHAT_KEY).middleware
    assert middleware.agent_id == CHAT_KEY  # the app's memory space


def test_a_bad_number_fails_at_startup(monkeypatch):
    """A malformed MEM0_* number fails at startup, naming the variable."""
    for name, value in {
        "MEM0_TOP_K": "five",
        "MEM0_MAX_CHARS": "2k",
        "MEM0_RECALL_TIMEOUT": "1s",
        "MEM0_EXTRACT_TIMEOUT": "-3",
    }.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="MEM0_EXTRACT_TIMEOUT must not be negative"):
        collect(Mem0Plugin())
    with pytest.raises(ValueError, match="MEM0_TOP_K must be an integer, got 'five'"):
        collect(Mem0Plugin(extract_timeout=30))


def test_explicit_zero_is_not_replaced_by_the_environment(monkeypatch):
    for name, value in {"MEM0_TOP_K": "7", "MEM0_MAX_CHARS": "900", "MEM0_RECALL_TIMEOUT": "0.5"}.items():
        monkeypatch.setenv(name, value)
    plugin = Mem0Plugin(top_k=0, max_chars=0, recall_timeout=0)
    assert (plugin.top_k, plugin.max_chars, plugin.recall_timeout) == (0, 0, 0.0)
    (middleware,) = collect(plugin).middleware
    assert (middleware.top_k, middleware.max_chars, middleware.recall_timeout) == (0, 0, 0.0)


def test_importing_the_glue_does_not_import_mem0():
    """A fresh interpreter: importing the mem0 glue and its non-client mechanics loads neither
    mem0 nor qdrant/posthog. Only client.py imports mem0."""
    code = """
import json, sys
import plugins.mem0, plugins.mem0.middleware, plugins.mem0.recall, plugins.mem0.scheduler
print(json.dumps({"loaded": [m for m in ("mem0", "qdrant_client", "posthog", "plugins.mem0.client") if m in sys.modules]}))
"""
    env = {k: v for k, v in os.environ.items() if k not in MEM0_ENV}
    env |= {"DATAROBOT_ENDPOINT": "https://example.invalid/api/v2", "DATAROBOT_API_TOKEN": "t"}
    repo = Path(__file__).resolve().parents[3]
    out = subprocess.run([sys.executable, "-c", code], cwd=repo, env=env, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout.strip().splitlines()[-1]) == {"loaded": []}


class Connected:
    """Runs the plugin's lifespan over SpaceRoutes with build_client stubbed; records its args."""

    def __init__(self, monkeypatch, routes: SpaceRoutes | None = None, chat_space_id: str = SPACE_ID) -> None:
        self.routes = routes or SpaceRoutes()
        self.memory = StubMemory(self.routes, chat_space_id)
        self.built: dict = {}

        async def build_client(endpoint, token, space_id, **kwargs):
            self.built = {"endpoint": endpoint, "space_id": space_id, **kwargs}
            return object()

        monkeypatch.setattr(mem0_client, "build_client", build_client)
        monkeypatch.setattr(mem0_client.Mem0Gateway, "aclose", lambda self: _noop())

    async def start(self, plugin: Mem0Plugin, **settings) -> Mem0Plugin:
        ext = collect(plugin, self.memory, **{"memory_space_id": CHAT_KEY, **settings})
        async with ext.lifespan():
            assert plugin.gateway is not None
            self.space_id = self.built["space_id"]
        assert plugin.gateway is None  # closed and cleared on shutdown
        return plugin


async def _noop() -> None:
    return None


async def test_startup_creates_a_dedicated_space_with_the_extraction_model(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    c = Connected(monkeypatch)
    await c.start(Mem0Plugin())
    ((method, path, body),) = c.routes.requests
    assert (method, path) == ("POST", "new") and body is not None
    assert body["deduplicationKey"] == f"{CHAT_KEY}-mem0"
    assert body["llmModelName"] == "anthropic/claude-haiku-4-5-20251001"
    # Never the chat space: neither its key nor its id.
    assert c.space_id != SPACE_ID and body["deduplicationKey"] != CHAT_KEY
    assert all(SPACE_ID not in path for _, path, _ in c.routes.requests)
    assert "unsupported" not in caplog.text
    assert (
        f"Mem0: space {c.space_id} (key {CHAT_KEY}-mem0), extraction model anthropic/claude-haiku-4-5-20251001"
        in caplog.text
    )
    # search is never retried (it sits under the recall deadline); add is.
    assert (
        c.built["search_transport"].retries == 0
        and c.built["other_transport"].retries == fake_settings().memory_retries
    )


async def test_startup_adopts_an_existing_space_by_key(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    routes = SpaceRoutes(
        {"old": {"memorySpaceId": "old", "deduplicationKey": f"{CHAT_KEY}-mem0", "llmModelName": "older/model"}}
    )
    c = Connected(monkeypatch, routes)
    await c.start(Mem0Plugin())
    assert c.space_id == "old" and "extraction model older/model" in caplog.text


async def test_pinned_space_id_is_used_as_is(monkeypatch):
    c = Connected(monkeypatch, SpaceRoutes({"pinned": {"memorySpaceId": "pinned"}}))
    await c.start(Mem0Plugin(space_id="pinned"))
    assert [r[:2] for r in c.routes.requests] == [("GET", "pinned")] and c.space_id == "pinned"


async def test_sharing_the_chat_space_works_but_warns(monkeypatch, caplog):
    c = Connected(monkeypatch)
    await c.start(Mem0Plugin(space_id=SPACE_ID))
    assert c.space_id == SPACE_ID
    assert f"Mem0: space {SPACE_ID} is the chat memory space; sharing it is unsupported" in caplog.text


async def test_chat_key_as_mem0_key_also_warns(monkeypatch, caplog):
    """A MEM0_SPACE_KEY that is the chat space's own key adopts the chat space (its model is left as is)."""
    routes = SpaceRoutes({"chat2": {"memorySpaceId": "chat2", "deduplicationKey": CHAT_KEY}})
    c = Connected(monkeypatch, routes, chat_space_id="chat2")
    await c.start(Mem0Plugin(space_key=CHAT_KEY), memory_space_id=None)
    assert c.space_id == "chat2" and "unsupported" in caplog.text


async def test_long_space_key_is_shortened(monkeypatch):
    c = Connected(monkeypatch)
    await c.start(Mem0Plugin(space_key="k" * 100))
    body = c.routes.requests[0][2]
    assert body is not None and len(body["deduplicationKey"]) == 72


async def test_the_startup_limit_bounds_only_the_ping(monkeypatch):
    """The space call has its own timeout and retries, so ``STARTUP_TIMEOUT`` doesn't cut it short."""
    resolve_space = mem0_client.resolve_space

    async def slow(*args, **kwargs):
        await asyncio.sleep(0.05)
        return await resolve_space(*args, **kwargs)

    monkeypatch.setattr(glue, "STARTUP_TIMEOUT", 0.01)
    monkeypatch.setattr(mem0_client, "resolve_space", slow)
    await Connected(monkeypatch).start(Mem0Plugin())


async def test_a_failed_startup_lasts_until_the_next_one(monkeypatch):
    c = Connected(monkeypatch)
    built = mem0_client.build_client

    async def failing(*args, **kwargs):
        raise ValueError("Error: down")

    plugin = Mem0Plugin()
    monkeypatch.setattr(mem0_client, "build_client", failing)
    async with collect(plugin, c.memory, memory_space_id=CHAT_KEY).lifespan():
        assert plugin.app_off_reason() == {"mem0": "startup raised ValueError; remove mem0 from PLUGINS to skip it"}
    monkeypatch.setattr(mem0_client, "build_client", built)
    await c.start(plugin)
    assert plugin.app_off_reason() == {}


async def test_injected_gateway_skips_the_space_and_shutdown_drains(monkeypatch):
    gateway = FakeMem0Gateway(delay={"add": 0.05})
    plugin = Mem0Plugin(gateway=gateway)
    ext = collect(plugin)
    async with ext.lifespan():
        plugin.scheduler.schedule(
            lambda: gateway.add([{"role": "user", "content": "x"}], user_id="u", agent_id="a"), "mem0.add"
        )
    assert gateway.adds and not plugin.scheduler.tasks and gateway.closed
    assert plugin.gateway is gateway


def test_glue_has_no_mem0_import():
    source = Path(glue.__file__).read_text()
    assert "import mem0" not in source and "from mem0" not in source


FIX = "ask your DataRobot admin to enable it, or remove mem0 from PLUGINS"


def entitlement(value):
    return httpx.Response(200, json={"entitlements": [{"name": "ENABLE_AGENTIC_MEMORY_API", "value": value}]})


@pytest.mark.parametrize(
    ("reply", "on"),
    [
        (entitlement(True), True),
        (entitlement(False), False),
        (httpx.Response(403, json={"message": "Forbidden"}), True),
        (entitlement(None), True),
        (httpx.ConnectError("refused"), True),
    ],
    ids=["entitled", "not entitled", "refused token", "odd answer", "unreachable"],
)
def test_preflight_turns_mem0_off_only_when_the_account_lacks_the_entitlement(reply, on, caplog):
    """Only a ``false`` answer turns it off; when the API can't answer, Mem0 starts as it did
    before the check."""
    caplog.set_level(logging.INFO)
    sent: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if isinstance(reply, Exception):
            raise reply
        return reply

    plugin = Mem0Plugin(entitlement_transport=httpx.MockTransport(handle))
    services = build_services(fake_settings(), [plugin])
    services.log_plugin_states(True)
    ((method, url, body, auth),) = [
        (r.method, str(r.url), json.loads(r.content), r.headers["Authorization"]) for r in sent
    ]
    assert (method, url, auth) == ("POST", f"{ENDPOINT}/entitlements/evaluate/", "Bearer t")
    assert body == {"entitlements": [{"name": "ENABLE_AGENTIC_MEMORY_API"}]}
    assert bool(services.extensions.middleware) is on
    if on:  # entitled or no answer: Mem0 starts, and nothing is logged besides its line
        assert "Plugin mem0: on" in caplog.text
        assert [r for r in caplog.records if r.levelno >= logging.WARNING or r.name.startswith("plugins.mem0")] == []
    else:
        assert (
            "Plugin mem0: failed (Mem0 needs the ENABLE_AGENTIC_MEMORY_API entitlement, which this account lacks: "
            f"{FIX}); the app starts without it"
        ) in caplog.text


def test_preflight_is_skipped_with_an_injected_gateway():
    sent: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return entitlement(False)

    plugin = Mem0Plugin(gateway=FakeMem0Gateway(), entitlement_transport=httpx.MockTransport(handle))
    assert plugin.app_preflight(PluginContext(settings=fake_settings(), memory=None)) is None
    assert sent == []


def answer_pings(monkeypatch, reply: tuple[int, bytes] | Exception | None, released: threading.Event) -> list[str]:
    """mem0's ping (its ``requests.get``) answers ``reply``, a status and a body, or raises it;
    ``None`` holds it until ``released`` (5 s at most), then answers as DataRobot does. Returns the URLs
    pinged."""
    pings: list[str] = []

    def answer(url: str, **kwargs) -> requests.Response:
        pings.append(url)
        if isinstance(reply, Exception):
            raise reply
        if reply is None:
            released.wait(5)
        status, body = reply or (200, b'{"org_id": "default", "project_id": "default"}')
        response = requests.Response()
        response.status_code, response.url = status, url
        response._content = body
        return response

    monkeypatch.setattr(requests, "get", answer)
    return pings


class Pool(httpx.AsyncBaseTransport):
    closed = False

    async def aclose(self) -> None:
        self.closed = True


SKIP = "remove mem0 from PLUGINS to skip it"


@pytest.mark.parametrize(
    ("space_id", "reply", "reason"),
    [
        (
            None,
            (403, b'{"detail": "Agentic memory API is not enabled"}'),
            f"ping refused (HTTP 403); Mem0 needs the ENABLE_AGENTIC_MEMORY_API entitlement: {FIX}",
        ),
        (None, (401, b'{"detail": "Invalid token"}'), f"startup raised ValueError (HTTP 401); {SKIP}"),
        (None, None, f"startup raised TimeoutError; {SKIP}"),
        ("missing", (200, b"{}"), f"startup raised DRMemoryNotFoundError (HTTP 404); {SKIP}"),
    ],
    ids=["403", "401", "no answer", "no space"],
)
def test_a_startup_failure_turns_mem0_off_and_the_app_starts(
    fake, monkeypatch, tmp_path, caplog, space_id, reply, reason
):
    """Any failure in Mem0's own startup (its space, mem0's ping) turns it off: its one startup line
    says failed, only a 403 names the entitlement, what it opened is closed, and the app starts
    without it. The fake Memory Service has no ``new/`` route and only the chat space, so the ping
    cases stub the space and a pinned one 404s. A ping with no answer is given up on at the limit;
    its thread, released once startup is over, builds a client over the closed transports and logs
    nothing."""

    async def resolve_space(*args, **kwargs):
        return "mem0-space", None

    opened: list[Pool] = []

    def pools() -> tuple[Pool, Pool]:
        opened.extend((Pool(), Pool()))
        return opened[0], opened[1]

    monkeypatch.setattr(backend.server.factory, "MemoryContext", lambda s: MemoryContext(s, transport=fake.transport))
    if space_id is None:
        monkeypatch.setattr(mem0_client, "resolve_space", resolve_space)
    monkeypatch.setattr(mem0_client, "pools", pools)
    released = threading.Event()
    if reply is None:
        monkeypatch.setattr(glue, "STARTUP_TIMEOUT", 0.1)
    pings = answer_pings(monkeypatch, reply, released)
    caplog.set_level(logging.INFO)
    plugin = Mem0Plugin(space_id=space_id, entitlement_transport=httpx.MockTransport(lambda r: entitlement(True)))
    with TestClient(create_app(fake_settings(static_dir=str(tmp_path)), [plugin])) as client:
        released.set()  # startup is over: a held ping may end, and shutdown waits for its thread
        assert client.get("/health").status_code == 200
        assert plugin.gateway is None
    lines = [r for r in caplog.records if r.levelno >= logging.WARNING or r.getMessage().startswith("Plugin mem0:")]
    assert [(r.levelname, r.getMessage()) for r in lines] == [
        ("WARNING", f"Plugin mem0: failed ({reason}); the app starts without it")
    ]
    assert all(pool.closed for pool in opened)
    assert len(pings) == (0 if space_id else 1) and all(p.endswith("/v1/ping/") for p in pings)
