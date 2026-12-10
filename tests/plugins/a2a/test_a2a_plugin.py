"""A2APlugin glue: inert without agents, the a2a section, startup card discovery."""

from __future__ import annotations

import logging
import time

import httpx
import pytest

from backend.platform.credentials import CredentialSpec
from backend.server.factory import build_services, create_app
from plugins.a2a import A2APlugin
from plugins.a2a.client import fetch_cards
from tests.conftest import env_settings, fake_settings
from tests.fakes.a2a import StubA2AServer, sync_transport
from tests.plugins.a2a.test_a2a_client import specs

AGENT = {"url": "http://remote.test/a2a"}


def test_without_agents_only_the_server_is_on():
    plugins = [A2APlugin()]
    ext = build_services(fake_settings(plugins), plugins).extensions
    assert len(ext.routers) == 1 and (ext.subagents, ext.interrupt_handlers) == ([], [])
    assert len(ext.lifespans) == 1  # records in-flight tasks canceled at shutdown
    paths = {r.path for r in ext.routers[0].routes}
    assert paths == {"/a2a", "/a2a/", "/a2a/.well-known/agent-card.json", "/.well-known/agent-card.json"}


def test_agent_specs():
    got = specs(
        {"name": "b", "url": "http://localhost:8096/a2a/", "description": "Remote B"},
        {"name": "c_2", "card_url": "https://c.example/card.json", "auth": "datarobot"},
        {
            "name": "d_3",
            "url": "https://d.example/a2a",
            "auth": {"kind": "token", "provider": "dcorp", "scopes": ["r"]},
        },
        {"name": "e", "registry": {"external_id": "cat-1"}, "auth": "xaa"},
    )
    assert [(s.name, s.card_url, s.auth, s.registry) for s in got] == [
        ("b", "http://localhost:8096/a2a/.well-known/agent-card.json", "none", None),
        ("c_2", "https://c.example/card.json", "datarobot", None),
        ("d_3", "https://d.example/a2a/.well-known/agent-card.json", CredentialSpec("token", "dcorp", ("r",)), None),
        ("e", "", "xaa", ("external_id", "cat-1")),
    ]
    assert got[0].description == "Remote B"


@pytest.mark.parametrize(
    ("section", "match"),
    [
        ({"agents": [{"name": "b", "url": "http://x"}]}, "valid dictionary"),
        ({"agents": {"has space": {"url": "http://x"}}}, "lowercase letters"),
        ({"agents": {"b": {"name": "b", "url": "http://x"}}}, "drop name"),
        ({"agents": {"b": {"url": "ftp://x"}}}, "http"),
        ({"agents": {"b": {}}}, "one of url, card_url or registry"),
        ({"agents": {"b": {"url": "http://x", "card_url": "http://x/card"}}}, "one of url"),
        ({"agents": {"b": {"url": "http://x", "auth": "basic"}}}, "auth"),
        ({"agents": {"b": {"url": "http://x", "auth": {"kind": "token"}}}}, "provider"),
        ({"agents": {"b": {"url": "http://x", "description": 3}}}, "description"),
        ({"agents": {"b": {"url": "http://x", "timeout": 3}}}, "Extra inputs"),
        ({"skills": {"x": {"id": "y"}}}, "drop id"),
        ({"skills": {}}, "at least 1 item"),
        ({"timeout": 0}, "greater than 0"),
        ({"registry_path": "https://x/agentCards/"}, "path under /api/v2"),
        ({"registry_cache_ttl": 60, "registry_soft_cache_ttl": 61}, "can't exceed"),
    ],
)
def test_section_rejects(section, match):
    with pytest.raises(ValueError, match=match):
        fake_settings([A2APlugin()], a2a=section)


def test_default_skills():
    assert [s.id for s in fake_settings([A2APlugin()]).a2a.skills.values()] == ["chat"]


def test_reachable_agent_becomes_subagent():
    stub = StubA2AServer(description="Answers pings from the card.")
    plugin = A2APlugin(card_transport=sync_transport(stub.app()))
    ext = build_services(fake_settings([plugin], a2a={"agents": {"remote": AGENT}}), [plugin]).extensions
    (sub,) = ext.subagents
    assert sub["name"] == "remote" and sub["description"] == "Answers pings from the card."
    assert [h.reason for h in ext.interrupt_handlers] == ["a2a_input_required"] and len(ext.lifespans) == 1


def test_unreachable_card_is_logged_and_registered_lazily(caplog, tmp_path):
    def down(request):
        raise httpx.ConnectError("refused", request=request)

    agents = {"remote": {**AGENT, "description": "Remote, described by config"}, "other": {"url": "http://o.test/a2a"}}
    plugin = A2APlugin(card_transport=httpx.MockTransport(down))
    settings = fake_settings([plugin], static_dir=str(tmp_path), a2a={"agents": agents})
    with caplog.at_level(logging.WARNING, logger="plugins.a2a.client"):
        app = create_app(settings, [plugin])
    subs = {s["name"]: s["description"] for s in app.state.services.extensions.subagents}
    assert subs == {"remote": "Remote, described by config", "other": "Remote A2A agent other"}
    assert "card http://remote.test/a2a/.well-known/agent-card.json unavailable" in caplog.text
    assert "retry on first use" in caplog.text


async def test_card_is_fetched_on_first_use(monkeypatch):
    """A remote that was down at startup works once it is up: its card is fetched on first call."""
    from plugins.a2a.client import Pool, RemoteAgent, RemoteAgentSpec

    stub = StubA2AServer(script=[("completed", "late pong")])
    pool = Pool(timeout=5, transport=httpx.ASGITransport(app=stub.app()))
    remote = RemoteAgent(RemoteAgentSpec("remote", "http://remote.test/a2a/.well-known/agent-card.json"), None, pool)
    result = await remote.ask("ping", context_id="c1")
    assert (result.state, result.text) == ("completed", "late pong") and remote.card is not None
    await pool.aclose()


def test_card_fetch_has_one_deadline():
    def slow(request):
        time.sleep(2)
        return httpx.Response(200, json={})

    slow_specs = specs(*({"name": f"a{i}", "url": f"http://a{i}.test/x"} for i in range(4)))
    started = time.monotonic()
    cards = fetch_cards(slow_specs, timeout=0.3, transport=httpx.MockTransport(slow))
    assert time.monotonic() - started < 1.0 and cards == {s.name: None for s in slow_specs}


@pytest.mark.parametrize("module", ["translate", "tasks", "server", "client", "subagent"])
def test_mechanics_import_in_a_fresh_interpreter(module):
    """Each module imports on its own (a2a-sdk has import-order cycles, e.g. its v0.3 adapter)."""
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[3]
    subprocess.run([sys.executable, "-c", f"import plugins.a2a.{module}"], cwd=repo, check=True, capture_output=True)


def test_section_does_not_import_a2a_sdk():
    """Loading workflow.yaml imports the plugin and its section, never a2a-sdk."""
    import subprocess
    import sys
    from pathlib import Path

    code = "import sys, plugins.a2a, plugins.a2a.config; assert 'a2a' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[3], check=True)


def test_settings_from_env(monkeypatch):
    """Every a2a key reads its env var; a bad value fails at startup, naming the key."""
    env = {
        "A2A_NAME": "Desk",
        "A2A_DESCRIPTION": "Books trips.",
        "A2A_TIMEOUT": "60",
        "A2A_CARD_TIMEOUT": "2",
        "A2A_TASK_TTL_DAYS": "7",
        "A2A_PUBLIC_URL": "https://agents.example/a2a/",
        "A2A_EXTERNAL_ID": "cat-1",
        "A2A_PUBLIC_CARD": "true",
        "A2A_PUBLIC_CARD_SKILLS": "true",
        "AGENT_CARD_REGISTRY_SOURCE": "prefer_enclave",
        "AGENT_CARD_REGISTRY_PATH": "/discovery/agentCards/",
        "AGENT_CARD_REGISTRY_CACHE_TTL": "600",
        "AGENT_CARD_REGISTRY_SOFT_CACHE_TTL": "300",
        "AGENT_CARD_REGISTRY_TIMEOUT": "9",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    a2a = env_settings([A2APlugin()]).a2a
    assert (a2a.name, a2a.description, a2a.timeout, a2a.card_timeout, a2a.task_ttl_days) == (
        "Desk",
        "Books trips.",
        60,
        2,
        7,
    )
    assert (a2a.public_url, a2a.external_id, a2a.public_card, a2a.public_card_skills) == (
        "https://agents.example/a2a/",
        "cat-1",
        True,
        True,
    )
    assert (
        a2a.registry_source,
        a2a.registry_path,
        a2a.registry_cache_ttl,
        a2a.registry_soft_cache_ttl,
        a2a.registry_timeout,
    ) == ("prefer_enclave", "/discovery/agentCards/", 600, 300, 9)
    monkeypatch.setenv("A2A_TASK_TTL_DAYS", "-1")
    with pytest.raises(ValueError, match="task_ttl_days"):
        env_settings([A2APlugin()])
