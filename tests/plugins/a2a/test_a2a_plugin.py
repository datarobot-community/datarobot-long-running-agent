"""A2APlugin glue: inert without config, A2A_AGENTS parsing, startup card discovery."""

from __future__ import annotations

import json
import logging
import time

import httpx
import pytest

from backend.platform.credentials import CredentialSpec
from backend.server.factory import build_services, create_app
from plugins.a2a import A2APlugin
from plugins.a2a.client import fetch_cards, parse_agents
from tests.conftest import fake_settings
from tests.fakes.a2a import StubA2AServer, sync_transport

AGENT = {"name": "remote", "url": "http://remote.test/a2a"}


def test_without_agents_only_the_server_is_on(monkeypatch):
    monkeypatch.delenv("A2A_AGENTS", raising=False)
    ext = build_services(fake_settings(), [A2APlugin()]).extensions
    assert len(ext.routers) == 1 and (ext.subagents, ext.interrupt_handlers) == ([], [])
    assert len(ext.lifespans) == 1  # records in-flight tasks canceled at shutdown
    paths = {r.path for r in ext.routers[0].routes}
    assert paths == {"/a2a", "/a2a/", "/a2a/.well-known/agent-card.json", "/.well-known/agent-card.json"}


def test_parse_agents():
    specs = parse_agents(
        json.dumps(
            [
                {"name": "b", "url": "http://localhost:8096/a2a/", "description": "Remote B"},
                {"name": "c-2", "card_url": "https://c.example/card.json", "auth": "datarobot"},
                {"name": "d_3", "url": "https://d.example/a2a", "auth": {"kind": "token", "provider": "dcorp"}},
            ]
        )
    )
    assert [(s.name, s.card_url, s.auth) for s in specs] == [
        ("b", "http://localhost:8096/a2a/.well-known/agent-card.json", "none"),
        ("c-2", "https://c.example/card.json", "datarobot"),
        ("d_3", "https://d.example/a2a/.well-known/agent-card.json", CredentialSpec("token", "dcorp")),
    ]
    assert specs[0].description == "Remote B"


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("not json", "not valid JSON"),
        ('{"name": "b"}', "JSON list"),
        ('[{"url": "http://x"}]', "name"),
        ('[{"name": "has space", "url": "http://x"}]', "name"),
        ('[{"name": "b", "url": "http://x"}, {"name": "b", "url": "http://y"}]', "twice"),
        ('[{"name": "b", "url": "ftp://x"}]', "http"),
        ('[{"name": "b"}]', "http"),
        ('[{"name": "b", "url": "http://x", "auth": "basic"}]', "auth"),
        ('[{"name": "b", "url": "http://x", "description": 3}]', "description"),
    ],
)
def test_parse_agents_rejects(raw, match):
    with pytest.raises(ValueError, match=match):
        parse_agents(raw)


def test_reachable_agent_becomes_subagent():
    stub = StubA2AServer(description="Answers pings from the card.")
    plugin = A2APlugin(agents=json.dumps([AGENT]), card_transport=sync_transport(stub.app()))
    ext = build_services(fake_settings(), [plugin]).extensions
    (sub,) = ext.subagents
    assert sub["name"] == "remote" and sub["description"] == "Answers pings from the card."
    assert [h.reason for h in ext.interrupt_handlers] == ["a2a_input_required"] and len(ext.lifespans) == 1


def test_unreachable_card_is_logged_and_registered_lazily(caplog, tmp_path):
    def down(request):
        raise httpx.ConnectError("refused", request=request)

    agents = [{**AGENT, "description": "Remote, described by config"}, {"name": "other", "url": "http://o.test/a2a"}]
    plugin = A2APlugin(agents=json.dumps(agents), card_transport=httpx.MockTransport(down))
    with caplog.at_level(logging.WARNING, logger="plugins.a2a.client"):
        app = create_app(fake_settings(static_dir=str(tmp_path)), [plugin])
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

    specs = parse_agents(json.dumps([{"name": f"a{i}", "url": f"http://a{i}.test/x"} for i in range(4)]))
    started = time.monotonic()
    cards = fetch_cards(specs, timeout=0.3, transport=httpx.MockTransport(slow))
    assert time.monotonic() - started < 1.0 and cards == {s.name: None for s in specs}


@pytest.mark.parametrize("module", ["translate", "tasks", "server", "client", "subagent"])
def test_mechanics_import_in_a_fresh_interpreter(module):
    """Each module imports on its own (a2a-sdk has import-order cycles, e.g. its v0.3 adapter)."""
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[3]
    subprocess.run([sys.executable, "-c", f"import plugins.a2a.{module}"], cwd=repo, check=True, capture_output=True)


def test_malformed_settings_fail_at_build(monkeypatch):
    """A bad A2A_* value fails at build with the variable's name (not a 500 per card request)."""
    monkeypatch.delenv("A2A_AGENTS", raising=False)
    for name, value in [
        ("A2A_TIMEOUT", "2m"),
        ("A2A_CARD_TIMEOUT", "x"),
        ("A2A_TASK_TTL_DAYS", "-1"),
        ("A2A_SKILLS", "{not json"),
    ]:
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="A2A_TASK_TTL_DAYS"):
        build_services(fake_settings(), [A2APlugin(skills="null")])
    monkeypatch.setenv("A2A_TASK_TTL_DAYS", "7")
    with pytest.raises(ValueError):
        build_services(fake_settings(), [A2APlugin()])  # the skills JSON
    with pytest.raises(ValueError, match="'id'"):
        build_services(fake_settings(), [A2APlugin(skills='[{"name": "no id"}]')])
    plugin = A2APlugin(skills="null")
    assert (plugin.task_ttl, plugin.skills[0]["id"]) == (7 * 86400, "chat")
    with pytest.raises(ValueError, match="A2A_TIMEOUT"):
        A2APlugin(agents=json.dumps([AGENT])).timeout
