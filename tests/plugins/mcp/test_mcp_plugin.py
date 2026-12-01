"""MCPPlugin glue: configuration, inert by default, and what it contributes."""

from __future__ import annotations

import pytest

from backend.extensions import Extensions, PluginContext, create_plugin_manager
from plugins.mcp import MCPPlugin
from plugins.mcp.middleware import McpToolsMiddleware
from tests.conftest import fake_settings
from tests.fakes.memory import ENDPOINT
from tests.plugins.test_plugin_store import PLUGIN_ENV


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (*PLUGIN_ENV, "SESSION_SECRET_KEY", "MCP_FORWARD_PROVIDERS", "MCP_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)


def collect(plugin: MCPPlugin, memory=None) -> Extensions:
    context = PluginContext(settings=fake_settings(), memory=memory)
    return Extensions.collect(create_plugin_manager([plugin]), context)


def servers(plugin: MCPPlugin) -> dict[str, str]:
    return plugin.servers(PluginContext(settings=fake_settings(), memory=None))


def test_hookimpls_match_the_specs():
    create_plugin_manager([MCPPlugin()])  # check_pending raises on a misspelled hook


def test_inert_without_mcp_servers():
    ext = collect(MCPPlugin())
    assert (ext.tools, ext.middleware, ext.routers, ext.lifespans) == ([], [], [], [])
    assert (ext.credential_resolvers, ext.client_config) == ({}, {})


def test_configured_adds_one_middleware_and_a_lifespan_but_no_resolver(monkeypatch):
    monkeypatch.setenv("MCP_SERVERS", "global")
    ext = collect(MCPPlugin())
    assert [type(m) for m in ext.middleware] == [McpToolsMiddleware]
    assert len(ext.lifespans) == 1 and ext.lifespans[0] is not None
    # The app-token fallback is private to the plugin: it must not join the chain.
    assert ext.credential_resolvers == {} and ext.tools == [] and ext.routers == []


def test_global_url_defaults_to_the_endpoint_and_can_be_overridden(monkeypatch):
    assert servers(MCPPlugin(servers="global")) == {"global": f"{ENDPOINT}/genai/globalmcp/mcp"}
    assert ENDPOINT.endswith("/api/v2")
    monkeypatch.setenv("GLOBAL_MCP_URL", "https://staging.example.com/api/v2/genai/globalmcp/mcp")
    assert servers(MCPPlugin(servers="global")) == {"global": "https://staging.example.com/api/v2/genai/globalmcp/mcp"}


def test_named_servers():
    got = servers(MCPPlugin(servers="global, stub=http://localhost:8767/mcp"))
    assert got == {"global": f"{ENDPOINT}/genai/globalmcp/mcp", "stub": "http://localhost:8767/mcp"}


@pytest.mark.parametrize("value", ["stub", "stub=", "=http://x/mcp", "stub=ftp://x", "a=http://x,a=http://y"])
def test_malformed_mcp_servers_fails_at_startup(value):
    with pytest.raises(ValueError, match="MCP_SERVERS"):
        collect(MCPPlugin(servers=value))


def test_settings_from_the_environment(monkeypatch):
    monkeypatch.setenv("MCP_FORWARD_PROVIDERS", "probe, external")
    monkeypatch.setenv("SESSION_SECRET_KEY", "s" * 32)
    monkeypatch.setenv("MCP_TIMEOUT", "12.5")
    plugin = MCPPlugin()
    assert (plugin.forward, plugin.secret, plugin.timeout) == (["probe", "external"], "s" * 32, 12.5)
