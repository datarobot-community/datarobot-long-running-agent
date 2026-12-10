"""MCPPlugin glue: the ``mcp`` section of workflow.yaml and what the plugin contributes."""

from __future__ import annotations

import pytest

from backend.extensions import Extensions, PluginContext, create_plugin_manager
from plugins.mcp import MCPPlugin
from plugins.mcp.middleware import McpToolsMiddleware
from tests.backend.test_plugin_host import PLUGIN_ENV
from tests.conftest import env_settings, fake_settings
from tests.fakes.memory import ENDPOINT


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (*PLUGIN_ENV, "SESSION_SECRET_KEY", "MCP_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)


def context(plugin: MCPPlugin, servers: dict | None = None, **mcp) -> PluginContext:
    settings = fake_settings([plugin], mcp={"servers": servers or {"global": {}}, **mcp})
    return PluginContext(settings=settings, memory=None)


def urls(plugin: MCPPlugin, servers: dict | None = None, **mcp) -> dict[str, str | None]:
    return {n: s.url for n, s in plugin.servers(context(plugin, servers, **mcp)).items()}


def test_hookimpls_match_the_specs():
    create_plugin_manager([MCPPlugin()])  # check_pending raises on a misspelled hook


def test_adds_one_middleware_and_a_lifespan_but_no_resolver():
    plugin = MCPPlugin()
    ext = Extensions.collect(create_plugin_manager([plugin]), context(plugin))
    assert [type(m) for m in ext.middleware] == [McpToolsMiddleware]
    assert len(ext.lifespans) == 1 and ext.lifespans[0] is not None
    # The app-token fallback is private to the plugin: it must not join the chain.
    assert ext.credential_resolvers == {} and ext.tools == [] and ext.routers == []


def test_global_url_defaults_to_the_endpoint_and_can_be_overridden():
    assert urls(MCPPlugin()) == {"global": f"{ENDPOINT}/genai/globalmcp/mcp"}
    assert ENDPOINT.endswith("/api/v2")
    staging = "https://staging.example.com/api/v2/genai/globalmcp/mcp"
    assert urls(MCPPlugin(), global_url=staging) == {"global": staging}


def test_named_servers():
    got = urls(MCPPlugin(), {"global": {}, "stub": {"url": "http://localhost:8767/mcp"}})
    assert got == {"global": f"{ENDPOINT}/genai/globalmcp/mcp", "stub": "http://localhost:8767/mcp"}


@pytest.mark.parametrize(
    ("servers", "error"),
    [
        ({}, "at least 1 item"),
        ([{"name": "a", "url": "http://x"}], "valid dictionary"),
        ({"stub": {}}, "'stub' needs a url"),
        ({"My-Server": {"url": "http://x/mcp"}}, "lowercase letters"),
        ({"a": {"name": "a", "url": "http://x"}}, "drop name"),
        ({"stub": {"url": "ftp://x"}}, "url must be http"),
        ({"a": {"url": "http://x", "xaa": {"token_url": "http://t"}}}, "need auth: xaa"),
        ({"a": {"url": "http://x", "forward_inbound_headers": True}}, "need auth: xaa"),
        ({"a": {"url": "http://x", "auth": "xaa", "forward_providers": ["p"]}}, "needs auth: datarobot"),
        ({"a": {"url": "http://x", "auth": "basic"}}, "auth"),
        ({"a": {"url": "http://x", "extra": 1}}, "Extra inputs"),
    ],
)
def test_malformed_servers_fail_validation(servers, error):
    with pytest.raises(ValueError, match=error):
        fake_settings([MCPPlugin()], mcp={"servers": servers})


def test_without_a_section_the_server_is_global():
    assert list(fake_settings([MCPPlugin()]).mcp.servers) == ["global"]


def test_credential_specs_name_the_server():
    plugin = MCPPlugin()
    ctx = context(plugin, {"docs": {"url": "http://x/mcp", "forward_providers": ["github"]}})
    specs = plugin.app_credential_specs(ctx)
    assert list(specs) == ["MCP server 'docs' forward_providers 'github'"]
    assert specs["MCP server 'docs' forward_providers 'github'"].name == "github"


def test_settings_from_the_environment(monkeypatch):
    monkeypatch.setenv("MCP_SERVERS", '{"global": {}}')
    monkeypatch.setenv("MCP_TIMEOUT", "12.5")
    monkeypatch.setenv("GLOBAL_MCP_URL", "https://staging.example.com/mcp")
    mcp = env_settings([MCPPlugin()]).mcp
    assert (mcp.timeout, mcp.global_url) == (12.5, "https://staging.example.com/mcp")
    monkeypatch.setenv("MCP_TIMEOUT", "0")
    with pytest.raises(ValueError, match="timeout"):
        env_settings([MCPPlugin()])
