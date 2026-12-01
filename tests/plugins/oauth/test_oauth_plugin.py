"""OAuthPlugin wiring: pluggy hookimpls (no base class), inert without OAUTH_PROVIDERS."""

from __future__ import annotations

import pytest

from backend.extensions import Extensions, PluginContext, create_plugin_manager
from backend.platform.doc_store import MemoryDocStore
from plugins.oauth import OAuthPlugin
from tests.conftest import fake_settings


def collect(plugin, memory, **settings) -> Extensions:
    context = PluginContext(settings=fake_settings(**settings), memory=memory, store=MemoryDocStore(memory))
    return Extensions.collect(create_plugin_manager([plugin]), context)


def test_plugin_is_plain_hookimpls_and_passes_check_pending():
    plugin = OAuthPlugin()
    pm = create_plugin_manager([plugin])  # check_pending runs here
    assert type(plugin).__mro__ == (OAuthPlugin, object)
    for name in ("app_router", "app_client_config", "app_lifespan"):
        assert [i.plugin for i in getattr(pm.hook, name).get_hookimpls()] == [plugin]


def test_inert_without_providers(memory):
    ext = collect(OAuthPlugin(example_tools=True), memory)
    assert (ext.tools, ext.routers, ext.lifespans, ext.client_config) == ([], [], [], {})


def test_configured_contributes_router_config_and_lifespan(memory):
    ext = collect(OAuthPlugin(provider_names="github=GitHub"), memory, oauth_providers="github=prov-gh")
    assert len(ext.routers) == 1 and len(ext.lifespans) == 1
    assert ext.client_config == {"oauth": {"providers": [{"name": "github", "displayName": "GitHub"}]}}


async def test_lifespan_logs_providers(memory, caplog):
    caplog.set_level("INFO")
    (lifespan,) = collect(OAuthPlugin(), memory, oauth_providers="github=prov-gh").lifespans
    async with lifespan:
        pass
    assert "OAuth providers: github" in caplog.text


@pytest.mark.parametrize("bad", ["github", "=x"])
def test_bad_providers_setting_fails_at_startup(memory, bad):
    with pytest.raises(ValueError):
        collect(OAuthPlugin(), memory, oauth_providers=bad)


@pytest.mark.parametrize(
    ("providers", "example", "tools"),
    [("github=prov-gh", True, ["list_github_repos"]), ("github=prov-gh", False, []), ("gitlab=prov-gl", True, [])],
)
def test_example_tool_only_with_github_and_the_flag(memory, providers, example, tools):
    ext = collect(OAuthPlugin(example_tools=example), memory, oauth_providers=providers)
    assert [t.name for t in ext.tools] == tools


def test_example_tool_declares_the_github_token():
    from backend.platform.credentials import CredentialSpec, credential_spec
    from plugins.oauth.tools import github_tools

    (repos,) = github_tools("https://api.github.example")
    assert credential_spec(repos) == CredentialSpec("token", "github")
