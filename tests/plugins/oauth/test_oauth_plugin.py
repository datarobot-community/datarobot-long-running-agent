"""OAuthPlugin wiring: pluggy hookimpls (no base class); startup fails without oauth.providers."""

from __future__ import annotations

import pytest

from backend.extensions import Extensions, PluginContext, create_plugin_manager
from backend.platform.doc_store import MemoryDocStore
from plugins.oauth import OAuthPlugin
from plugins.oauth.connections import FlowClient
from tests.conftest import fake_settings

GITHUB = {"github": {"id": "prov-gh"}}


def collect(plugin, memory, providers=None, **oauth) -> Extensions:
    context = PluginContext(
        settings=fake_settings(oauth={"providers": providers or {}, **oauth}),
        memory=memory,
        store=MemoryDocStore(memory),
    )
    return Extensions.collect(create_plugin_manager([plugin]), context)


def test_plugin_is_plain_hookimpls_and_passes_check_pending():
    plugin = OAuthPlugin()
    pm = create_plugin_manager([plugin])  # check_pending runs here
    assert type(plugin).__mro__ == (OAuthPlugin, object)
    for name in ("app_router", "app_client_config", "app_lifespan"):
        assert [i.plugin for i in getattr(pm.hook, name).get_hookimpls()] == [plugin]


@pytest.mark.parametrize("example", [True, False])
def test_no_providers_fails_at_startup(memory, example):
    with pytest.raises(ValueError, match="oauth.providers in workflow.yaml.*pick providers in `dr start`"):
        collect(OAuthPlugin(), memory, example_tools=example)


def test_configured_contributes_router_config_and_lifespan(memory):
    providers = {"github": {"id": "prov-gh", "display_name": "GitHub"}, "jira": {"id": "prov-j"}}
    ext = collect(OAuthPlugin(), memory, providers)
    assert len(ext.routers) == 1 and len(ext.lifespans) == 1
    assert ext.client_config == {
        "oauth": {"providers": [{"name": "github", "displayName": "GitHub"}, {"name": "jira", "displayName": "jira"}]}
    }


async def test_lifespan_logs_providers(memory, caplog):
    caplog.set_level("INFO")
    (lifespan,) = collect(OAuthPlugin(), memory, GITHUB).lifespans
    async with lifespan:
        pass
    assert "OAuth providers: github" in caplog.text


@pytest.mark.parametrize(
    ("providers", "example", "tools"),
    [
        (GITHUB, True, ["list_github_repos"]),
        (GITHUB, False, []),
        ({"gitlab": {"id": "prov-gl"}}, True, []),
        ({"google": {"id": "prov-g"}}, True, ["list_drive_files"]),
        ({"box": {"id": "prov-b"}}, True, ["list_box_files"]),
    ],
)
def test_example_tools_follow_their_provider_and_the_flag(memory, providers, example, tools):
    ext = collect(OAuthPlugin(), memory, providers, example_tools=example)
    assert [t.name for t in ext.tools] == tools


def test_example_tool_declares_the_github_token():
    from backend.platform.credentials import CredentialSpec, credential_spec
    from plugins.oauth.tools import github_tools

    (repos,) = github_tools("https://api.github.example")
    assert credential_spec(repos) == CredentialSpec("token", "github")


@pytest.mark.parametrize("oauth_endpoint", [None, "https://broker.example/api/v2"])
def test_each_flow_opens_the_service_the_platform_client_calls(memory, monkeypatch, oauth_endpoint):
    routers = []
    monkeypatch.setattr("plugins.oauth.build_router", lambda *_, **kwargs: routers.append(kwargs))
    settings = fake_settings(oauth={"providers": GITHUB}, oauth_endpoint=oauth_endpoint)
    retry = object()
    OAuthPlugin().app_router(
        PluginContext(settings=settings, memory=memory, store=MemoryDocStore(memory), retry_transport=retry)
    )
    endpoint = oauth_endpoint or settings.datarobot_endpoint
    assert routers[0]["service"] == FlowClient(endpoint, settings.datarobot_api_token, retry)
