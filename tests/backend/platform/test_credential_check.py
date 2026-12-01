"""IDN-17: a configured credential that no resolver can ever serve fails at startup, naming
its owner (tool, A2A agent, MCP forwarded provider, JDBC source) and the credential."""

from __future__ import annotations

import json

import pytest
from langchain_core.tools import tool

from backend.extensions import hookimpl
from backend.platform.credentials import (
    CredentialChain,
    CredentialSpec,
    EnvCredentials,
    ForwardedHeaders,
    PlatformOAuth,
    build_default_chain,
    requires_credential,
)
from backend.server.factory import build_services
from plugins.a2a.client import DR_TOKEN, credential_specs, parse_agents
from plugins.jdbc import JdbcPlugin
from tests.conftest import fake_settings

GITHUB = CredentialSpec("token", "github")
WAREHOUSE = CredentialSpec("basic", "warehouse", target="warehouse")


class NoServes:
    """A plugin resolver without ``serves``: the check can't see into it."""

    name = "opaque"

    async def resolve(self, spec, ctx):
        return None


def test_env_serves_only_what_is_set():
    env = EnvCredentials(environ={"GITHUB_ACCESS_TOKEN": "x", "WAREHOUSE_USER": "u"})
    assert env.serves(GITHUB)
    assert not env.serves(CredentialSpec("token", "jira"))
    assert not env.serves(WAREHOUSE)  # WAREHOUSE_PASSWORD unset
    assert not EnvCredentials(environ={"GITHUB_ACCESS_TOKEN": "x"}, exclude={"github"}).serves(GITHUB)


def test_headers_serve_opted_in_and_external_tokens_only():
    headers = ForwardedHeaders("external", ["github"])
    assert headers.serves(GITHUB) and headers.serves(CredentialSpec("token", "external"))
    assert not headers.serves(CredentialSpec("token", "jira"))
    assert not headers.serves(CredentialSpec("basic", "github"))


def test_platform_oauth_serves_configured_token_providers():
    oauth = PlatformOAuth(object(), {"github": "prov-1"}, store=None)
    assert oauth.serves(GITHUB)
    assert not oauth.serves(CredentialSpec("token", "jira"))
    assert not oauth.serves(CredentialSpec("basic", "github"))


def test_resolver_without_serves_may_serve_anything():
    assert CredentialChain([NoServes()]).unservable({"tool 'x'": GITHUB}) == {}
    assert CredentialChain([]).unservable({"tool 'x'": GITHUB}) == {"tool 'x'": GITHUB}


def test_check_names_every_unservable_owner(monkeypatch):
    monkeypatch.setenv("GITHUB_ACCESS_TOKEN", "s3cret")
    chain = build_default_chain(header_providers="jira")
    chain.check({"tool 'gh'": GITHUB, "tool 'jira'": CredentialSpec("token", "jira")})  # all served
    with pytest.raises(ValueError) as caught:
        chain.check(
            {"tool 'gh'": GITHUB, "A2A agent 'hr'": CredentialSpec("token", "hr"), "JDBC source 'warehouse'": WAREHOUSE}
        )
    message = str(caught.value)
    assert "A2A agent 'hr' needs the 'hr' token credential" in message
    assert "JDBC source 'warehouse' needs the 'warehouse' basic credential" in message
    assert "tool 'gh'" not in message and "s3cret" not in message
    assert "Resolvers configured: env, headers" in message


def test_strict_turns_a_shared_token_into_a_startup_failure(monkeypatch):
    """Under STRICT_IDENTITY ``env`` can't serve a per-user provider, so a token that only the
    env could supply no longer counts."""
    monkeypatch.setenv("DATAROBOT_ACCESS_TOKEN", "shared")
    build_default_chain().check({"MCP tool calls": DR_TOKEN})
    with pytest.raises(ValueError, match="MCP tool calls needs the 'datarobot' token"):
        build_default_chain(strict=True).check({"MCP tool calls": DR_TOKEN})
    build_default_chain(strict=True, header_providers="datarobot").check({"MCP tool calls": DR_TOKEN})


def test_a2a_specs_from_auth():
    agents = parse_agents(
        json.dumps(
            [
                {"name": "open", "url": "http://a.test"},
                {"name": "gh", "url": "http://b.test", "auth": {"kind": "token", "provider": "github"}},
                {"name": "dr", "url": "http://c.test", "auth": "datarobot"},
            ]
        )
    )
    assert credential_specs(agents, app_token=True) == {"A2A agent 'gh'": GITHUB}
    assert credential_specs(agents, app_token=False) == {"A2A agent 'gh'": GITHUB, "A2A agent 'dr'": DR_TOKEN}


class ToolPlugin:
    name = "needs-github"

    def __init__(self) -> None:
        @requires_credential(GITHUB)
        @tool
        def gh_whoami() -> str:
            """Who am I on GitHub."""
            return "me"

        self.tools = [gh_whoami]

    @hookimpl
    def agent_tools(self):
        return self.tools


def test_startup_fails_on_a_tool_credential_configured_nowhere(monkeypatch):
    monkeypatch.delenv("GITHUB_ACCESS_TOKEN", raising=False)
    with pytest.raises(ValueError, match="tool 'gh_whoami' needs the 'github' token"):
        build_services(fake_settings(agent_profile="bare"), [ToolPlugin()])
    build_services(fake_settings(agent_profile="bare", credential_header_providers="github"), [ToolPlugin()])


def test_startup_fails_on_a_jdbc_source_without_credentials(monkeypatch):
    for var in ("WAREHOUSE_USER", "WAREHOUSE_PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    sources = {"warehouse": {"backend": "duckdb", "url": ":memory:", "credentials": {"kind": "static"}}}
    with pytest.raises(ValueError, match="JDBC source 'warehouse' needs the 'warehouse' basic"):
        build_services(fake_settings(agent_profile="bare"), [JdbcPlugin(sources=sources)])
    monkeypatch.setenv("WAREHOUSE_USER", "u")
    monkeypatch.setenv("WAREHOUSE_PASSWORD", "p")
    build_services(fake_settings(agent_profile="bare"), [JdbcPlugin(sources=sources)])
