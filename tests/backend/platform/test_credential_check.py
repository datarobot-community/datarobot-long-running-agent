"""IDN-17: a configured credential that no resolver can ever serve fails at startup, naming
its owner (tool, A2A agent, MCP forwarded provider, JDBC source) and the credential. The A2A and
JDBC owners are tested with their plugins."""

from __future__ import annotations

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
from tests.conftest import fake_settings

GITHUB = CredentialSpec("token", "github")
WAREHOUSE = CredentialSpec("basic", "warehouse", target="warehouse")
DR_TOKEN = CredentialSpec("token", "datarobot")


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
    build_services(fake_settings(agent_profile="bare", credentials={"header_providers": ["github"]}), [ToolPlugin()])
