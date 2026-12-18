"""Settings from workflow.yaml and env (``backend.config.load_settings``): precedence, validation,
``${VAR}``, secrets and plugin sections."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pytest
from pydantic import Field

from backend.config import describe
from backend.extensions import load_settings
from core.config import Section, env, named

ENV = {"DATAROBOT_ENDPOINT": "https://dr.test/api/v2", "DATAROBOT_API_TOKEN": "t"}


class Repos(Section):
    allowed: list[str]
    depth: int = 1


class Limits(Section):
    max_steps: int = 10
    label: str = Field("x", json_schema_extra=env("RUN_LABEL"))


class Run(Section):
    label: str = Field("z", json_schema_extra=env("RUN_LABEL"))


class Server(Section):
    name: str
    url: str
    timeout: float = 1


class Servers(Section):
    servers: Annotated[dict[str, Server], named()] = Field(default_factory=dict)


class Listed(Section):
    servers: list[Server] = Field(default_factory=list)


class Plugin:
    def __init__(self, name: str, model: type[Section]) -> None:
        self.name, self.config_model = name, model


REPOS, LIMITS = Plugin("git_repos", Repos), Plugin("run_limits", Limits)


def write(tmp_path, text: str) -> Path:
    path = tmp_path / "workflow.yaml"
    path.write_text(text)
    return path


def load(path, plugins=(), **environ):
    return load_settings(plugins, path, {**ENV, **environ})


def test_no_file_is_all_defaults(tmp_path):
    settings = load(tmp_path / "missing.yaml")
    assert (settings.version, settings.slash_builtins, settings.xaa, settings.llm_timeout) == (1, "all", None, 60)
    assert settings.credentials.resolvers == ["env", "headers", "stored", "platform_oauth", "signin"]


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("version: 2\n", "version"),
        ("slash_builtins: all\n", "version: 1"),
        ("version: 1\nbogus: 1\n", "bogus"),
        ("version: 1\ncredentials: {resolver: [env]}\n", "resolver"),
        ("- version\n", "expected a mapping"),
        ("version: 1\nxaa: {trusted_issuer: i, exchange_audience: a}\n", "together"),
        ("version: 1\nxaa: {trusted_issuer: i, claim_validation: true, token_audience: ' '}\n", "token_audience"),
        ("version: 1\noauth: [\n", "while parsing"),
        ("version: 1\ndatarobot_api_token: t\n", "set datarobot_api_token in env"),
        ("version: 1\nplugins: [mcp]\n", "set plugins in env"),
    ],
)
def test_bad_file_fails_naming_it(tmp_path, text, error):
    path = write(tmp_path, text)
    with pytest.raises(ValueError, match=error) as info:
        load(path)
    assert str(path) in str(info.value)


def test_env_beats_the_file(tmp_path):
    path = write(
        tmp_path,
        "version: 1\nllm_model: from-file\nllm_timeout: 5\n"
        "xaa: {trusted_issuer: https://file.test, scopes: [a]}\ncredentials: {resolvers: [env]}\n",
    )
    settings = load(
        path,
        LLM_MODEL="from-env",
        LLM_TIMEOUT=" ",  # empty: unset, the file's value stays
        XAA_TRUSTED_ISSUER="https://env.test",
        CREDENTIALS_RESOLVERS="env, headers",
        CREDENTIALS_HEADER_PROVIDERS='["github"]',
    )
    assert (settings.llm_model, settings.llm_timeout) == ("from-env", 5)
    assert settings.xaa is not None and (settings.xaa.trusted_issuer, settings.xaa.scopes) == (
        "https://env.test",
        ["a"],
    )
    assert settings.credentials.resolvers == ["env", "headers"]
    assert settings.credentials.header_providers == ["github"]
    lines = describe(settings)
    assert "llm_model = 'from-env'  (env LLM_MODEL)" in lines
    assert "llm_timeout = 5.0  (" + str(path) + ")" in lines
    assert any(line.startswith("datarobot_api_token = ***") for line in lines)


def test_a_string_that_looks_like_json_stays_a_string(tmp_path):
    settings = load(tmp_path / "missing.yaml", LLM_MODEL="[custom-model]", A2A_X="", AGENT_PROFILE='{"a": 1}')
    assert (settings.llm_model, settings.agent_profile) == ("[custom-model]", '{"a": 1}')


def test_a_bad_env_value_names_it(tmp_path):
    with pytest.raises(ValueError, match="llm_timeout"):
        load(tmp_path / "missing.yaml", LLM_TIMEOUT="soon")
    with pytest.raises(ValueError, match="CREDENTIALS_RESOLVERS"):
        load(tmp_path / "missing.yaml", CREDENTIALS_RESOLVERS="[not json")


def test_file_values_expand_env_vars(tmp_path):
    issuer = "https://org.okta.test\n"  # as read from a secret file
    path = write(tmp_path, "version: 1\nxaa:\n  trusted_issuer: ${ISSUER}\n  scopes: [a, '${ISSUER}/x']\n")
    settings = load(path, ISSUER=issuer)
    assert settings.xaa is not None
    assert (settings.xaa.trusted_issuer, settings.xaa.scopes) == ("https://org.okta.test", ["a", f"{issuer}/x"])
    with pytest.raises(ValueError, match=r"xaa.trusted_issuer: \$\{ISSUER\} is not set"):
        load(path)
    with pytest.raises(ValueError, match=r"xaa.trusted_issuer: \$\{ISSUER\} is not set"):
        load(path, ISSUER=" ")


def test_plugin_sections(tmp_path):
    path = write(tmp_path, "version: 1\ngit_repos: {allowed: [my-org/*]}\n")
    settings = load(path, [REPOS, LIMITS], GIT_REPOS_DEPTH="3", RUN_LABEL="y")
    assert (settings.git_repos.allowed, settings.git_repos.depth) == (["my-org/*"], 3)
    assert (settings.run_limits.max_steps, settings.run_limits.label) == (10, "y")  # optional section: defaults
    with pytest.raises(ValueError, match="git_repos"):
        load(write(tmp_path, "version: 1\n"), [REPOS])  # a required key makes it required
    with pytest.raises(ValueError, match="clash"):
        load(path, [Plugin("xaa", Repos)])
    with pytest.raises(ValueError, match="both read RUN_LABEL"):
        load(path, [LIMITS, Plugin("run", Run)])


def test_an_off_plugins_section_is_not_read(tmp_path):
    """A section of a plugin not in PLUGINS is skipped, ``${VAR}``s and all; an unknown key fails."""
    path = write(tmp_path, "version: 1\ngit_repos: {allowed: ['${UNSET_VAR}']}\n")
    assert not hasattr(load(path), "git_repos")
    with pytest.raises(ValueError, match="UNSET_VAR"):
        load(path, [REPOS])
    with pytest.raises(ValueError, match="nope"):
        load(write(tmp_path, "version: 1\nnope: {}\n"))


def test_the_shipped_file_is_valid(extras_installed):
    """``workflow.yaml`` validates with every plugin on, so the shipped plugin sections are checked."""
    from backend.extensions import load_plugins
    from tests.backend.test_plugin_loading import ALL_PLUGINS

    settings = load(Path("workflow.yaml"), load_plugins(ALL_PLUGINS))
    assert settings.guardrails.moderation["guards"][0]["name"] == "Prompt Token Limit"


def test_env_sets_a_key_inside_a_named_block(tmp_path):
    path = write(
        tmp_path, "version: 1\nhub:\n  servers:\n    jira: {url: https://file.test}\n    docs: {url: https://d.test}\n"
    )
    settings = load(
        path,
        [Plugin("hub", Servers)],
        HUB_SERVERS_JIRA_URL="https://env.test",
        HUB_SERVERS='{"extra": {"url": "https://x.test"}}',
    )
    servers = settings.hub.servers
    assert {k: (s.name, s.url) for k, s in servers.items()} == {
        "jira": ("jira", "https://env.test"),
        "docs": ("docs", "https://d.test"),
        "extra": ("extra", "https://x.test"),
    }
    assert "hub.servers.jira.url = 'https://env.test'  (env HUB_SERVERS_JIRA_URL)" in describe(settings)


@pytest.mark.parametrize(
    ("servers", "error"),
    [
        ("[{name: jira, url: u}]", "valid dictionary"),
        ("{Jira: {url: u}}", "lowercase letters"),
        ("{jira: {name: jira, url: u}}", "drop name"),
    ],
)
def test_named_blocks_are_a_map_by_key(tmp_path, servers, error):
    with pytest.raises(ValueError, match=error):
        load(write(tmp_path, f"version: 1\nhub: {{servers: {servers}}}\n"), [Plugin("hub", Servers)])


def test_a_list_of_blocks_is_refused(tmp_path):
    with pytest.raises(ValueError, match="hub.servers: a list of blocks; use a map"):
        load(tmp_path / "missing.yaml", [Plugin("hub", Listed)])


def test_app_token_falls_back_to_the_workload_token(tmp_path, monkeypatch):
    import backend.config

    settings = load_settings([], tmp_path / "none.yaml", {"DATAROBOT_ENDPOINT": ENV["DATAROBOT_ENDPOINT"]})
    monkeypatch.setattr(backend.config, "workload_token", lambda: None)
    with pytest.raises(RuntimeError, match="DATAROBOT_API_TOKEN"):
        settings.app_token
    monkeypatch.setattr(backend.config, "workload_token", lambda: "workload-token")
    assert settings.app_token == "workload-token"
    assert load_settings([], tmp_path / "none.yaml", ENV).app_token == "t"
