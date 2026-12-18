"""The config model: every setting, read from ``workflow.yaml`` and env, env winning. Loading,
env names and ``${VAR}``: ``backend.config.load_settings``. Keys: ``docs/reference/workflow-yaml.md``."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

DEFAULT_RESOLVERS = ["env", "headers", "stored", "platform_oauth", "signin"]


def env(
    name: str | None = None, *, secret: bool = False, env_only: bool = False, file_only: bool = False
) -> dict[str, Any]:
    """``json_schema_extra`` for a field read from env var ``name`` instead of the default one
    (``backend.config.env_name``). ``env_only``: never set in ``workflow.yaml``. ``secret``: env
    only and masked in logs. ``file_only``: never read from env."""
    flags = (("env", name), ("env_only", env_only or secret), ("secret", secret), ("file_only", file_only))
    return {k: v for k, v in flags if v}


KEY = re.compile(r"^[a-z][a-z0-9_]*$")


def named(field: str | None = "name") -> BeforeValidator:
    """For a map of blocks keyed by name, ``{jira: {url: ...}}``: each block gets the key as its
    ``field`` (``None``: blocks stay as written). Keys are lowercase identifiers, so each block's
    keys have one env name (``MCP_SERVERS_JIRA_URL``). Config holds maps, never lists of blocks
    (``backend.config.settings_model``)."""

    def fill(value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value  # Pydantic reports the type
        out = {}
        for key, block in value.items():
            if not isinstance(key, str) or not KEY.match(key):
                raise ValueError(f"{key!r}: a key is lowercase letters, digits and _")
            if field and isinstance(block, Mapping):
                if field in block:
                    raise ValueError(f"{key}: the key is the {field}; drop {field}:")
                block = {**block, field: key}
            out[key] = block
        return out

    return BeforeValidator(fill)


class Section(BaseModel):
    """Base of every ``workflow.yaml`` block, core or plugin: an unknown key fails at startup. Strings
    are stripped, so a ``${VAR}`` read from a secret file loses its trailing newline."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class CredentialsConfig(Section):
    """The credential chain (``docs/guides/credentials.md``)."""

    # Order of the built-ins; a plugin resolver not listed goes last.
    resolvers: list[str] = Field(default_factory=lambda: list(DEFAULT_RESOLVERS))
    # Providers read from x-datarobot-<provider>-access-token.
    header_providers: list[str] = Field(default_factory=list)
    # How long a token is reused in memory after it was obtained; 0 never reuses one.
    cache_seconds: float = Field(60.0, ge=0, json_schema_extra=env("CREDENTIAL_CACHE_SECONDS"))


class OAuthProvider(Section):
    name: str  # its key in oauth.providers
    id: str  # the DataRobot OAuth provider id
    display_name: str | None = None  # what the oauth plugin's UI shows; default: name


class OAuthConfig(Section):
    """DataRobot OAuth providers (empty: PlatformOAuth is off), and the oauth plugin's settings: a
    plugin can't have a section named like a core one."""

    providers: Annotated[dict[str, OAuthProvider], named()] = Field(default_factory=dict)
    # The callback URL sent to the provider; default: <public app URL>/api/oauth/callback.
    redirect_uri: str | None = None
    # The example tools of the github, google and box providers; list_github_repos calls github_api_url.
    example_tools: bool = False
    github_api_url: str = Field("https://api.github.com", json_schema_extra=env("GITHUB_API_URL"))

    @property
    def ids(self) -> dict[str, str]:
        return {name: p.id for name, p in self.providers.items()}


class XAATarget(Section):
    """One outbound target's XAA exchange (an MCP server's ``xaa``). ``trusted_issuer`` is always
    the top-level ``xaa.trusted_issuer``; ``exchange_audience`` defaults to it there."""

    exchange_audience: str | None = None
    token_url: str
    token_audience: str | None = None
    scopes: list[str] = Field(default_factory=lambda: ["read_data"])


class XAAConfig(Section):
    """This agent's cross-application access (``docs/concepts/xaa.md``). ``trusted_issuer`` alone
    is enough for outbound exchanges; ``exchange_audience`` and ``token_url`` add the agent's own
    flow, which the A2A card advertises."""

    trusted_issuer: str
    exchange_audience: str | None = None
    token_url: str | None = None
    token_audience: str | None = None
    scopes: list[str] = Field(default_factory=lambda: ["read_data"])
    token_endpoint_auth_method: Literal["private_key_jwt"] = "private_key_jwt"
    # Reject requests whose IdP token isn't for token_audience (backend.platform.audience).
    claim_validation: bool = False
    token_exchange_impl: Literal["okta_sdk", "http"] = "okta_sdk"

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if bool(self.exchange_audience) != bool(self.token_url):
            raise ValueError("xaa: set exchange_audience and token_url together, or neither")
        if self.claim_validation and not self.token_audience:
            raise ValueError("xaa: claim_validation needs token_audience")
        return self


class AgentConfig(Section):
    """One agent's settings. ``backend.config.load_settings`` adds a field per loaded plugin that
    declares a section; plugin sections are agent settings."""

    xaa: XAAConfig | None = None
    # The agent's Okta principal and private JWK, for outbound XAA (``core.xaa.AgentKey``).
    idp_agent_id: str = ""
    idp_agent_private_key_jwk: str = Field("", json_schema_extra=env(secret=True))


class WorkflowConfig(AgentConfig):
    """The whole of ``workflow.yaml``: the app's settings plus the default agent's."""

    version: Literal[1] = Field(1, json_schema_extra=env(file_only=True))  # a VERSION env var is common
    # The chat UI's built-in slash commands: all, none, or the ones to keep ([new, help]).
    slash_builtins: Literal["all", "none"] | list[str] = "all"
    credentials: CredentialsConfig = Field(default_factory=CredentialsConfig)
    oauth: OAuthConfig = Field(default_factory=OAuthConfig)


def parse_list(value: str | Sequence[str]) -> list[str]:
    """``"a, b"`` -> ``["a", "b"]`` (a sequence passes through, blanks dropped)."""
    items = value.split(",") if isinstance(value, str) else value
    return [i.strip() for i in items if i and i.strip()]


def parse_mapping(value: str | Mapping[str, str]) -> dict[str, str]:
    """``"a=b, c=d"`` -> ``{"a": "b", "c": "d"}`` (a mapping passes through)."""
    if not isinstance(value, str):
        return dict(value)
    mapping: dict[str, str] = {}
    for item in parse_list(value):
        key, sep, val = item.partition("=")
        if not sep or not key.strip() or not val.strip():
            raise ValueError(f"Expected name=value, got {item!r}")
        mapping[key.strip()] = val.strip()
    return mapping
