"""The ``a2a`` section of ``workflow.yaml``: the card, the server, the remote agents and the agent
card registry. Pydantic only, so loading the config never imports a2a-sdk."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import Field, model_validator

from core.config import Section, env, named


class Skill(Section):
    """One agent card skill; name, description and tags default to the id (its key in a2a.skills)."""

    id: str
    name: str | None = None
    description: str | None = None
    tags: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)


DEFAULT_SKILLS = {"chat": Skill(id="chat", name="Chat", description="Answers questions and uses the agent's tools.")}


class TokenAuth(Section):
    """A token from the credential chain for ``provider``."""

    kind: Literal["token"] = "token"
    provider: str
    scopes: list[str] = Field(default_factory=list)


class RegistryRef(Section):
    """Which agent card registry entry: exactly one id (``registry.REGISTRY_IDS``)."""

    workload_id: str | None = Field(None, min_length=1)
    external_id: str | None = Field(None, min_length=1)
    deployment_id: str | None = Field(None, min_length=1)

    @model_validator(mode="after")
    def _one(self) -> Self:
        if len(self.model_dump(exclude_none=True)) != 1:
            raise ValueError("registry needs exactly one of workload_id, external_id, deployment_id")
        return self

    @property
    def key(self) -> tuple[str, str]:
        ((kind, id_),) = self.model_dump(exclude_none=True).items()
        return str(kind), str(id_)


class Agent(Section):
    """A remote A2A agent, used as a subagent named ``name`` (its key in a2a.agents). ``url`` is its
    A2A base (the card is at ``<url>/.well-known/agent-card.json``); give it, ``card_url`` or ``registry``."""

    name: str = Field(max_length=64)
    url: str | None = None
    card_url: str | None = None
    registry: RegistryRef | None = None
    description: str | None = None
    # none; datarobot (the caller's DataRobot token, else the app's); xaa (the caller's IdP token
    # exchanged for one scoped to this agent); or a token from the credential chain.
    auth: Literal["none", "datarobot", "xaa"] | TokenAuth = "none"

    @model_validator(mode="after")
    def _source(self) -> Self:
        given = [v for v in (self.url, self.card_url, self.registry) if v]
        if len(given) != 1:
            raise ValueError(f"agent {self.name!r}: give one of url, card_url or registry")
        url = self.url or self.card_url
        if url and not url.startswith(("http://", "https://")):
            raise ValueError(f"agent {self.name!r}: url or card_url must be an http(s) URL")
        return self


def _registry(name: str, default: Any, **kw: Any) -> Any:
    """A registry key, read from ``AGENT_CARD_REGISTRY_<NAME>``."""
    return Field(default, json_schema_extra=env(f"AGENT_CARD_REGISTRY_{name}"), **kw)


class Config(Section):
    # The card: name (default: the agent's name), description and skills.
    name: str | None = None
    description: str = "A LangGraph deep agent on DataRobot."
    skills: Annotated[dict[str, Skill], named("id")] = Field(default_factory=lambda: dict(DEFAULT_SKILLS), min_length=1)
    # The card's catalog id, and the URL it advertises instead of the one built from the endpoint.
    external_id: str | None = None
    public_url: str = ""
    public_card: bool = False  # serve the card without a caller
    public_card_skills: bool = False  # and its skills
    task_ttl_days: float = Field(30, gt=0)
    agents: Annotated[dict[str, Agent], named()] = Field(default_factory=dict)
    timeout: float = Field(120, gt=0)  # seconds per call to a remote agent
    card_timeout: float = Field(5, gt=0)  # seconds per card fetch
    # The agent card registry (registry.RegistrySettings).
    registry_source: Literal["datarobot_endpoint", "prefer_enclave"] = _registry("SOURCE", "datarobot_endpoint")
    registry_path: str = _registry("PATH", "/agentCards/", min_length=1)
    registry_cache_ttl: float = _registry("CACHE_TTL", 24 * 3600.0, ge=0)
    registry_soft_cache_ttl: float | None = _registry("SOFT_CACHE_TTL", None, ge=0)  # default: the hard TTL
    registry_timeout: float = _registry("TIMEOUT", 30.0, gt=0)

    @model_validator(mode="after")
    def _check(self) -> Self:
        path = self.registry_path
        if "://" in path or path.lstrip("/").startswith("api/v2"):
            raise ValueError(f"a2a.registry_path must be a path under /api/v2, got {path!r}")
        soft = self.registry_soft_cache_ttl
        if self.registry_cache_ttl and soft is not None and soft > self.registry_cache_ttl:
            raise ValueError("a2a.registry_soft_cache_ttl can't exceed a2a.registry_cache_ttl")
        return self
