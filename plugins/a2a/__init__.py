"""A2A plugin: serve the agent over A2A (JSON-RPC) and delegate to remote A2A agents as subagents.
Glue only; the mechanics are ``translate`` (A2A <-> AG-UI, the HITL contract), ``tasks`` (task
records), ``server`` (request handler, card, router), ``client`` (remote specs, cards, calls, auth),
``subagent`` (remote agents as subagents, forwarded interrupts) and ``xaa`` (cross-application
access). Settings and defaults: README.md.
Nothing imports a2a-sdk or protobuf until the app starts:

* The server: ``/a2a`` (JSON-RPC) and its agent card, over the shared ``AgentRunner.run`` (card
  from ``A2A_NAME``, ``A2A_DESCRIPTION``, ``A2A_SKILLS``). Always mounted.
* ``A2A_AGENTS`` (JSON list of ``{name, url | card_url | registry, description?, auth?}``) adds each remote
  agent as a subagent named after its entry; cards are fetched at startup. Optional.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from core.hooks import PluginContext, hookimpl

if TYPE_CHECKING:
    from deepagents import CompiledSubAgent, SubAgent

    from core.credentials import CredentialSpec

DEFAULT_SKILLS = [{"id": "chat", "name": "Chat", "description": "Answers questions and uses the agent's tools."}]


def _number(name: str, raw: Any, default: float) -> float:
    if raw is None or raw == "":
        return float(default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {raw!r}")
    return value


class A2APlugin:
    name = "a2a"

    def __init__(
        self,
        *,
        agents: str | None = None,
        card_name: str | None = None,
        description: str | None = None,
        skills: str | None = None,
        timeout: float | None = None,
        card_timeout: float | None = None,
        card_transport: Any = None,
        rpc_transport: Any = None,  # tests: httpx transports to the remotes
    ) -> None:
        env = os.getenv
        self.agents = agents if agents is not None else env("A2A_AGENTS", "").strip()
        self.card_name = card_name or env("A2A_NAME") or None
        self.description = description or env("A2A_DESCRIPTION") or "A LangGraph deep agent on DataRobot."
        # Parsed on use.
        self._skills = skills if skills is not None else env("A2A_SKILLS")
        self._timeout = timeout if timeout is not None else env("A2A_TIMEOUT")
        self._card_timeout = card_timeout if card_timeout is not None else env("A2A_CARD_TIMEOUT")
        self._task_ttl_days, self.public_url = env("A2A_TASK_TTL_DAYS"), env("A2A_PUBLIC_URL", "").strip()
        self.external_id = env("A2A_EXTERNAL_ID", "").strip() or None
        self.public_card = env("A2A_PUBLIC_CARD", "").lower() == "true"
        self.public_card_skills = env("A2A_PUBLIC_CARD_SKILLS", "").lower() == "true"
        self.card_transport, self.rpc_transport = card_transport, rpc_transport
        self._remotes: list[Any] | None = None
        self._pool: Any = None
        self._registry: Any = None
        self._handler: Any = None

    @property
    def skills(self) -> list[dict[str, Any]]:
        skills = json.loads(self._skills or "null") or DEFAULT_SKILLS
        if not isinstance(skills, list) or not all(isinstance(s, dict) and s.get("id") for s in skills):
            raise ValueError("A2A_SKILLS must be a JSON list of objects, each with an 'id'")
        return skills

    timeout = property(lambda self: _number("A2A_TIMEOUT", self._timeout, 120))
    card_timeout = property(lambda self: _number("A2A_CARD_TIMEOUT", self._card_timeout, 5))
    task_ttl = property(lambda self: _number("A2A_TASK_TTL_DAYS", self._task_ttl_days, 30) * 86400)

    @hookimpl
    def app_router(self, context: PluginContext):
        if context.store is None:
            raise RuntimeError("The a2a plugin's server needs the app's store")
        from .server import KEEPALIVE, CardConfig, RunnerRequestHandler, build_router, no_caller
        from .tasks import TaskRecords

        async def pending(caller, thread_id: str) -> list[dict[str, Any]]:
            interrupts = await context.runner.pending_interrupts(caller, thread_id)
            return [i.model_dump(mode="json", by_alias=True, exclude_none=True) for i in interrupts]

        self._handler = RunnerRequestHandler(
            lambda caller, data: context.runner.run(caller, data),
            pending,
            TaskRecords(context.store, ttl=self.task_ttl),
        )
        card = CardConfig(
            self.card_name or context.agent_name,
            self.description,
            self.skills,
            xaa=context.settings.xaa,
            external_id=self.external_id,
            workload_id=context.settings.workload_id,
            public=self.public_card,
            public_skills=self.public_card_skills,
        )
        return build_router(
            self._handler,
            card,
            root_path=context.settings.root_path,
            caller=context.caller or no_caller,
            keepalive=KEEPALIVE,
            endpoint=context.settings.datarobot_endpoint,
            public_url=self.public_url,
        )

    def remotes(self, context: PluginContext) -> list[Any]:
        """The configured remote agents (cards fetched once); empty when ``A2A_AGENTS`` is unset."""
        if not self.agents:
            return []
        if self._remotes is None:
            from core.credentials import CredentialSpec

            from .client import Pool, RemoteAgent, fetch_cards, parse_agents, parse_card
            from .registry import Registry, RegistrySettings

            specs = parse_agents(self.agents)
            settings = RegistrySettings.from_env(
                context.settings.datarobot_endpoint, context.settings.datarobot_api_token
            )
            registry = self._registry = Registry(settings, check=parse_card)
            cards = fetch_cards(specs, timeout=self.card_timeout, transport=self.card_transport, registry=registry)
            self._pool = Pool(timeout=self.timeout, transport=self.rpc_transport, retry=context.retry_transport)
            key = None
            if any(s.auth == "xaa" for s in specs):
                from core.xaa import AgentKey

                key = AgentKey.from_env()  # fails at startup, not on the first call
            subject = CredentialSpec("token", context.settings.external_token_provider)
            self._remotes = [
                RemoteAgent(spec, cards[spec.name], self._pool, key=key, subject=subject, registry=registry)
                for spec in specs
            ]
        return self._remotes

    @hookimpl
    def agent_subagents(self, context: PluginContext) -> list[SubAgent | CompiledSubAgent]:
        if not (remotes := self.remotes(context)):
            return []
        from .subagent import remote_subagent

        app_token = (
            None if context.settings.strict_identity else context.settings.datarobot_api_token
        )  # none: STRICT_IDENTITY
        return [remote_subagent(r, app_token=app_token) for r in remotes]

    @hookimpl
    def app_credential_specs(self, context: PluginContext) -> dict[str, CredentialSpec]:
        if not self.agents:
            return {}
        from .client import credential_specs, parse_agents

        app_token = None if context.settings.strict_identity else context.settings.datarobot_api_token
        return credential_specs(parse_agents(self.agents), app_token=bool(app_token))

    @hookimpl
    def agent_interrupt_handlers(self, context: PluginContext) -> list[Any]:
        if not self.agents:
            return []
        from .subagent import A2AInterruptHandler

        return [A2AInterruptHandler()]

    @hookimpl
    def app_lifespan(self, context: PluginContext):
        self.remotes(context)

        @asynccontextmanager
        async def lifespan() -> AsyncGenerator[None]:
            refreshing = contextlib.nullcontext()
            if self._registry is not None and self._pool is not None:
                await self._registry.attach(context.store)
                refreshing = self._registry.refreshing(self._pool.retrying)
            try:
                async with refreshing:
                    yield
            finally:  # before the base closes storage: in-flight A2A tasks are recorded canceled
                if self._handler is not None:
                    await self._handler.aclose()
                if self._pool is not None:
                    await self._pool.aclose()

        return lifespan()


def plugin() -> A2APlugin:
    """The plugin object ``PLUGINS=a2a`` loads (``backend.extensions.load_plugins``)."""
    return A2APlugin()
