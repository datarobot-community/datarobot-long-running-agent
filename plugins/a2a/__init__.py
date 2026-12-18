"""A2A plugin: serve the agent over A2A (JSON-RPC) and delegate to remote A2A agents as subagents.
Glue only; the mechanics are ``translate`` (A2A <-> AG-UI, the HITL contract), ``tasks`` (task
records), ``server`` (request handler, card, router), ``client`` (remote specs, cards, calls, auth),
``subagent`` (remote agents as subagents, forwarded interrupts) and ``xaa`` (cross-application
access). The ``a2a`` section of workflow.yaml is ``config.Config``; keys, env vars and defaults:
README.md. Nothing imports a2a-sdk or protobuf until the app starts:

* The server: ``/a2a`` (JSON-RPC) and its agent card, over the shared ``AgentRunner.run`` (card
  from the section's ``name``, ``description`` and ``skills``). Always mounted.
* The section's ``agents`` adds each remote agent as a subagent named after its entry; cards are
  fetched at startup. Optional.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from core.hooks import PluginContext, hookimpl

from .config import Config

if TYPE_CHECKING:
    from deepagents import CompiledSubAgent, SubAgent

    from core.credentials import CredentialSpec


class A2APlugin:
    name = "a2a"
    config_model = Config

    def __init__(
        self,
        *,
        card_transport: Any = None,
        rpc_transport: Any = None,  # tests: httpx transports to the remotes
    ) -> None:
        self.card_transport, self.rpc_transport = card_transport, rpc_transport
        self._remotes: list[Any] | None = None
        self._pool: Any = None
        self._registry: Any = None
        self._handler: Any = None

    @hookimpl
    def app_router(self, context: PluginContext):
        if context.store is None:
            raise RuntimeError("The a2a plugin's server needs the app's store")
        from core.xaa import FlowParams

        from .server import KEEPALIVE, CardConfig, RunnerRequestHandler, build_router, no_caller
        from .tasks import TaskRecords

        config: Config = context.settings.a2a

        async def pending(caller, thread_id: str) -> list[dict[str, Any]]:
            interrupts = await context.runner.pending_interrupts(caller, thread_id)
            return [i.model_dump(mode="json", by_alias=True, exclude_none=True) for i in interrupts]

        async def running(caller, thread_id: str) -> str | None:
            record = await context.runner.threads.run_record(caller.scope, thread_id)
            return str(record["run_id"]) if record and record["status"] == "running" else None

        self._handler = RunnerRequestHandler(
            lambda caller, data: context.runner.run(caller, data),
            pending,
            TaskRecords(context.store, ttl=config.task_ttl_days * 86400),
            lambda caller, thread_id, run_id: context.runner.threads.request_cancel(caller.scope, thread_id, run_id),
            running,
        )
        card = CardConfig(
            config.name or context.agent_name,
            config.description,
            [s.model_dump(exclude_none=True) for s in config.skills.values()],
            xaa=FlowParams.from_config(context.settings.xaa),
            external_id=config.external_id or None,
            workload_id=context.settings.workload_id,
            public=config.public_card,
            public_skills=config.public_card_skills,
        )
        return build_router(
            self._handler,
            card,
            root_path=context.settings.root_path,
            caller=context.caller or no_caller,
            keepalive=KEEPALIVE,
            endpoint=context.settings.public_endpoint,
            public_url=config.public_url,
        )

    def remotes(self, context: PluginContext) -> list[Any]:
        """The configured remote agents (cards fetched once); empty without ``agents``."""
        if not context.settings.a2a.agents:
            return []
        if self._remotes is None:
            from core.credentials import CredentialSpec

            from .client import Pool, RemoteAgent, agent_specs, fetch_cards, parse_card
            from .registry import Registry, RegistrySettings

            config: Config = context.settings.a2a
            specs = agent_specs(config.agents.values())
            settings = RegistrySettings.from_config(
                config, context.settings.datarobot_endpoint, context.settings.app_token
            )
            registry = self._registry = Registry(settings, check=parse_card)
            cards = fetch_cards(
                specs,
                timeout=config.card_timeout,
                transport=self.card_transport,
                registry=registry,
                retry_transport=context.retry_transport,
            )
            self._pool = Pool(
                timeout=config.timeout, transport=self.rpc_transport, retry_transport=context.retry_transport
            )
            key = None
            if any(s.auth == "xaa" for s in specs):
                from core.xaa import AgentKey

                key = AgentKey.from_config(context.settings)  # fails at startup, not on the first call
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

        app_token = None if context.settings.strict_identity else context.settings.app_token  # none: STRICT_IDENTITY
        return [remote_subagent(r, app_token=app_token) for r in remotes]

    @hookimpl
    def app_credential_specs(self, context: PluginContext) -> dict[str, CredentialSpec]:
        if not context.settings.a2a.agents:
            return {}
        from .client import agent_specs, credential_specs

        app_token = None if context.settings.strict_identity else context.settings.app_token
        return credential_specs(agent_specs(context.settings.a2a.agents.values()), app_token=bool(app_token))

    @hookimpl
    def agent_interrupt_handlers(self, context: PluginContext) -> list[Any]:
        if not context.settings.a2a.agents:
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
