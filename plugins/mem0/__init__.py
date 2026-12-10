"""Mem0 plugin: long-term, per-user memory through the DataRobot Memory Service's
mem0-compatible route, with the stock ``mem0ai`` client. Glue only; the mechanics are
``client`` (mem0 client, space resolution), ``recall`` (query, turn, memory block),
``scheduler`` (background extraction) and ``middleware``.

At startup a pre-flight checks ``ENABLE_AGENTIC_MEMORY_API`` first
(``false`` turns Mem0 off and the app starts without it), and the lifespan creates or adopts a
*dedicated* memory space (dedup key ``mem0.space_key``, default ``<memory_space_id>-mem0``,
created with ``mem0.llm_model`` as its extraction model) or uses ``mem0.space_id``, then pings
mem0 within ``STARTUP_TIMEOUT``. Any failure there, or no answer in time, turns Mem0 off (its
startup line says failed, naming the entitlement on a 403) and the app starts without it. Not
the chat space: see README.md in this directory for why; pointing ``mem0.space_id`` at it works
but is logged as unsupported. ``user_id`` is the caller's user scope (hashed, as threads are
scoped), ``agent_id`` is ``mem0.agent_id`` (default ``memory_space_id``, the app's memory space).
The ``mem0`` section of workflow.yaml is ``Config``; keys and env vars: README.md.
Calls use ``DATAROBOT_API_TOKEN`` and count in ``MEMORY_CALL_COUNTS``. List it before guardrails
in ``PLUGINS`` (README.md says why).
Nothing here or in the default profile imports ``mem0`` or the mechanics until the app starts.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from pydantic import Field

from core.config import Section
from core.hooks import PluginContext, hookimpl

if TYPE_CHECKING:
    from langchain.agents.middleware import AgentMiddleware

logger = logging.getLogger(__name__)

DEFAULT_LLM_MODEL = "anthropic/claude-haiku-4-5-20251001"  # keep in sync with infra/__main__.py
ENTITLEMENT = "ENABLE_AGENTIC_MEMORY_API"
ENTITLEMENT_FIX = "ask your DataRobot admin to enable it, or remove mem0 from PLUGINS"
STARTUP_TIMEOUT = 30.0  # bounds mem0's ping, which has no timeout; the same as a Memory Service call's


class Config(Section):
    """The ``mem0`` section of workflow.yaml."""

    space_id: str | None = None  # use this space instead of the dedicated one
    space_key: str | None = None  # the dedicated space's dedup key; default <memory_space_id>-mem0
    llm_model: str = DEFAULT_LLM_MODEL  # the dedicated space's extraction model, when it is created
    agent_id: str | None = None  # default: memory_space_id
    top_k: int = Field(5, ge=0)
    max_chars: int = Field(2000, ge=0)
    # minimum similarity of a recalled memory; None: the server's default
    threshold: float | None = Field(None, ge=0, le=1)
    rerank: bool = False  # re-score hits with the server's reranker: better relevance, slower search
    recall_timeout: float = Field(1.0, ge=0)
    extract_timeout: float = Field(30.0, ge=0)


class Mem0Plugin:
    name = "mem0"
    config_model = Config

    def __init__(
        self,
        *,
        gateway: Any = None,  # tests: a prebuilt gateway (no space, no client)
        entitlement_transport: Any = None,  # tests: an httpx transport for the entitlements API
    ) -> None:
        self.gateway = gateway  # read by Mem0Middleware on every call; set by the lifespan
        self._injected = gateway is not None
        self.entitlement_transport = entitlement_transport
        self.scheduler: Any = None
        self.failure = ""  # why Mem0's startup failed: off until restart

    @hookimpl
    def app_preflight(self, context: PluginContext) -> str | None:
        if self._injected:
            return None
        from .client import lacks

        settings = context.settings
        if lacks(
            settings.datarobot_endpoint,
            settings.datarobot_api_token,
            ENTITLEMENT,
            transport=self.entitlement_transport,
            retry_transport=context.retry_transport,
        ):
            return f"Mem0 needs the {ENTITLEMENT} entitlement, which this account lacks: {ENTITLEMENT_FIX}"
        return None

    @hookimpl
    def app_off_reason(self) -> dict[str, str]:
        return {"mem0": self.failure} if self.failure else {}

    @hookimpl
    def agent_middleware(self, context: PluginContext) -> list[AgentMiddleware]:
        from .client import ADD_CONNECTIONS
        from .middleware import Mem0Middleware
        from .scheduler import BackgroundScheduler

        config: Config = context.settings.mem0
        self.scheduler = self.scheduler or BackgroundScheduler(config.extract_timeout, max_running=ADD_CONNECTIONS)
        return [
            Mem0Middleware(
                self,
                self.scheduler,
                agent_id=config.agent_id or context.settings.memory_space_id,
                top_k=config.top_k,
                max_chars=config.max_chars,
                threshold=config.threshold,
                rerank=config.rerank,
                recall_timeout=config.recall_timeout,
            )
        ]

    @hookimpl
    def app_lifespan(self, context: PluginContext):
        @asynccontextmanager
        async def lifespan() -> AsyncGenerator[None]:
            from .client import forbidden
            from .scheduler import describe_error

            self.failure = ""
            if not self._injected:
                try:
                    self.gateway = await self._connect(context)
                except Exception as exc:  # noqa: BLE001 - a failed startup turns Mem0 off, not the app
                    logger.debug("Mem0 startup raised", exc_info=True)
                    self.failure = (
                        f"ping refused (HTTP 403); Mem0 needs the {ENTITLEMENT} entitlement: {ENTITLEMENT_FIX}"
                        if forbidden(exc)
                        else f"startup raised {describe_error(exc)}; remove mem0 from PLUGINS to skip it"
                    )
            try:
                yield
            finally:
                if self.scheduler is not None:
                    await self.scheduler.drain(5.0)
                if self.gateway is not None:
                    await self.gateway.aclose()
                if not self._injected:
                    self.gateway = None

        return lifespan()

    async def _connect(self, context: PluginContext) -> Any:
        import httpx

        from . import client

        settings, memory, config = context.settings, context.memory, context.settings.mem0
        key = client.space_key(config.space_key or f"{settings.memory_space_id}-mem0")
        space_id, model = await client.resolve_space(
            memory.client,
            space_id=config.space_id or None,
            key=key,
            llm_model=config.llm_model,
            description=f"mem0 long-term memory ({settings.memory_space_id})",
        )
        if space_id == (await memory.space()).id:
            logger.warning(
                "Mem0: space %s is the chat memory space; sharing it is unsupported (testing only)", space_id
            )
        search_pool, other_pool = client.pools()  # recall never waits on extraction's connections
        calls = getattr(memory, "calls", None)

        def retrying(inner: httpx.AsyncBaseTransport, retries: int) -> httpx.AsyncBaseTransport:
            transport: httpx.AsyncBaseTransport = context.retry_transport(
                inner,
                retries=retries,
                backoff_base=settings.memory_backoff_base,
                backoff_max=settings.memory_backoff_max,
                retry_after_max=settings.memory_retry_after_max,
                budget=settings.memory_retry_budget,
                on_attempt=calls.record if calls is not None else None,
                on_retry=context.telemetry.retry_recorder("mem0"),
            )
            return transport

        # search sits under the recall deadline, so it is never retried; add is, within mem0.extract_timeout.
        mem0 = await asyncio.wait_for(
            client.build_client(
                settings.enclave_endpoint,
                settings.datarobot_api_token,
                space_id,
                search_transport=retrying(search_pool, 0),
                other_transport=retrying(other_pool, settings.memory_retries),
            ),
            STARTUP_TIMEOUT,
        )
        agent_id = config.agent_id or settings.memory_space_id
        logger.info(
            "Mem0: space %s (key %s), extraction model %s, agent_id %s",
            space_id,
            "pinned" if config.space_id else key,
            model or "unset",
            agent_id,
        )
        return client.Mem0Gateway(mem0)


def plugin() -> Mem0Plugin:
    """The plugin object ``PLUGINS=mem0`` loads (``backend.extensions.load_plugins``)."""
    return Mem0Plugin()
