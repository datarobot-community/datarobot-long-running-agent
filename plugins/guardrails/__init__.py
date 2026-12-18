"""Guardrails plugin: datarobot-dome moderation (``datarobot-moderations``) driven by the
``guardrails`` section of workflow.yaml, applied as agent middleware. Glue only; the mechanics are
``moderation`` (the dome adapter, timeouts, message helpers), ``middleware`` and ``filters``
(holds the answer back from the stream until the response stage ran).

The section's blocks (``Config``) are in the dome's ``moderation_config.yaml`` schema, which the
dome validates. Each pipeline is built once, at startup, with the app's ``DATAROBOT_ENDPOINT``
and ``DATAROBOT_API_TOKEN`` (the service token, not the caller's); when a guard needs DataRobot,
the dome checks those with a live GET and a bad credential fails ``create_app``. A bad config
always fails startup. Nothing here or in the default profile imports ``datarobot_dome`` or the
mechanics until the app starts. Async only.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from core.config import Section
from core.hooks import EventFilter, PluginContext, hookimpl

if TYPE_CHECKING:
    from langchain.agents.middleware import AgentMiddleware

logger = logging.getLogger(__name__)


class Config(Section):
    """``guardrails:`` in workflow.yaml. Both blocks are free-form here; the dome validates them."""

    # Prompt and response guards. Absent: no prompt or response stage.
    moderation: dict[str, Any] | None = None
    # Its stage: prompt guards run on each tool result. Absent: no tool stage.
    tool_moderation: dict[str, Any] | None = None


class GuardrailsPlugin:
    name = "guardrails"
    config_model = Config
    # load_plugins fails unless it is last in PLUGINS: its guards must wrap every other plugin's
    # middleware, and mem0 must see its verdict (docs/guides/plugins.md, "Order").
    load_last = True

    def __init__(self, *, moderator: Any = None, tool_moderator: Any = None) -> None:
        # Tests: prebuilt (offline) moderators; False turns that stage off.
        self._built = {"prompt": moderator, "tool": tool_moderator}

    def _get(self, kind: str, raw: dict[str, Any] | None, context: PluginContext) -> Any:
        """A moderator (built once), or None when off."""
        if self._built[kind] is None and raw is not None:
            from .moderation import build_moderator

            settings = context.settings
            self._built[kind] = build_moderator(raw, endpoint=settings.datarobot_endpoint, api_token=settings.app_token)
        return None if self._built[kind] is False else self._built[kind]

    def moderator(self, context: PluginContext) -> Any:
        return self._get("prompt", context.settings.guardrails.moderation, context)

    def tool_moderator(self, context: PluginContext) -> Any:
        return self._get("tool", context.settings.guardrails.tool_moderation, context)

    @hookimpl
    def run_event_filters(self, context: PluginContext) -> list[EventFilter]:
        if (moderator := self.moderator(context)) is None or not moderator.holds_response:
            return []
        from .filters import HoldBack

        return [HoldBack(moderator).events]

    @hookimpl
    def agent_middleware(self, context: PluginContext) -> list[AgentMiddleware]:
        moderator, tools = self.moderator(context), self.tool_moderator(context)
        if moderator is None and tools is None:
            return []
        from .middleware import GuardrailsMiddleware

        # Last in PLUGINS (load_last), so it wraps every other plugin's middleware; profile middleware
        # comes after it (graph.build_parts), so a profile after_agent hook runs first.
        return [GuardrailsMiddleware(moderator, tools)]

    @hookimpl
    def app_lifespan(self, context: PluginContext):
        moderator, tools = self.moderator(context), self.tool_moderator(context)
        if moderator is None and tools is None:
            logger.warning(
                "Guardrails: on in PLUGINS, but workflow.yaml sets no guardrails section: nothing is moderated"
            )
            return None

        def described(m: Any) -> Any:
            return m.describe() if hasattr(m, "describe") else m

        @asynccontextmanager
        async def lifespan() -> AsyncGenerator[None]:
            logger.info(
                "Guardrails: %s; tool outputs: %s; guard metrics %s",
                described(moderator) if moderator else "off",
                described(tools) if tools else "off",
                _metrics_state(),
            )
            await _warm_token_counter()
            try:
                yield
            finally:
                for m in (moderator, tools):
                    if hasattr(m, "close"):
                        await m.close()

        return lifespan()


def _metrics_state() -> str:
    """Whether OTel guard metrics go out: the dome records them only with ``OTEL_EXPORTER_OTLP_ENDPOINT``
    set, into the app's meter provider, which exists only with ``OTEL_METRICS_ENABLED`` (``telemetry``)."""
    from opentelemetry import metrics
    from opentelemetry.sdk.metrics import MeterProvider

    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return "off (no OTEL_EXPORTER_OTLP_ENDPOINT)"
    if not isinstance(metrics.get_meter_provider(), MeterProvider):
        return "off (no OTel meter provider: OTEL_METRICS_ENABLED)"
    return "on"


async def _warm_token_counter() -> None:
    """Load tiktoken's cl100k_base off the event loop now, not on the first guarded run. The image
    and ``task install`` put it in TIKTOKEN_CACHE_DIR, so it isn't downloaded here."""
    from datarobot_dome import guard_executor

    try:
        await asyncio.to_thread(guard_executor.get_token_count, "warm")
    except Exception as exc:  # noqa: BLE001 - token_count guards go unavailable; say why
        logger.warning(
            "Guardrails: could not load the tiktoken encoding (%s); token_count guards will be unavailable", exc
        )


def plugin() -> GuardrailsPlugin:
    """The plugin object ``PLUGINS=guardrails`` loads (``backend.extensions.load_plugins``)."""
    return GuardrailsPlugin()
