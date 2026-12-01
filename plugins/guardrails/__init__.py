"""Guardrails plugin: datarobot-dome moderation (``datarobot-moderations``) driven by a
``moderation_config.yaml``, applied as agent middleware. Glue only; the mechanics are
``moderation`` (the dome adapter, timeouts, message helpers), ``middleware`` and ``filters``
(holds the answer back from the stream until the response stage ran).

``MODERATION_CONFIG`` is the path of a ``moderation_config.yaml`` (dome schema); the one next to
this file is the default. ``MODERATION_TOOL_CONFIG`` (a second ``moderation_config.yaml``; its ``stage: prompt`` guards run on each tool result) adds
the tool stage. The pipeline is built once, at startup,
with the app's ``DATAROBOT_ENDPOINT`` and ``DATAROBOT_API_TOKEN`` (the service token, not the
caller's); the dome checks those with a live GET, so a bad config or credential fails
``create_app``. Nothing here or in the default profile imports ``datarobot_dome`` or the
mechanics until the app starts. Async only.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.hooks import EventFilter, PluginContext, hookimpl

if TYPE_CHECKING:
    from langchain.agents.middleware import AgentMiddleware

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path(__file__).with_name("moderation_config.yaml")


class GuardrailsPlugin:
    name = "guardrails"
    # load_plugins fails unless it is last in PLUGINS: its guards must wrap every other plugin's
    # middleware, and mem0 must see its verdict (docs/guides/plugins.md, "Order").
    load_last = True

    def __init__(
        self,
        *,
        config: str | None = None,
        moderator: Any = None,
        tool_config: str | None = None,
        tool_moderator: Any = None,
    ) -> None:
        self.config = config if config is not None else os.getenv("MODERATION_CONFIG") or str(DEFAULT_CONFIG)
        self.tool_config = tool_config if tool_config is not None else os.getenv("MODERATION_TOOL_CONFIG", "")
        self._built = {"prompt": moderator, "tool": tool_moderator}  # tests: prebuilt (offline) moderators

    def _get(self, kind: str, path: str, context: PluginContext) -> Any:
        """A moderator (built once), or None when unconfigured."""
        if not path and self._built[kind] is None:
            return None
        if self._built[kind] is None:
            from .moderation import build_moderator

            settings = context.settings
            self._built[kind] = build_moderator(
                path, endpoint=settings.datarobot_endpoint, api_token=settings.datarobot_api_token
            )
        return self._built[kind]

    def moderator(self, context: PluginContext) -> Any:
        return self._get("prompt", self.config, context)

    def tool_moderator(self, context: PluginContext) -> Any:
        return self._get("tool", self.tool_config, context)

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
            return None

        def described(m: Any) -> Any:
            return m.describe() if hasattr(m, "describe") else m

        @asynccontextmanager
        async def lifespan() -> AsyncGenerator[None]:
            metrics = "on" if os.getenv("MLOPS_DEPLOYMENT_ID") else "off (no MLOPS_DEPLOYMENT_ID)"
            logger.info(
                "Guardrails: %s; tool outputs: %s; custom metrics %s",
                described(moderator) if moderator else "off",
                described(tools) if tools else "off",
                metrics,
            )
            await _warm_token_counter()
            yield

        return lifespan()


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
