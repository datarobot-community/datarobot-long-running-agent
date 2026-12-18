"""OAuth plugin: per-user accounts at third-party services, connected with consent in the chat.

The write side of ``platform_oauth`` (``backend.platform.credentials.PlatformOAuth``): routes under
``/api/oauth/`` start DataRobot-managed consent and store the resulting authorization id in
MemoryDocStore; tools declare ``requires_credential(CredentialSpec("token", "<provider>"))`` and the
base ``CredentialMiddleware`` pauses with ``credential_required`` (``acquire.method: oauth``)
when the user hasn't connected. The browser half is ``frontend/src/plugins/oauth/``.

Its providers are the core ``oauth.providers``, which must name one; each provider's
``display_name`` is what the UI shows (otherwise the platform's name). Its other keys are in the
same section (``core.config.OAuthConfig``).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from core.hooks import PluginContext, hookimpl

from .connections import DisplayNames, FlowClient, OpenService
from .routes import build_router, no_caller, redact_callback_in_access_log

if TYPE_CHECKING:
    import httpx
    from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


class OAuthPlugin:
    name = "oauth"

    def __init__(
        self,
        *,
        github_transport: httpx.AsyncBaseTransport | None = None,  # tests: an httpx transport for the GitHub API
        service: OpenService | None = None,  # tests: a fake OAuth service
    ) -> None:
        self.github_transport = github_transport
        self.service = service

    def _providers(self, context: PluginContext) -> dict[str, str]:
        """``{name: provider id}``. Every hook starts here, so no providers fails startup."""
        ids: dict[str, str] = context.settings.oauth.ids
        if not ids:
            raise ValueError(
                "The oauth plugin needs oauth.providers in workflow.yaml, such as"
                " {github: {id: <DataRobot OAuth provider id>}}, or pick providers in `dr start`"
                " (`task start`; `task deploy` for the workload)"
            )
        return ids

    @hookimpl
    def app_router(self, context: PluginContext):
        self._providers(context)
        if context.store is None:
            raise RuntimeError("The oauth plugin needs the app's store")
        redact_callback_in_access_log()  # the callback URL carries the code and state
        return build_router(
            context.store,
            DisplayNames({p.name: p.display_name for p in context.settings.oauth.providers.values() if p.display_name}),
            root_path=context.settings.root_path,
            redirect_uri=context.settings.oauth.redirect_uri,
            caller=context.caller or no_caller,
            service=self.service
            or FlowClient(
                context.settings.oauth_endpoint or context.settings.datarobot_endpoint,
                context.settings.app_token,
                context.retry_transport,
            ),
        )

    @hookimpl
    def agent_tools(self, context: PluginContext) -> list[BaseTool]:
        providers = self._providers(context)
        if not context.settings.oauth.example_tools:
            return []
        from .tools import box_tools, drive_tools, github_tools

        retry = context.retry_transport
        tools: list[BaseTool] = []
        if "github" in providers:
            tools += github_tools(context.settings.oauth.github_api_url, self.github_transport, retry_transport=retry)
        if "google" in providers:
            tools += drive_tools(retry_transport=retry)
        if "box" in providers:
            tools += box_tools(retry_transport=retry)
        return tools

    @hookimpl
    def app_client_config(self, context: PluginContext) -> dict[str, dict[str, Any]]:
        self._providers(context)
        return {
            "oauth": {
                "providers": [
                    {"name": p.name, "displayName": p.display_name or p.name}
                    for p in context.settings.oauth.providers.values()
                ]
            }
        }

    @hookimpl
    def app_lifespan(self, context: PluginContext):
        providers = self._providers(context)

        @asynccontextmanager
        async def lifespan() -> AsyncGenerator[None]:
            # PlatformOAuth's component belongs to the credential chain, which closes it.
            logger.info("OAuth providers: %s", ", ".join(providers))
            yield

        return lifespan()


def plugin() -> OAuthPlugin:
    """The plugin object ``PLUGINS=oauth`` loads (``backend.extensions.load_plugins``)."""
    return OAuthPlugin()
