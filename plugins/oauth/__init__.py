"""OAuth plugin: per-user accounts at third-party services, connected with consent in the chat.

The write side of ``platform_oauth`` (``backend.platform.credentials.PlatformOAuth``): routes under
``/api/oauth/`` start DataRobot-managed consent and store the resulting authorization id in
MemoryDocStore; tools declare ``requires_credential(CredentialSpec("token", "<provider>"))`` and the
base ``CredentialMiddleware`` pauses with ``credential_required`` (``acquire.method: oauth``)
when the user hasn't connected. The browser half is ``frontend/src/plugins/oauth/``.

``OAUTH_PROVIDERS`` must name a provider. Plugin settings: ``OAUTH_REDIRECT_URI``
(otherwise ``<public app URL>/api/oauth/callback``), ``OAUTH_PROVIDER_NAMES``
(``github=GitHub``; otherwise the platform's names), ``OAUTH_EXAMPLE_TOOLS=true`` (the example
``list_github_repos`` tool, with a ``github`` provider; ``GITHUB_API_URL``).
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from core.config import parse_mapping
from core.hooks import PluginContext, hookimpl

from .connections import DisplayNames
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
        redirect_uri: str | None = None,
        provider_names: str | None = None,
        example_tools: bool | None = None,
        github_api_url: str | None = None,
        github_transport: httpx.AsyncBaseTransport | None = None,  # tests: an httpx transport for the GitHub API
    ) -> None:
        env = os.getenv
        self.redirect_uri = redirect_uri or env("OAUTH_REDIRECT_URI") or None
        self.names = parse_mapping(provider_names if provider_names is not None else env("OAUTH_PROVIDER_NAMES", ""))
        self.example_tools = example_tools if example_tools is not None else env("OAUTH_EXAMPLE_TOOLS", "") == "true"
        self.github_api_url = github_api_url or env("GITHUB_API_URL", "https://api.github.com")
        self.github_transport = github_transport

    def _providers(self, context: PluginContext) -> dict[str, str]:
        return parse_mapping(context.settings.oauth_providers)

    @hookimpl
    def app_router(self, context: PluginContext):
        if not self._providers(context):
            return None
        if context.store is None:
            raise RuntimeError("The oauth plugin needs the app's store")
        redact_callback_in_access_log()  # the callback URL carries the code and state
        return build_router(
            context.store,
            DisplayNames(self.names),
            root_path=context.settings.root_path,
            redirect_uri=self.redirect_uri,
            caller=context.caller or no_caller,
        )

    @hookimpl
    def agent_tools(self, context: PluginContext) -> list[BaseTool]:
        if not (self.example_tools and "github" in self._providers(context)):
            return []
        from .tools import github_tools

        return github_tools(self.github_api_url, self.github_transport)

    @hookimpl
    def app_client_config(self, context: PluginContext) -> dict[str, dict[str, Any]]:
        if not (providers := self._providers(context)):
            return {}
        return {"oauth": {"providers": [{"name": n, "displayName": self.names.get(n, n)} for n in providers]}}

    @hookimpl
    def app_lifespan(self, context: PluginContext):
        if not (providers := self._providers(context)):
            return None

        @asynccontextmanager
        async def lifespan() -> AsyncGenerator[None]:
            # PlatformOAuth's component belongs to the credential chain, which closes it.
            logger.info("OAuth providers: %s", ", ".join(providers))
            yield

        return lifespan()


def plugin() -> OAuthPlugin:
    """The plugin object ``PLUGINS=oauth`` loads (``backend.extensions.load_plugins``)."""
    if not parse_mapping(os.getenv("OAUTH_PROVIDERS", "")):
        raise ValueError("oauth needs OAUTH_PROVIDERS, such as github=<DataRobot OAuth provider id>")
    return OAuthPlugin()
