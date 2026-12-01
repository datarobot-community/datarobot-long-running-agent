"""Global MCP plugin: DataRobot Global MCP's tools (e.g. ``catalog_query_datastore``) in the
agent, called on behalf of the run's caller. Glue only; the mechanics are ``client`` (discovery,
per-call headers), ``middleware`` (dynamic tools, error mapping), ``headers`` and
``auth_context`` (the signed ``X-DataRobot-Authorization-Context``).

``MCP_SERVERS`` is required: a comma list of ``name=url``, or ``global`` for
``GLOBAL_MCP_URL`` (default ``{DATAROBOT_ENDPOINT}/genai/globalmcp/mcp``). Each run lists every
server's tools once, and each listing and call sends the caller's headers: ``Authorization:
Bearer`` (the chain's ``token``/``datarobot`` credential, else the app token), the auth context signed with ``SESSION_SECRET_KEY`` (omitted
without one), and ``x-datarobot-<provider>-access-token`` for ``MCP_FORWARD_PROVIDERS`` only.
``MCP_TIMEOUT`` (seconds, default 30) bounds each call; a run's listing gets at most 10 in total, after the headers.
Servers in ``MCP_XAA_SERVERS`` get the caller's exchanged IdP token instead, and with
``MCP_FORWARD_INBOUND_HEADERS=true`` the caller's ``x-datarobot-*`` headers (``xaa``).
Nothing here or in the default profile imports ``mcp``, the adapters or pyjwt until the app starts.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, cast

from core.config import parse_list
from core.credentials import (
    EXTERNAL_HEADER,
    Credential,
    CredentialNeeded,
    CredentialSpec,
    CredentialUnavailable,
    provider_header,
)
from core.hooks import PluginContext, hookimpl

if TYPE_CHECKING:
    import httpx
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.tools import BaseTool

    from .client import HeaderSource
    from .middleware import Toolset

logger = logging.getLogger(__name__)

DR_TOKEN = CredentialSpec("token", "datarobot")
SUBAGENT_NOTE = "Only the main agent has this tool: don't delegate work that needs it to a subagent."


class AppToken:
    """The app's own DataRobot token, as a resolver for ``call_headers``' fallback."""

    def __init__(self, token: str) -> None:
        self.token = token

    async def resolve(self, spec: CredentialSpec, ctx: object) -> Credential | None:
        return Credential({"access_token": self.token}, source="env") if self.token else None


class MCPPlugin:
    name = "mcp"

    def __init__(
        self,
        *,
        servers: str | None = None,
        global_url: str | None = None,
        forward_providers: str | None = None,
        secret: str | None = None,
        timeout: float | None = None,
        xaa_servers: str | None = None,
        xaa_transport: object = None,  # tests: httpx transport to the IdP and the metadata
        forward_inbound: bool | None = None,
    ) -> None:
        env = os.getenv
        self.servers_spec = servers if servers is not None else env("MCP_SERVERS", "")
        self.global_url = global_url or env("GLOBAL_MCP_URL") or None
        self.forward = parse_list(
            forward_providers if forward_providers is not None else env("MCP_FORWARD_PROVIDERS", "")
        )
        self.secret = secret if secret is not None else env("SESSION_SECRET_KEY") or None
        self.timeout = timeout or float(env("MCP_TIMEOUT", "30"))
        self.xaa_servers = parse_list(xaa_servers if xaa_servers is not None else env("MCP_XAA_SERVERS", ""))
        self.xaa_transport = xaa_transport
        self.forward_inbound = (
            forward_inbound if forward_inbound is not None else env("MCP_FORWARD_INBOUND_HEADERS", "").lower() == "true"
        )
        self._toolset: Toolset | None = None

    def servers(self, context: PluginContext) -> dict[str, str]:
        """``{name: url}``; empty means the plugin is off. A malformed entry fails at startup."""
        found: dict[str, str] = {}
        for item in parse_list(self.servers_spec):
            name, _, url = item.partition("=") if "=" in item else (item, "", "")
            if name == "global" and not url:
                url = self.global_url or f"{context.settings.datarobot_endpoint}/genai/globalmcp/mcp"
            if not name.strip() or not url.strip().startswith(("http://", "https://")) or name in found:
                raise ValueError(f"MCP_SERVERS: expected 'global' or name=http(s)://url, got {item!r}")
            found[name.strip()] = url.strip()
        return found

    @property
    def toolset(self):
        if self._toolset is None:
            from .middleware import Toolset

            self._toolset = Toolset()
        return self._toolset

    @hookimpl
    def agent_middleware(self, context: PluginContext) -> list[AgentMiddleware]:
        if not self.servers(context):
            return []
        from .middleware import McpToolsMiddleware

        return [McpToolsMiddleware(self.toolset, timeout=self.timeout, reraise=(CredentialUnavailable,))]

    @hookimpl
    def app_credential_specs(self, context: PluginContext) -> dict[str, CredentialSpec]:
        """Forwarded providers, and under ``STRICT_IDENTITY`` the caller's DataRobot token."""
        if not self.servers(context):
            return {}
        specs = {f"MCP_FORWARD_PROVIDERS {p!r}": CredentialSpec("token", p) for p in self.forward}
        if context.settings.strict_identity or not context.settings.datarobot_api_token:
            specs["MCP tool calls"] = DR_TOKEN
        return specs

    def _xaa_sources(
        self, servers: dict[str, str], subject: CredentialSpec, client: httpx.AsyncClient
    ) -> dict[str, HeaderSource]:
        """``MCP_XAA_SERVERS``' header sources (see xaa.py). Settings are ``MCP_XAA_*``, else each
        server's metadata, read on first use (``lazy_params``)."""
        if not self.xaa_servers:
            return {}
        if unknown := [n for n in self.xaa_servers if n not in servers]:
            raise ValueError(f"MCP_XAA_SERVERS: {', '.join(unknown)} not in MCP_SERVERS")
        from core.xaa import AgentKey, FlowParams

        from .xaa import header_source, lazy_params

        key, pinned = AgentKey.from_env(), FlowParams.from_env("MCP_XAA_")
        sources: dict[str, HeaderSource] = {}
        for name in self.xaa_servers:
            if pinned is not None:

                async def params(pinned: FlowParams = pinned) -> FlowParams:
                    return pinned

            else:
                params = lazy_params(name, servers[name], client, timeout=10.0)
            sources[name] = header_source(params, key, subject, client, forward_inbound=self.forward_inbound)
        return sources

    @hookimpl
    def app_lifespan(self, context: PluginContext):
        if not (servers := self.servers(context)):
            return None
        settings = context.settings

        @asynccontextmanager
        async def lifespan() -> AsyncGenerator[None]:
            import httpx

            from .auth_context import AuthContextSigner
            from .client import McpServer, discover
            from .headers import call_headers

            signer = AuthContextSigner(self.secret)
            # Private to the plugin, never in the chain (see headers.py).
            # STRICT_IDENTITY: no fallback, listing and calls carry only the caller's token.
            app_token = None if settings.strict_identity else AppToken(settings.datarobot_api_token)
            forward = {
                EXTERNAL_HEADER if p == settings.external_token_provider else provider_header(p): CredentialSpec(
                    "token", p
                )
                for p in self.forward
            }

            async def header_source(ctx) -> dict[str, str]:
                return await call_headers(
                    ctx,
                    token_spec=DR_TOKEN,
                    fallback=app_token,
                    forward=forward,
                    skip=(CredentialUnavailable,),
                    signer=signer,
                )

            subject = CredentialSpec("token", settings.external_token_provider)
            # The metadata and the exchange's token requests, retried on transient errors.
            inner = cast(httpx.AsyncBaseTransport, self.xaa_transport) or httpx.AsyncHTTPTransport()
            xaa_client = httpx.AsyncClient(
                transport=context.retry_transport(inner) if context.retry_transport else inner
            )
            xaa = self._xaa_sources(servers, subject, xaa_client)
            sources = {name: header_source for name in servers} | xaa
            listed = [McpServer(n, u, self.timeout) for n, u in servers.items()]

            async def lister(ctx, ask: bool) -> list[BaseTool]:
                return await discover(
                    listed,
                    sources,
                    ctx,
                    timeout=min(self.timeout, 10.0),
                    description_suffix=SUBAGENT_NOTE,
                    reraise=(CredentialNeeded,) if ask else (),
                    retry=context.retry_transport,
                )

            self.toolset.lister = lister
            self.toolset.refresh = lambda ctx, server: server in xaa and xaa[server].forget(ctx)  # ty: ignore[missing-attribute]
            logger.info("MCP servers: %s; tools are listed per run", ", ".join(servers))
            try:
                yield
            finally:
                self.toolset.lister = self.toolset.refresh = None
                await xaa_client.aclose()

        return lifespan()


def plugin() -> MCPPlugin:
    """The plugin object ``PLUGINS=mcp`` loads (``backend.extensions.load_plugins``)."""
    if not os.getenv("MCP_SERVERS", "").strip():
        raise ValueError("mcp needs MCP_SERVERS: 'global', or a comma list of name=url")
    return MCPPlugin()
