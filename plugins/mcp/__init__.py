"""Global MCP plugin: DataRobot Global MCP's tools (e.g. ``catalog_query_datastore``) in the
agent, called on behalf of the run's caller. Glue only; the mechanics are ``client`` (discovery,
per-call headers), ``middleware`` (dynamic tools, error mapping), ``headers`` and
``auth_context`` (the signed ``X-DataRobot-Authorization-Context``).

The servers are the ``mcp`` section of ``workflow.yaml`` (``Config``); ``global`` without a url is
``mcp.global_url`` (default ``{DATAROBOT_ENDPOINT}/genai/globalmcp/mcp``). Each run lists every
server's tools once, and each listing and call sends the caller's headers. ``auth: datarobot``:
``Authorization: Bearer`` (the chain's ``token``/``datarobot`` credential, else the app token),
the auth context signed with ``session_secret_key`` (omitted without one), and
``x-datarobot-<provider>-access-token`` for the server's ``forward_providers`` only.
``auth: xaa``: the caller's exchanged IdP token (``xaa``), and with ``forward_inbound_headers``
the caller's ``x-datarobot-*`` headers.
``mcp.timeout`` (seconds) bounds each call; a run's listing gets at most 10 in total, after the headers.
Nothing here or in the default profile imports ``mcp``, the adapters or pyjwt until the app starts.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Annotated, Literal, Self, cast

from pydantic import Field, model_validator

from core.config import Section, XAATarget, env, named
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


class Server(Section):
    name: str  # its key in mcp.servers
    url: str | None = None  # only ``global`` may leave it out
    # datarobot: the caller's DataRobot headers; xaa: the caller's exchanged IdP token.
    auth: Literal["datarobot", "xaa"] = "datarobot"
    forward_providers: list[str] = Field(default_factory=list)  # datarobot only
    forward_inbound_headers: bool = False  # xaa only
    xaa: XAATarget | None = None  # xaa only; without it, the server's metadata (``xaa.py``)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.url is None and self.name != "global":
            raise ValueError(f"mcp server {self.name!r} needs a url")
        if self.url is not None and not self.url.startswith(("http://", "https://")):
            raise ValueError(f"mcp server {self.name!r}: url must be http(s), got {self.url!r}")
        if self.auth != "xaa" and (self.xaa or self.forward_inbound_headers):
            raise ValueError(f"mcp server {self.name!r}: xaa and forward_inbound_headers need auth: xaa")
        if self.auth == "xaa" and self.forward_providers:
            raise ValueError(f"mcp server {self.name!r}: forward_providers needs auth: datarobot")
        return self


class Config(Section):
    """The ``mcp`` section of ``workflow.yaml``."""

    servers: Annotated[dict[str, Server], named()] = Field(
        default_factory=lambda: {"global": Server(name="global")}, min_length=1
    )
    global_url: str | None = Field(None, json_schema_extra=env("GLOBAL_MCP_URL"))
    timeout: float = Field(30.0, gt=0)


class MCPPlugin:
    name = "mcp"
    config_model = Config

    def __init__(
        self,
        *,
        xaa_transport: object = None,  # tests: httpx transport to the IdP and the metadata
    ) -> None:
        self.xaa_transport = xaa_transport
        self._toolset: Toolset | None = None

    def servers(self, context: PluginContext) -> dict[str, Server]:
        """The section's servers by name, each with its url (``global``'s filled in)."""
        default = context.settings.mcp.global_url or f"{context.settings.datarobot_endpoint}/genai/globalmcp/mcp"
        if not default.startswith(("http://", "https://")):
            raise ValueError(f"mcp.global_url (GLOBAL_MCP_URL) must be an http(s) URL, got {default!r}")
        return {
            s.name: s if s.url else s.model_copy(update={"url": default}) for s in context.settings.mcp.servers.values()
        }

    @property
    def toolset(self):
        if self._toolset is None:
            from .middleware import Toolset

            self._toolset = Toolset()
        return self._toolset

    @hookimpl
    def agent_middleware(self, context: PluginContext) -> list[AgentMiddleware]:
        from .middleware import McpToolsMiddleware

        return [
            McpToolsMiddleware(self.toolset, timeout=context.settings.mcp.timeout, reraise=(CredentialUnavailable,))
        ]

    @hookimpl
    def app_credential_specs(self, context: PluginContext) -> dict[str, CredentialSpec]:
        """Forwarded providers, and for ``auth: datarobot`` servers under ``STRICT_IDENTITY`` the
        caller's DataRobot token."""
        servers = context.settings.mcp.servers.values()
        specs = {
            f"MCP server {s.name!r} forward_providers {p!r}": CredentialSpec("token", p)
            for s in servers
            for p in s.forward_providers
        }
        if any(s.auth == "datarobot" for s in servers) and (
            context.settings.strict_identity or not context.settings.datarobot_api_token
        ):
            specs["MCP tool calls"] = DR_TOKEN
        return specs

    def _xaa_sources(
        self, context: PluginContext, servers: dict[str, Server], subject: CredentialSpec, client: httpx.AsyncClient
    ) -> dict[str, HeaderSource]:
        """``auth: xaa`` servers' header sources (see xaa.py): the server's ``xaa`` over the
        top-level ``xaa`` section, else its metadata, read on first use (``lazy_params``)."""
        xaa_servers = [s for s in servers.values() if s.auth == "xaa"]
        if not xaa_servers:
            return {}
        from core.xaa import AgentKey, FlowParams

        from .xaa import header_source, lazy_params

        xaa = context.settings.xaa
        key = AgentKey.from_config(context.settings)
        sources: dict[str, HeaderSource] = {}
        for server in xaa_servers:
            if server.xaa is not None:

                async def params(pinned: FlowParams = FlowParams.for_target(xaa, server.xaa)) -> FlowParams:
                    return pinned

            else:
                params = lazy_params(server.name, cast(str, server.url), client, timeout=10.0)
            sources[server.name] = header_source(
                params, key, subject, client, forward_inbound=server.forward_inbound_headers
            )
        return sources

    @hookimpl
    def app_lifespan(self, context: PluginContext):
        servers = self.servers(context)
        settings = context.settings
        timeout = settings.mcp.timeout
        secret = settings.session_secret_key or None

        @asynccontextmanager
        async def lifespan() -> AsyncGenerator[None]:
            import httpx

            from core.proxies import transports

            from .auth_context import AuthContextSigner
            from .client import McpServer, discover
            from .headers import call_headers

            signer = AuthContextSigner(secret)
            # Private to the plugin, never in the chain (see headers.py).
            # STRICT_IDENTITY: no fallback, listing and calls carry only the caller's token.
            app_token = None if settings.strict_identity else AppToken(settings.datarobot_api_token)

            def header_source(providers: list[str]) -> HeaderSource:
                forward = {
                    EXTERNAL_HEADER if p == settings.external_token_provider else provider_header(p): CredentialSpec(
                        "token", p
                    )
                    for p in providers
                }

                async def source(ctx) -> dict[str, str]:
                    return await call_headers(
                        ctx,
                        token_spec=DR_TOKEN,
                        fallback=app_token,
                        forward=forward,
                        skip=(CredentialUnavailable,),
                        signer=signer,
                    )

                return source

            subject = CredentialSpec("token", settings.external_token_provider)
            # The metadata and the exchange's token requests, retried on transient errors.
            xaa_client = httpx.AsyncClient(**transports(context.retry_transport, test_transport=self.xaa_transport))
            xaa = self._xaa_sources(context, servers, subject, xaa_client)
            sources = {n: header_source(s.forward_providers) for n, s in servers.items() if n not in xaa} | xaa
            listed = [McpServer(n, cast(str, s.url), timeout) for n, s in servers.items()]

            async def lister(ctx, ask: bool) -> list[BaseTool]:
                return await discover(
                    listed,
                    sources,
                    ctx,
                    timeout=min(timeout, 10.0),
                    description_suffix=SUBAGENT_NOTE,
                    reraise=(CredentialNeeded,) if ask else (),
                    retry_transport=context.retry_transport,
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
    return MCPPlugin()
