"""JDBC plugin: one SQL tool family over configured sources (``list_sources``, ``list_tables``,
``describe_table``, ``sql_query``, and ``sql_execute`` behind write approval). Glue only; the
mechanics are ``sources`` (registry, credential mapping, validation), ``backends`` (protocol,
DuckDB), ``http_backend`` (DataRobot's ``/jdbcDataPreview/`` and ``/jdbcExecution/``),
``catalog``, ``impact``, ``tools`` and ``middleware``.

``jdbc.sources`` in workflow.yaml (``Config``) defaults to ``demo``, an in-process DuckDB seeded
from ``demo.sql``. The sources are validated at startup (a
bad config fails ``create_app``), the read tools are offered, and ``sql_execute`` is offered when
at least one source configures ``write``.
``jdbc.result_max_bytes`` caps the CSV a large ``sql_query`` result is saved
as. The datarobot backend calls DataRobot with ``DATAROBOT_API_TOKEN``. Nothing here or in the
default profile imports the mechanics, ``duckdb`` or ``sqlglot`` until the app starts.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import Field

from core.config import Section, named
from core.hooks import PluginContext, hookimpl

if TYPE_CHECKING:
    from langchain.agents.middleware import AgentMiddleware

    from core.credentials import CredentialSpec

    from .tools import JdbcToolkit

logger = logging.getLogger(__name__)

DEMO_SEED = Path(__file__).with_name("demo.sql")


class Config(Section):
    """The ``jdbc`` section of workflow.yaml."""

    # Each source by name, with the keys in the README. ``sources.parse_sources`` checks them when
    # the plugin starts.
    sources: Annotated[dict[str, dict[str, Any]], named(None)] = Field(
        default_factory=lambda: {
            "demo": {
                "backend": "duckdb",
                "url": ":memory:",
                "seed": str(DEMO_SEED),
                "description": "Demo customers and orders.",
            }
        },
        min_length=1,
    )
    result_max_bytes: int = Field(1_000_000, gt=0)


class JdbcPlugin:
    name = "jdbc"
    config_model = Config

    def __init__(
        self,
        *,
        transport: Any = None,  # tests: an httpx transport for the DataRobot JDBC routes
    ) -> None:
        self.transport = transport
        self._toolkit: JdbcToolkit | None = None

    def toolkit(self, context: PluginContext) -> JdbcToolkit:
        """The toolkit over the validated sources (built once)."""
        if self._toolkit is None:
            from .backends import build_backends
            from .sources import parse_sources
            from .tools import JdbcToolkit

            settings = context.settings
            sources = parse_sources(settings.jdbc.sources, oauth_providers=settings.oauth.ids)
            backends = build_backends(
                sources,
                endpoint=settings.datarobot_endpoint,
                token=settings.datarobot_api_token,
                transport=self.transport,
                retry_transport=context.retry_transport,
            )
            self._toolkit = JdbcToolkit(sources, backends, result_max_bytes=settings.jdbc.result_max_bytes)
        return self._toolkit

    @hookimpl
    def agent_middleware(self, context: PluginContext) -> list[AgentMiddleware]:
        toolkit = self.toolkit(context)
        from .middleware import JdbcMiddleware

        return [JdbcMiddleware(toolkit, include_write=bool(toolkit.write_sources))]

    @hookimpl
    def app_credential_specs(self, context: PluginContext) -> dict[str, CredentialSpec]:
        toolkit = self.toolkit(context)
        return {f"JDBC source {n!r}": s.spec for n, s in toolkit.sources.items() if s.spec is not None}

    @hookimpl
    def app_lifespan(self, context: PluginContext):
        toolkit = self.toolkit(context)

        @asynccontextmanager
        async def lifespan() -> AsyncGenerator[None]:
            sources = toolkit.sources.values()
            logger.info(
                "JDBC sources: %s", ", ".join(f"{s.name} ({s.backend}{', write' if s.write else ''})" for s in sources)
            )
            try:
                yield
            finally:
                await toolkit.aclose()

        return lifespan()


def plugin() -> JdbcPlugin:
    """The plugin object ``PLUGINS=jdbc`` loads (``backend.extensions.load_plugins``)."""
    return JdbcPlugin()
