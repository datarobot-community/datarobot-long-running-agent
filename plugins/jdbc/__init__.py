"""JDBC plugin: one SQL tool family over configured sources (``list_sources``, ``list_tables``,
``describe_table``, ``sql_query``, and ``sql_execute`` behind write approval). Glue only; the
mechanics are ``sources`` (registry, credential mapping, validation), ``backends`` (protocol,
DuckDB), ``http_backend`` (DataRobot's ``/jdbcDataPreview/`` and ``/jdbcExecution/``),
``catalog``, ``impact``, ``tools`` and ``middleware``.

``JDBC_SOURCES`` (JSON, YAML, or the path of a .json/.yaml file) is required. The sources are
validated at startup (a bad config fails ``create_app``), the read tools are offered, and ``sql_execute`` is offered when at least one source configures ``write``.
``JDBC_RESULT_MAX_BYTES`` (default 1,000,000) caps the CSV a large ``sql_query`` result is saved
as. The datarobot backend calls DataRobot with ``DATAROBOT_API_TOKEN``. Nothing here or in the
default profile imports the mechanics, ``duckdb`` or ``sqlglot`` until the app starts.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from core.config import parse_mapping
from core.hooks import PluginContext, hookimpl

if TYPE_CHECKING:
    from langchain.agents.middleware import AgentMiddleware

    from core.credentials import CredentialSpec

    from .tools import JdbcToolkit

logger = logging.getLogger(__name__)


class JdbcPlugin:
    name = "jdbc"

    def __init__(
        self,
        *,
        sources: str | Mapping[str, Any] | None = None,
        result_max_bytes: int | None = None,
        transport: Any = None,  # tests: an httpx transport for the DataRobot JDBC routes
    ) -> None:
        self.config = sources if sources is not None else os.getenv("JDBC_SOURCES", "")
        self.result_max_bytes = result_max_bytes or int(os.getenv("JDBC_RESULT_MAX_BYTES", "1000000"))
        self.transport = transport
        self._toolkit: JdbcToolkit | None = None

    def toolkit(self, context: PluginContext):
        """The toolkit over the validated sources (built once), or None when unconfigured."""
        if not self.config:
            return None
        if self._toolkit is None:
            from .backends import build_backends
            from .sources import load_config, parse_sources
            from .tools import JdbcToolkit

            raw, base_dir = load_config(self.config)
            settings = context.settings
            sources = parse_sources(raw, oauth_providers=parse_mapping(settings.oauth_providers), base_dir=base_dir)
            backends = build_backends(
                sources,
                endpoint=settings.datarobot_endpoint,
                token=settings.datarobot_api_token,
                transport=self.transport,
            )
            self._toolkit = JdbcToolkit(sources, backends, result_max_bytes=self.result_max_bytes)
        return self._toolkit

    @hookimpl
    def agent_middleware(self, context: PluginContext) -> list[AgentMiddleware]:
        if (toolkit := self.toolkit(context)) is None:
            return []
        from .middleware import JdbcMiddleware

        return [JdbcMiddleware(toolkit, include_write=bool(toolkit.write_sources))]

    @hookimpl
    def app_credential_specs(self, context: PluginContext) -> dict[str, CredentialSpec]:
        if (toolkit := self.toolkit(context)) is None:
            return {}
        return {f"JDBC source {n!r}": s.spec for n, s in toolkit.sources.items() if s.spec is not None}

    @hookimpl
    def app_lifespan(self, context: PluginContext):
        if (toolkit := self.toolkit(context)) is None:
            return None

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
    plugin = JdbcPlugin()
    if not plugin.config:
        raise ValueError("jdbc needs JDBC_SOURCES: JSON, YAML, or the path of a .json/.yaml file")
    return plugin
