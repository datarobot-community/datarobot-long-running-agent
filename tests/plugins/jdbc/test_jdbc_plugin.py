"""JdbcPlugin glue: inert without JDBC_SOURCES, fail-fast config, which tools it offers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.extensions import Extensions, PluginContext, create_plugin_manager
from backend.platform.doc_store import MemoryDocStore
from backend.server.factory import build_services
from plugins.jdbc import JdbcPlugin
from tests.conftest import fake_settings

SEED = str(Path(__file__).with_name("seed.sql"))
DEMO = {"backend": "duckdb", "url": ":memory:", "seed": SEED}


def collect(plugin, memory, **settings) -> Extensions:
    context = PluginContext(settings=fake_settings(**settings), memory=memory, store=MemoryDocStore(memory))
    return Extensions.collect(create_plugin_manager([plugin]), context)


def tool_names(ext: Extensions) -> list[str]:
    return [t.name for m in ext.middleware for t in m.tools]


def test_inert_without_jdbc_sources(memory, monkeypatch):
    monkeypatch.delenv("JDBC_SOURCES", raising=False)
    ext = collect(JdbcPlugin(), memory)
    assert (ext.tools, ext.middleware, ext.subagents, ext.interrupt_handlers) == ([], [], [], [])
    assert (ext.routers, ext.lifespans, ext.client_config, ext.credential_resolvers) == ([], [], {}, {})


def test_reads_jdbc_sources_from_the_environment(memory, monkeypatch, tmp_path):
    monkeypatch.setenv("JDBC_SOURCES", json.dumps({"demo": DEMO}))
    assert tool_names(collect(JdbcPlugin(), memory)) == ["list_sources", "list_tables", "describe_table", "sql_query"]
    path = tmp_path / "sources.yaml"
    path.write_text(f"demo:\n  backend: duckdb\n  url: ':memory:'\n  seed: {SEED}\n  write: {{approval: sql}}\n")
    monkeypatch.setenv("JDBC_SOURCES", str(path))
    assert "sql_execute" in tool_names(collect(JdbcPlugin(), memory))


def test_no_write_source_means_no_sql_execute(memory):
    ext = collect(JdbcPlugin(sources={"demo": DEMO, "ro": DEMO}), memory)
    assert "sql_execute" not in tool_names(ext)
    assert ext.tools == []  # tools ride on the middleware: main agent only
    (middleware,) = ext.middleware
    assert middleware.name == "Jdbc"


def test_write_source_adds_sql_execute_for_that_source_only(memory):
    ext = collect(JdbcPlugin(sources={"demo": {**DEMO, "write": True}, "ro": DEMO}), memory)
    (execute,) = [t for m in ext.middleware for t in m.tools if t.name == "sql_execute"]
    assert execute.args["source"]["const"] == "demo"


@pytest.mark.parametrize(
    ("sources", "message"),
    [
        ({"x": {"backend": "nope", "url": ":memory:"}}, "unknown backend"),
        (
            {"x": {"url": "jdbc:snowflake://a/", "credentials": {"kind": "oauth", "provider": "snowflake"}}},
            "'snowflake' is not in OAUTH_PROVIDERS (github)",
        ),
        ('{"x": ', "not valid JSON or YAML"),
    ],
)
def test_bad_config_fails_build_services(sources, message):
    with pytest.raises(ValueError) as err:
        build_services(fake_settings(oauth_providers="github=prov-gh"), [JdbcPlugin(sources=sources)])
    assert message in str(err.value)


async def test_lifespan_closes_backends_and_they_reopen(memory):
    plugin = JdbcPlugin(sources={"demo": DEMO})
    ext = collect(plugin, memory)
    async with ext.lifespan():
        assert plugin._toolkit is not None
        backend = plugin._toolkit.backends["demo"]
        await backend.query(None, "SELECT 1 AS a", None, 1)
        assert backend._con is not None
    assert backend._con is None
