"""JdbcPlugin glue: the required workflow.yaml section, fail-fast config, which tools it offers."""

from __future__ import annotations

import pytest

from backend.extensions import Extensions, PluginContext, create_plugin_manager
from backend.platform.doc_store import MemoryDocStore
from backend.server.factory import build_services
from plugins.jdbc import DEMO_SEED, JdbcPlugin
from tests.conftest import fake_settings

SEED = str(DEMO_SEED)
DEMO = {"backend": "duckdb", "url": ":memory:", "seed": SEED}


def collect(plugin, memory, sources, **jdbc) -> Extensions:
    settings = fake_settings([plugin], jdbc={"sources": sources, **jdbc})
    context = PluginContext(settings=settings, memory=memory, store=MemoryDocStore(memory))
    return Extensions.collect(create_plugin_manager([plugin]), context)


def tool_names(ext: Extensions) -> list[str]:
    return [t.name for m in ext.middleware for t in m.tools]


def test_no_section_is_the_demo_source():
    assert list(fake_settings([JdbcPlugin()]).jdbc.sources) == ["demo"]


@pytest.mark.parametrize("section", [{"sources": {}}, {"sources": {}, "extra": 1}])
def test_a_section_needs_at_least_one_source(section):
    with pytest.raises(ValueError, match="jdbc"):
        fake_settings([JdbcPlugin()], jdbc=section)


def test_reads_sources_from_the_section(memory):
    assert tool_names(collect(JdbcPlugin(), memory, {"demo": DEMO})) == [
        "list_sources",
        "list_tables",
        "describe_table",
        "sql_query",
    ]
    assert "sql_execute" in tool_names(collect(JdbcPlugin(), memory, {"demo": {**DEMO, "write": {"approval": "sql"}}}))


def test_no_write_source_means_no_sql_execute(memory):
    ext = collect(JdbcPlugin(), memory, {"demo": DEMO, "ro": DEMO})
    assert "sql_execute" not in tool_names(ext)
    assert ext.tools == []  # tools ride on the middleware: main agent only
    (middleware,) = ext.middleware
    assert middleware.name == "Jdbc"


def test_write_source_adds_sql_execute_for_that_source_only(memory):
    ext = collect(JdbcPlugin(), memory, {"demo": {**DEMO, "write": True}, "ro": DEMO})
    (execute,) = [t for m in ext.middleware for t in m.tools if t.name == "sql_execute"]
    assert execute.args["source"]["const"] == "demo"


@pytest.mark.parametrize(
    ("sources", "message"),
    [
        ({"x": {"backend": "nope", "url": ":memory:"}}, "unknown backend"),
        (
            {"x": {"url": "jdbc:snowflake://a/", "credentials": {"kind": "oauth", "provider": "snowflake"}}},
            "'snowflake' is not in oauth.providers (github)",
        ),
    ],
)
def test_bad_config_fails_build_services(sources, message):
    plugin = JdbcPlugin()
    oauth = {"providers": {"github": {"id": "prov-gh"}}}
    settings = fake_settings([plugin], agent_profile="bare", oauth=oauth, jdbc={"sources": sources})
    with pytest.raises(ValueError) as err:
        build_services(settings, [plugin])
    assert "jdbc.sources[x]: " in str(err.value) and message in str(err.value)


def test_result_max_bytes(memory):
    plugin = JdbcPlugin()
    collect(plugin, memory, {"demo": DEMO}, result_max_bytes=500)
    assert plugin._toolkit is not None and plugin._toolkit.result_max_bytes == 500
    with pytest.raises(ValueError, match="result_max_bytes"):
        fake_settings([plugin], jdbc={"sources": {"demo": DEMO}, "result_max_bytes": 0})


async def test_lifespan_closes_backends_and_they_reopen(memory):
    plugin = JdbcPlugin()
    ext = collect(plugin, memory, {"demo": DEMO})
    async with ext.lifespan():
        assert plugin._toolkit is not None
        backend = plugin._toolkit.backends["demo"]
        await backend.query(None, "SELECT 1 AS a", None, 1)
        assert backend._con is not None
    assert backend._con is None


def test_startup_fails_on_a_jdbc_source_without_credentials(monkeypatch):
    for var in ("WAREHOUSE_USER", "WAREHOUSE_PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    source = {"backend": "duckdb", "url": ":memory:", "credentials": {"kind": "static"}}

    def build():
        plugin = JdbcPlugin()
        build_services(fake_settings([plugin], agent_profile="bare", jdbc={"sources": {"warehouse": source}}), [plugin])

    with pytest.raises(ValueError, match="JDBC source 'warehouse' needs the 'warehouse' basic"):
        build()
    monkeypatch.setenv("WAREHOUSE_USER", "u")
    monkeypatch.setenv("WAREHOUSE_PASSWORD", "p")
    build()
