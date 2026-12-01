"""Plugins reach MemoryDocStore through PluginContext, and no module imports a plugin: the backend
loads the ones named in ``PLUGINS`` by name (``backend.extensions.load_plugins``)."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from backend.extensions import hookimpl
from backend.platform.doc_store import MemoryDocStore
from backend.server.factory import build_services
from tests.conftest import fake_settings

REPO = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO / "backend"
PLUGINS_DIR = REPO / "plugins"


class StorePlugin:
    name = "store-probe"

    def __init__(self) -> None:
        self.context = None

    @hookimpl
    def agent_tools(self, context):
        self.context = context
        return []


def test_plugin_hook_receives_the_doc_store():
    plugin = StorePlugin()
    services = build_services(fake_settings(), [plugin])  # offline: nothing connects until first use
    assert plugin.context is not None
    assert isinstance(plugin.context.store, MemoryDocStore)
    assert plugin.context.store is services.store  # one instance for the app and every plugin
    assert plugin.context.memory is services.memory
    assert services.store._memory is services.memory


async def test_plugin_can_use_the_store(memory):
    from backend.extensions import PluginContext

    context = PluginContext(settings=fake_settings(), memory=memory, store=MemoryDocStore(memory))
    assert context.store is not None
    await context.store.put("probe", "user:x", "doc", {"ok": True})
    assert await context.store.get("probe", "user:x", "doc") == {"ok": True}


def _base_modules() -> list[Path]:
    """Every module under backend/."""
    return [path for path in BACKEND_DIR.rglob("*.py") if ".venv" not in path.parts]


def _imported_plugins(source: str, package: list[str]) -> list[str]:
    """Plugin packages (``plugins.<name>``, or a name in one) named by any import in ``source``,
    a module of ``package``. A plugin not yet on disk is caught too."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets = [alias.name.split(".") for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            module = base + (node.module.split(".") if node.module else [])
            # `from plugins import oauth` names a plugin through the alias.
            targets = [module + [alias.name] for alias in node.names]
        else:
            continue
        found += [".".join(t) for t in targets if len(t) >= 2 and t[0] == "plugins"]
    return found


def _offending_imports(path: Path) -> list[str]:
    return _imported_plugins(path.read_text(), _package_of(path))


def _package_of(path: Path) -> list[str]:
    return list(path.relative_to(REPO).parent.parts)


def _user_modules() -> list[Path]:
    """Every module of the user's agent (agent/) and the example profiles (examples/)."""
    return [path for top in ("agent", "examples") for path in (REPO / top).rglob("*.py")]


def test_base_imports_no_plugin():
    """No module under backend/, agent/ or examples/ imports a plugin: PLUGINS names them."""
    offenders = {
        str(p.relative_to(REPO)): hits for p in [*_base_modules(), *_user_modules()] if (hits := _offending_imports(p))
    }
    assert offenders == {}


def _import_main(monkeypatch):
    """The real ``backend.main`` (create_app and get_settings stubbed): its ``plugins`` are the
    ones ``PLUGINS`` names, loaded as production loads them."""
    import importlib

    import backend.config
    import backend.server.factory

    monkeypatch.setattr(backend.server.factory, "create_app", lambda settings, plugins: None)
    monkeypatch.setattr(backend.config, "get_settings", lambda: fake_settings())
    monkeypatch.delitem(sys.modules, "backend.main", raising=False)
    main = importlib.import_module("backend.main")
    monkeypatch.delitem(sys.modules, "backend.main")
    return main


# Every plugin's settings; tests unset them so each starts from the defaults.
PLUGIN_ENV = (
    "OAUTH_PROVIDERS",
    "OAUTH_EXAMPLE_TOOLS",
    "MCP_SERVERS",
    "GLOBAL_MCP_URL",
    "JDBC_SOURCES",
    "MODERATION_CONFIG",
    "MODERATION_TOOL_CONFIG",
    "A2A_AGENTS",
    "REPOS_ALLOWED",
    "RUN_LIMITS",
)


def test_main_loads_no_plugins_by_default(monkeypatch):
    """PLUGINS is the only switch: unset, backend.main loads none."""
    for name in (*PLUGIN_ENV, "PLUGINS"):
        monkeypatch.delenv(name, raising=False)
    assert _import_main(monkeypatch).plugins == []


@pytest.mark.parametrize(
    ("name", "setting"),
    [("mcp", "MCP_SERVERS"), ("jdbc", "JDBC_SOURCES"), ("oauth", "OAUTH_PROVIDERS"), ("git_repos", "REPOS_ALLOWED")],
)
def test_a_listed_plugin_without_its_setting_fails_at_startup(monkeypatch, name, setting):
    from backend.extensions import PluginLoadError, load_plugins

    for env in PLUGIN_ENV:
        monkeypatch.delenv(env, raising=False)
    with pytest.raises(PluginLoadError, match=f"{name} needs {setting}"):
        load_plugins([name])


def test_main_loads_the_plugins_named_in_plugins(monkeypatch):
    """backend.main loads what PLUGINS names, in that order."""
    from backend.extensions import plugin_name

    monkeypatch.setenv("MCP_SERVERS", "global")
    monkeypatch.setenv("OAUTH_PROVIDERS", "github=gh")
    monkeypatch.setenv("PLUGINS", "mcp,oauth")
    assert [plugin_name(p) for p in _import_main(monkeypatch).plugins] == ["mcp", "oauth"]


MCP_LIBRARIES = (
    "mcp",
    "langchain_mcp_adapters",
    "jwt",
    "plugins.mcp.auth_context",
    "plugins.mcp.client",
    "plugins.mcp.headers",
    "plugins.mcp.middleware",
)
JDBC_LIBRARIES = (
    "duckdb",
    "sqlglot",
    *(f"plugins.jdbc.{m}" for m in ("sources", "backends", "http_backend", "catalog", "impact", "tools", "middleware")),
)
GUARDRAILS_LIBRARIES = ("datarobot_dome", "plugins.guardrails.moderation", "plugins.guardrails.middleware")
MEM0_LIBRARIES = (
    "mem0",
    "qdrant_client",
    "posthog",
    *(f"plugins.mem0.{m}" for m in ("client", "recall", "scheduler", "middleware")),
)
GIT_REPOS_LIBRARIES = tuple(f"plugins.git_repos.{m}" for m in ("gitcmd", "cache", "tools"))
A2A_LIBRARIES = (
    "a2a",
    "google.api_core",
    "proto",
    *(f"plugins.a2a.{m}" for m in ("translate", "tasks", "server", "client", "subagent")),
)


def test_default_profile_does_not_import_plugin_libraries():
    """In a fresh interpreter (other tests import them): importing backend.main as production does
    (create_app stubbed; PLUGINS unset, so every plugin is loaded) and running the pre-flight and
    collecting main.plugins with no plugin configured loads neither the MCP client libraries nor
    pyjwt nor the MCP plugin's mechanics, nor duckdb, sqlglot or any of the JDBC plugin's mechanics
    (sources included), nor datarobot_dome or the guardrails plugin's mechanics, nor mem0 (or its
    qdrant/posthog imports) or the mem0 plugin's mechanics, nor a2a-sdk or the A2A plugin's
    mechanics, nor the git_repos plugin's mechanics. It contributes nothing, routes included."""
    code = f"""
import json, sys
import backend.server.factory
backend.server.factory.create_app = lambda settings, plugins: None
import backend.main
from backend.config import Settings
from backend.extensions import Extensions, PluginContext, create_plugin_manager, preflight
pm, context = create_plugin_manager(backend.main.plugins), PluginContext(settings=Settings(), memory=None)
failed = preflight(pm, context)
ext = Extensions.collect(pm, context)
paths = [r.path for router in ext.routers for r in router.routes]
empty = (failed, ext.middleware, ext.lifespans, paths, ext.tools, ext.credential_resolvers, ext.backend_routes) == ({{}}, [], [], [], [], {{}}, {{}})
print(json.dumps({{"empty": empty, "loaded": [m for m in {MCP_LIBRARIES + JDBC_LIBRARIES + GUARDRAILS_LIBRARIES + MEM0_LIBRARIES + A2A_LIBRARIES + GIT_REPOS_LIBRARIES!r} if m in sys.modules]}}))
"""
    env = {k: v for k, v in os.environ.items() if k not in (*PLUGIN_ENV, "PLUGINS")}
    env |= {"DATAROBOT_ENDPOINT": "https://example.invalid/api/v2", "DATAROBOT_API_TOKEN": "t"}
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout.strip().splitlines()[-1]) == {"empty": True, "loaded": []}


def test_import_check_catches_plugin_imports():
    source = (
        "from plugins import oauth\n"
        "import plugins.mcp.tools\n"
        "from plugins.a2a import x\n"
        "from backend.extensions import PluginContext, hookimpl\n"
        "from . import hookspecs\n"
    )
    assert sorted(_imported_plugins(source, ["backend"])) == [
        "plugins.a2a.x",
        "plugins.mcp.tools",
        "plugins.oauth",
    ]
