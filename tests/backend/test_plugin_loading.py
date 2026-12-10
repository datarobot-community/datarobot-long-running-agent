"""PLUGINS: the plugins named there load in order, and a bad list fails at startup naming the fix."""

from __future__ import annotations

import importlib
import importlib.metadata
import sys
import tomllib
import types
from pathlib import Path

import pluggy
import pytest

from backend import extensions
from backend.config import Settings
from backend.extensions import PluginLoadError, available_plugins, create_plugin_manager, hookimpl, load_plugins
from backend.server.factory import create_app
from tests.conftest import env_settings, fake_settings


def _probe(monkeypatch, name: str, plugin: object | None = None, **attrs) -> types.ModuleType:
    """A fake ``plugins.<name>`` package in ``sys.modules`` whose ``plugin()`` returns ``plugin``."""
    module = types.ModuleType(f"plugins.{name}")
    if plugin is not None:
        module.plugin = lambda: plugin
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, f"plugins.{name}", module)
    return module


class Recorder:
    def __init__(self, name: str, calls: list[str]) -> None:
        self.name = name
        self._calls = calls

    @hookimpl
    def agent_tools(self):
        self._calls.append(self.name)
        return []


# ── order ──


def test_plugins_load_in_the_order_listed(extras_installed):
    plugins = load_plugins(["mcp", "oauth", "guardrails"])
    assert [type(p).__name__ for p in plugins] == ["MCPPlugin", "OAuthPlugin", "GuardrailsPlugin"]


def test_hooks_run_in_plugins_order(monkeypatch):
    calls: list[str] = []
    _probe(monkeypatch, "probe_b", Recorder("probe_b", calls))
    _probe(monkeypatch, "probe_a", Recorder("probe_a", calls))
    pm = create_plugin_manager(load_plugins(["probe_b", "probe_a"]))
    pm.hook.agent_tools(context=None)
    assert calls == ["probe_b", "probe_a"]


def test_every_plugin_package_has_a_factory(extras_installed):
    """Every plugins/<name>/ builds its plugin with plugin(); a package may stay out of the
    default and load only when PLUGINS names it."""
    for name in available_plugins():
        _, problem = extensions._load_one(name, lambda: "")
        assert problem is None, problem


# ── guardrails last ──


@pytest.mark.parametrize(
    ("names", "after"), [(["guardrails", "mem0"], "mem0"), (["oauth", "guardrails", "mcp", "jdbc"], "mcp, jdbc")]
)
def test_guardrails_must_be_last(names, after, extras_installed):
    with pytest.raises(PluginLoadError) as e:
        load_plugins(names)
    assert e.value.problems == [
        f"Plugin 'guardrails' must be last in PLUGINS, so it wraps every other plugin (it is listed before {after}). "
        "Move it to the end."
    ]


def test_load_last_applies_to_any_plugin(monkeypatch):
    last = Recorder("probe_last", [])
    last.load_last = True
    _probe(monkeypatch, "probe_last", last)
    assert load_plugins(["oauth", "probe_last"])[-1] is last
    with pytest.raises(PluginLoadError, match="'probe_last' must be last"):
        load_plugins(["probe_last", "oauth"])


# ── Settings.plugins ──


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, ()), ("", ()), (" ", ()), (" mcp , oauth ", ("mcp", "oauth")), ("mem0,", ("mem0",))],
)
def test_settings_read_plugins(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("PLUGINS", raising=False)
    else:
        monkeypatch.setenv("PLUGINS", raw)
    assert env_settings().plugins == expected


def test_empty_plugins_loads_none(monkeypatch):
    monkeypatch.setenv("PLUGINS", "")
    assert load_plugins(Settings(datarobot_endpoint="https://x", datarobot_api_token="t").plugins) == []


# ── startup errors ──


def test_unknown_name_lists_the_available_plugins():
    with pytest.raises(PluginLoadError) as e:
        load_plugins(["oauth", "mem1"])
    (problem,) = e.value.problems
    assert "PLUGINS names 'mem1', which is not a plugin (no plugins/mem1/)" in problem
    assert "Available: a2a, git_repos, guardrails" in problem and "Fix the name or remove it" in problem


@pytest.mark.parametrize("name", ["../x", "Mem0", "plugins.mcp", "mcp:plugin", "", "1a"])
def test_bad_name_fails_before_any_import(monkeypatch, name):
    monkeypatch.setattr(extensions.importlib, "import_module", lambda *a: pytest.fail("imported"))
    with pytest.raises(PluginLoadError, match="which is not a plugin name"):
        load_plugins([name])


def test_duplicate_is_named(extras_installed):
    with pytest.raises(PluginLoadError) as e:
        load_plugins(["mcp", "oauth", "mcp"])
    assert e.value.problems == [
        "PLUGINS lists 'mcp' twice; list each plugin once (order matters: see docs/guides/plugins.md)."
    ]


def test_every_problem_is_reported_at_once():
    with pytest.raises(PluginLoadError) as e:
        load_plugins(["nope", "oauth", "oauth", "Bad"])
    assert len(e.value.problems) == 3
    assert str(e.value).startswith("Cannot load the plugins in PLUGINS:\n- ")


def _without(monkeypatch, *missing: str):
    real = importlib.metadata.distribution

    def distribution(name: str):
        if name in missing:
            raise importlib.metadata.PackageNotFoundError(name)
        return real(name)

    monkeypatch.setattr(extensions.importlib.metadata, "distribution", distribution)


def test_missing_extra_fails_even_when_unconfigured(monkeypatch):
    _without(monkeypatch, "mem0ai")
    with pytest.raises(PluginLoadError) as e:
        load_plugins(["oauth", "mem0"])
    assert e.value.problems == [
        "Plugin 'mem0' needs the 'mem0' extra, but mem0ai is not installed. "
        "Run task install with it in PLUGINS (a deployed workload: task deploy), or remove mem0 from PLUGINS."
    ]


def test_missing_project_distribution_fails_loudly(monkeypatch):
    """A renamed [project].name must not turn the extra check off silently."""
    monkeypatch.setattr(extensions, "DISTRIBUTION", "renamed-app")
    extensions._extras.cache_clear()
    try:
        with pytest.raises(PluginLoadError) as e:
            load_plugins(["oauth", "mem0"])
        (problem,) = e.value.problems
        assert "the project distribution 'renamed-app' is not installed" in problem
        assert "set DISTRIBUTION in backend/extensions.py" in problem
        assert load_plugins([]) == []  # nothing to check
    finally:
        extensions._extras.cache_clear()


def test_extra_requirements_come_from_the_project_metadata():
    assert extensions._extra_requirements("jdbc") == ["duckdb", "sqlglot"]
    assert extensions._extra_requirements("guardrails") == ["datarobot-moderations"]
    assert extensions._extra_requirements("oauth") == []  # no extra: nothing to check


def test_every_plugin_has_an_extra():
    """`uv sync --extra <plugin>` for each plugin in PLUGINS (task install, the image) needs one per plugin."""
    pyproject = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())
    assert set(pyproject["project"]["optional-dependencies"]) == set(available_plugins())


def test_extra_names_are_normalized(monkeypatch):
    """Build backends write ``extra == 'git-repos'`` for an extra named ``git_repos`` (PEP 685)."""
    requires = ["somelib>=1; extra == 'git-repos'", "other; python_version >= '3.12' and extra == \"Run.Limits\""]
    monkeypatch.setattr(extensions.importlib.metadata, "requires", lambda dist: requires)
    extensions._extras.cache_clear()
    try:
        assert extensions._extra_requirements("git_repos") == ["somelib"]
        assert extensions._extra_requirements("run_limits") == ["other"]
    finally:
        extensions._extras.cache_clear()


def test_plugin_without_an_extra_passes(monkeypatch):
    _without(monkeypatch, "mem0ai", "duckdb")
    assert [type(p).__name__ for p in load_plugins(["oauth", "run_limits"])] == ["OAuthPlugin", "RunLimitsPlugin"]


def test_missing_module_inside_a_plugin_is_a_missing_dependency(monkeypatch):
    real = importlib.import_module

    def broken(name, *args):
        if name == "plugins.probe_broken":
            raise ModuleNotFoundError("No module named 'somelib'", name="somelib")
        return real(name, *args)

    monkeypatch.setattr(extensions.importlib, "import_module", broken)
    with pytest.raises(PluginLoadError) as e:
        load_plugins(["probe_broken"])
    assert e.value.problems == [
        "Plugin 'probe_broken' imports 'somelib', which is not installed. "
        "Run task install with it in PLUGINS (a deployed workload: task deploy), or remove probe_broken from PLUGINS."
    ]


def test_missing_submodule_of_a_plugin_is_not_an_install_problem(monkeypatch):
    real = importlib.import_module

    def broken(name, *args):
        if name == "plugins.probe_sub":
            raise ModuleNotFoundError("No module named 'plugins.probe_sub.helpers'", name="plugins.probe_sub.helpers")
        return real(name, *args)

    monkeypatch.setattr(extensions.importlib, "import_module", broken)
    with pytest.raises(PluginLoadError) as e:
        load_plugins(["probe_sub"])
    (problem,) = e.value.problems
    assert "could not be imported" in problem and "Check the package under plugins/probe_sub/" in problem
    assert "uv sync" not in problem


def test_a_factory_value_error_joins_the_other_problems(monkeypatch):
    def bad():
        raise ValueError("PROBE_LIMIT must be a number, got 'x'")

    _probe(monkeypatch, "probe_bad").plugin = bad
    with pytest.raises(PluginLoadError) as e:
        load_plugins(["nope", "probe_bad"])
    assert e.value.problems[1] == "Plugin 'probe_bad': PROBE_LIMIT must be a number, got 'x'"


def test_package_without_a_factory(monkeypatch):
    _probe(monkeypatch, "probe_nofactory")
    with pytest.raises(PluginLoadError, match=r"plugins.probe_nofactory has no plugin\(\) factory"):
        load_plugins(["probe_nofactory"])


def test_factory_name_must_match_the_package(monkeypatch):
    _probe(monkeypatch, "probe_named", Recorder("other", []))
    with pytest.raises(PluginLoadError, match=r"returned a plugin named 'other'; its name must be 'probe_named'"):
        load_plugins(["probe_named"])


# Every plugin, in a working order, as the docs and .env.example spell it out.
ALL_PLUGINS = ("oauth", "mcp", "jdbc", "git_repos", "a2a", "run_limits", "mem0", "guardrails")


@pytest.mark.parametrize("path", [".env.example", "docs/reference/configuration.md", "docs/guides/plugins.md"])
def test_documented_plugin_list_matches(path, extras_installed):
    """The full PLUGINS list in the docs names every plugin, guardrails last, and loads."""
    assert set(ALL_PLUGINS) == set(available_plugins()) and ALL_PLUGINS[-1] == "guardrails"
    assert [extensions.plugin_name(p) for p in load_plugins(ALL_PLUGINS)] == list(ALL_PLUGINS)
    text = (Path(__file__).resolve().parents[2] / path).read_text()
    assert ",".join(ALL_PLUGINS) in text


# ── a misspelled hook name still fails at startup ──


class Typo:
    name = "probe_typo"

    @hookimpl
    def agent_tool(self):  # singular: not a hook
        return []


def test_misspelled_hook_in_a_loaded_plugin_fails_at_startup(monkeypatch):
    _probe(monkeypatch, "probe_typo", Typo())
    with pytest.raises(pluggy.PluginValidationError, match="agent_tool"):
        create_app(fake_settings(), load_plugins(["probe_typo"]))
