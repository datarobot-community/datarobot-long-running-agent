"""Plugin collection: ordering, merging, lifespans, spec validation, the pre-flight and the startup lines."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

import pluggy
import pytest

from backend.extensions import Extensions, PluginContext, create_plugin_manager, hookimpl, preflight

CONTEXT = PluginContext(settings=None, memory=None)


def collect(*plugins: object) -> Extensions:
    return Extensions.collect(create_plugin_manager(plugins), CONTEXT)


def make_plugin(label: str, log: list[str]):
    class Plugin:
        name = label

        @hookimpl
        def app_preflight(self):
            log.append(f"check {label}")

        @hookimpl
        def agent_tools(self):  # fewer arguments than the spec is fine
            return [f"{label}-tool"]

        @hookimpl
        def agent_middleware(self, context):
            return [f"{label}-mw"]

        @hookimpl
        def app_credential_resolvers(self):
            return {f"{label}-cred": object()}

        @hookimpl
        def app_client_config(self):
            return {label: {"on": True}}

        @hookimpl
        @asynccontextmanager
        async def app_lifespan(self):
            log.append(f"start {label}")
            yield
            log.append(f"stop {label}")

    return Plugin()


def test_contributions_follow_plugin_order():
    log: list[str] = []
    assert preflight(create_plugin_manager([make_plugin(x, log) for x in "abc"]), CONTEXT) == {}
    assert log == ["check a", "check b", "check c"]
    ext = collect(make_plugin("a", []), make_plugin("b", []), make_plugin("c", []))
    assert ext.tools == ["a-tool", "b-tool", "c-tool"]
    assert ext.middleware == ["a-mw", "b-mw", "c-mw"]
    assert list(ext.credential_resolvers) == ["a-cred", "b-cred", "c-cred"]
    assert ext.client_config == {"a": {"on": True}, "b": {"on": True}, "c": {"on": True}}


def test_no_plugins_is_empty():
    ext = collect()
    assert (ext.tools, ext.routers, ext.credential_resolvers, ext.client_config) == ([], [], {}, {})
    assert ext.backend_routes == {}


def routes_plugin(label: str, routes):
    class Plugin:
        name = label

        @hookimpl
        def agent_backend_routes(self, context):
            return routes

    return Plugin()


def test_backend_routes_merge_and_a_prefix_registered_twice_raises():
    factory = lambda rt: None  # noqa: E731
    plugins = routes_plugin("a", {"/a/": factory}), routes_plugin("none", None), routes_plugin("b", {"/b/": factory})
    ext = collect(*plugins)
    assert ext.backend_routes == {"/a/": factory, "/b/": factory}  # pluggy drops a None result
    with pytest.raises(ValueError, match="Backend route '/data/' is registered by two plugins"):
        collect(routes_plugin("a", {"/data/": factory}), routes_plugin("b", {"/data/": factory}))


@pytest.mark.asyncio
async def test_lifespans_start_in_order_and_stop_in_reverse():
    log: list[str] = []
    ext = collect(make_plugin("a", log), make_plugin("b", log))
    async with ext.lifespan():
        assert log == ["start a", "start b"]
    assert log == ["start a", "start b", "stop b", "stop a"]


def test_router_none_is_skipped_and_order_kept():
    class WithRouter:
        def __init__(self, router):
            self.router = router
            self.name = f"router-{router}-{id(self)}"

        @hookimpl
        def app_router(self):
            return self.router

    assert collect(WithRouter("r1"), WithRouter(None), WithRouter("r2")).routers == ["r1", "r2"]


def test_duplicate_credential_resolver_is_rejected():
    class Token:
        def __init__(self, name):
            self.name = name

        @hookimpl
        def app_credential_resolvers(self):
            return {"github": object()}

    with pytest.raises(ValueError, match="'github' is registered by two plugins"):
        collect(Token("one"), Token("two"))


def test_old_hook_name_fails_at_startup():
    """The hooks were renamed from ``dragent_*`` (no aliases): a plugin still using an old
    name is a startup error, not silently ignored."""

    class Stale:
        @hookimpl
        def dragent_tools(self):
            return []

    with pytest.raises(pluggy.PluginValidationError, match="dragent_tools"):
        create_plugin_manager([Stale()])


def test_misspelled_hook_fails_at_startup():
    class Typo:
        @hookimpl
        def agent_midleware(self):
            return []

    with pytest.raises(pluggy.PluginValidationError, match="agent_midleware"):
        create_plugin_manager([Typo()])


def test_unmarked_methods_are_ignored():
    class Plain:
        def agent_tools(self):
            return ["never"]

    assert collect(Plain()).tools == []


# --- the lazy runner on PluginContext (generic base seam for transport plugins) ---


def test_runner_is_lazy_on_plugin_context():
    from backend.extensions import Late
    from backend.server.factory import build_services
    from tests.conftest import fake_settings

    class Probe:
        name = "runner-probe"

        def __init__(self) -> None:
            self.context = None
            self.error = None

        @hookimpl
        def app_router(self, context):
            self.context = context
            try:
                context.runner  # noqa: B018 - reading it in a hook body must fail
            except RuntimeError as exc:
                self.error = str(exc)
            return None

    probe = Probe()
    services = build_services(fake_settings(), [probe])
    assert probe.error and "build_services" in probe.error
    assert probe.context is not None
    assert probe.context.runner is services.runner
    # Set once: a second build can't share (or overwrite) a context's runner.
    with pytest.raises(RuntimeError, match="already set"):
        probe.context.late_runner.set(services.runner)
    with pytest.raises(RuntimeError, match="not available"):
        _ = CONTEXT.runner
    assert isinstance(CONTEXT.late_runner, Late)


def test_plugin_context_stays_frozen_and_hashable():
    from dataclasses import FrozenInstanceError

    from backend.server.factory import build_services
    from tests.conftest import fake_settings

    services = build_services(fake_settings())
    context = PluginContext(settings=services.settings, memory=services.memory, store=services.store)
    context.late_runner.set(services.runner)
    hash(context)
    with pytest.raises(FrozenInstanceError):
        context.store = None  # ty: ignore[invalid-assignment]  # the test checks it is read-only
    # The runner is not part of equality or the repr (no recursion into the agent).
    assert context == PluginContext(settings=services.settings, memory=services.memory, store=services.store)
    assert "runner" not in repr(context) and "AgentRunner" not in repr(context)


def test_runner_seam_is_generic():
    """The base seam names no plugin: no transport-specific code (module or identifier) in the
    base. Docstrings may mention A2A as an example; code would spell it lowercase."""
    from pathlib import Path

    backend_dir = Path(__file__).resolve().parents[2] / "backend"
    for path in (backend_dir / "extensions.py", backend_dir / "server" / "factory.py"):
        assert "a2a" not in path.read_text(), path


# --- pre-flight: a plugin that can't run is turned off, and the app starts ---


class Checked:
    """Answers its pre-flight with ``failure`` (``None``: it can run), reports ``off`` as its off
    reason (``stop`` only once its lifespan has started), and records whether its lifespan ran."""

    def __init__(self, name: str, *, failure: str | None = None, off: str = "", stop: str = "") -> None:
        self.name, self.failure, self.off, self.stop = name, failure, off, stop
        self.started = False

    @hookimpl
    def app_preflight(self):
        return self.failure

    @hookimpl
    def app_off_reason(self):
        return {self.name: self.off} if self.off else {}

    @hookimpl
    def app_client_config(self):
        return {self.name: {}}

    @hookimpl
    @asynccontextmanager
    async def app_lifespan(self):
        self.started = True
        self.off = self.off or self.stop
        yield


def test_a_failing_preflight_turns_off_its_plugin_and_not_the_app(fake, monkeypatch, tmp_path, caplog):
    from fastapi.testclient import TestClient

    import backend.server.factory
    from backend.platform.memory import MemoryContext
    from backend.server.factory import create_app
    from tests.conftest import fake_settings

    class Raising(Checked):
        @hookimpl
        def app_preflight(self):
            raise RuntimeError("the check itself is broken")

    class Awaiting(Checked):
        @hookimpl
        async def app_preflight(self):
            return None

    monkeypatch.setattr(backend.server.factory, "MemoryContext", lambda s: MemoryContext(s, transport=fake.transport))
    caplog.set_level(logging.INFO)
    caplog.set_level(logging.DEBUG, logger="backend.extensions")
    plugins = [
        Checked("first"),
        Checked("failing", failure="needs X: set Y"),
        Checked("blank", failure=""),
        Raising("raising"),
        Awaiting("awaiting"),
        Checked("stopping", stop="STOP went away"),
        Checked("idle", off="IDLE is unset"),
    ]
    with pytest.warns(RuntimeWarning, match=r"Awaiting\.app_preflight' was never awaited"):
        app = create_app(fake_settings(static_dir=str(tmp_path)), plugins)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert [(r.levelname, r.getMessage()) for r in caplog.records if r.getMessage().startswith("Plugin ")] == [
            ("INFO", "Plugin first: on"),
            ("WARNING", "Plugin failing: failed (needs X: set Y); the app starts without it"),
            ("WARNING", "Plugin blank: failed (); the app starts without it"),
            ("WARNING", "Plugin raising: failed (pre-flight raised RuntimeError); the app starts without it"),
            (
                "WARNING",
                "Plugin awaiting: failed (pre-flight answered coroutine, not a message); the app starts without it",
            ),
            ("WARNING", "Plugin stopping: failed (STOP went away); the app starts without it"),
            ("INFO", "Plugin idle: off (IDLE is unset)"),
        ]
    assert list(app.state.services.extensions.client_config) == ["first", "stopping", "idle"]
    assert [p.started for p in plugins] == [True, False, False, False, False, True, True]
    assert [
        (r.levelname, r.getMessage(), r.exc_info is not None) for r in caplog.records if r.name == "backend.extensions"
    ] == [("DEBUG", "Pre-flight of raising raised", True)]


@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError], ids=["raises", "cancelled"])
def test_a_lifespan_that_raises_fails_startup_after_the_plugin_lines(fake, monkeypatch, tmp_path, caplog, error):
    import backend.server.factory
    from backend.platform.memory import MemoryContext
    from backend.server.factory import create_app
    from tests.conftest import fake_settings

    class Crashing(Checked):
        @hookimpl
        @asynccontextmanager
        async def app_lifespan(self):
            raise error("cannot start")
            yield

    monkeypatch.setattr(backend.server.factory, "MemoryContext", lambda s: MemoryContext(s, transport=fake.transport))
    caplog.set_level(logging.INFO)
    plugins = [
        Checked("first"),
        Checked("failing", failure="needs X: set Y"),
        Crashing("crashing"),
        Checked("later"),
        Checked("idle", off="IDLE is unset"),
    ]
    app = create_app(fake_settings(static_dir=str(tmp_path)), plugins)

    async def start() -> None:
        async with app.router.lifespan_context(app):
            pass

    with pytest.raises(error, match="cannot start"):
        asyncio.run(start())
    assert [(r.levelname, r.getMessage()) for r in caplog.records if r.getMessage().startswith("Plugin ")] == [
        ("INFO", "Plugin first: not started"),
        ("WARNING", "Plugin failing: failed (needs X: set Y)"),
        ("INFO", "Plugin crashing: not started"),
        ("INFO", "Plugin later: not started"),
        ("INFO", "Plugin idle: off (IDLE is unset)"),
    ]
