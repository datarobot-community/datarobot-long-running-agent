"""Plugin wiring: loading the plugins named in ``PLUGINS`` (``load_plugins``), the plugin manager,
the pre-flight (``preflight``) and ``Extensions``, the merged contributions that ``build_parts`` and
the composition root (``factory.create_app``) consume. The hook contracts (``PluginContext``,
``hookimpl``, the specs) are in ``core/hooks.py``.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import logging
import pkgutil
import re
from collections.abc import AsyncGenerator, Callable, Iterable, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING, Any

import pluggy

import core.hooks as hookspecs
from core.hooks import Late, PluginContext, hookimpl

from .config import Settings, read_settings

if TYPE_CHECKING:
    from deepagents import CompiledSubAgent, SubAgent
    from fastapi import APIRouter
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.tools import BaseTool

    from core.credentials import CredentialResolver, CredentialSpec
    from core.hooks import EventFilter

    from .server.interrupts import InterruptHandler

__all__ = [
    "Extensions",
    "Late",
    "PluginContext",
    "PluginLoadError",
    "available_plugins",
    "config_sections",
    "create_plugin_manager",
    "hookimpl",
    "load_plugins",
    "off_reasons",
    "preflight",
]

logger = logging.getLogger(__name__)

# The distribution whose extras hold the plugins' libraries: [project].name in the root
# pyproject.toml. Rename it there and here together (load_plugins fails until they match).
DISTRIBUTION = "agent-app"
_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")
_EXTRA_MARKER = re.compile(r"""\bextra\s*==\s*['"]([^'"]+)['"]""")
_REQUIREMENT_NAME = re.compile(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


class PluginLoadError(ValueError):
    """``PLUGINS`` names plugins that can't be loaded; ``problems`` says what to fix for each."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("Cannot load the plugins in PLUGINS:\n" + "\n".join(f"- {p}" for p in problems))


def available_plugins() -> list[str]:
    """The ``plugins/<name>/`` packages, by name."""
    package = importlib.import_module("plugins")  # dynamic: backend never imports a plugin statically
    return sorted(m.name for m in pkgutil.iter_modules(package.__path__) if m.ispkg and not m.name.startswith("_"))


def _normalize(name: str) -> str:
    """PEP 503/685 normal form: build backends write ``extra == 'git-repos'`` for ``git_repos``."""
    return re.sub(r"[-_.]+", "-", name).lower()


@cache
def _extras() -> dict[str, tuple[str, ...]]:
    """The root project's extras (normalized name -> the distributions each installs).

    Raises ``PackageNotFoundError`` when ``DISTRIBUTION`` isn't installed, so the extra check
    can't pass silently.
    """
    requires = importlib.metadata.requires(DISTRIBUTION) or []
    extras: dict[str, tuple[str, ...]] = {}
    for requirement in requires:
        spec, _, marker = requirement.partition(";")
        if match := _REQUIREMENT_NAME.match(spec):
            for extra in {_normalize(e) for e in _EXTRA_MARKER.findall(marker)}:
                extras[extra] = (*extras.get(extra, ()), str(match.group(1)))
    return extras


def _extra_requirements(extra: str) -> list[str]:
    """Distributions the root project's ``extra`` installs (none if there is no such extra)."""
    return list(_extras().get(_normalize(extra), ()))


def _installed(distribution: str) -> bool:
    try:
        importlib.metadata.distribution(distribution)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def _install_hint(name: str) -> str:
    return f"Run task install with it in PLUGINS (a deployed workload: task deploy), or remove {name} from PLUGINS."


def _import_problem(name: str, error: ModuleNotFoundError, available: Callable[[], str]) -> str:
    module_name = f"plugins.{name}"
    if error.name == module_name:
        return (
            f"PLUGINS names {name!r}, which is not a plugin (no plugins/{name}/). "
            f"Available: {available()}. Fix the name or remove it from PLUGINS."
        )
    if error.name == "plugins" or (error.name or "").startswith(f"{module_name}."):
        return f"Plugin {name!r} could not be imported: {error}. Check the package under plugins/{name}/."
    if not error.name:
        return f"Plugin {name!r} could not be imported: {error}."
    return f"Plugin {name!r} imports {error.name!r}, which is not installed. " + _install_hint(name)


def _load_one(name: str, available: Callable[[], str]) -> tuple[object | None, str | None]:
    """The plugin object ``plugins.<name>.plugin()`` builds, or what's wrong."""
    if missing := [d for d in _extra_requirements(name) if not _installed(d)]:
        return None, f"Plugin {name!r} needs the {name!r} extra, but {', '.join(missing)} is not installed. " + (
            _install_hint(name)
        )
    module_name = f"plugins.{name}"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        return None, _import_problem(name, e, available)
    factory = getattr(module, "plugin", None)
    if not callable(factory):
        return None, f'{module_name} has no plugin() factory; see docs/guides/plugins.md, "A minimal plugin".'
    try:
        plugin = factory()
    except ValueError as e:  # a malformed setting the constructor reads
        return None, f"Plugin {name!r}: {e}"
    if (built := plugin_name(plugin)) != name:
        return None, f"{module_name}.plugin() returned a plugin named {built!r}; its name must be {name!r}."
    return plugin, None


def load_plugins(names: Iterable[str]) -> list[object]:
    """The plugins ``names`` lists (``Settings.plugins``, from ``PLUGINS``), built in that order.

    Each name is the package ``plugins.<name>``, whose ``plugin()`` builds the plugin object.
    Raises ``PluginLoadError`` listing every problem (a bad or unknown name, a duplicate, a
    plugin whose extra is not installed, a package without ``plugin()``, a ``ValueError`` from
    ``plugin()`` such as a malformed setting, a ``load_last`` plugin that isn't listed last),
    each with its fix.
    The extra is checked whether or not the plugin is configured, so a missing one fails here.
    """
    problems: list[str] = []
    plugins: list[object] = []
    seen: set[str] = set()

    @cache
    def available() -> str:
        try:
            return ", ".join(available_plugins()) or "none"
        except ModuleNotFoundError:
            return "none"

    names = list(names)
    if names:
        try:
            _extras()
        except importlib.metadata.PackageNotFoundError:
            raise PluginLoadError(
                [
                    f"Cannot check the plugins' extras: the project distribution {DISTRIBUTION!r} is not "
                    "installed. Run uv sync; if you renamed [project].name in pyproject.toml, set "
                    "DISTRIBUTION in backend/extensions.py to the new name."
                ]
            ) from None
    for position, name in enumerate(names):
        if not _NAME.match(name):
            problems.append(
                f"PLUGINS names {name!r}, which is not a plugin name (lower-case letters, digits and _, "
                "like git_repos). Fix it or remove it from PLUGINS."
            )
        elif name in seen:
            problems.append(
                f"PLUGINS lists {name!r} twice; list each plugin once (order matters: see docs/guides/plugins.md)."
            )
        else:
            seen.add(name)
            plugin, problem = _load_one(name, available)
            if problem:
                problems.append(problem)
            else:
                plugins.append(plugin)
                if getattr(plugin, "load_last", False) and position != len(names) - 1:
                    problems.append(
                        f"Plugin {name!r} must be last in PLUGINS, so it wraps every other plugin "
                        f"(it is listed before {', '.join(names[position + 1 :])}). Move it to the end."
                    )
    if problems:
        raise PluginLoadError(problems)
    return plugins


def config_sections(plugins: Iterable[object]) -> dict[str, Any]:
    """``{plugin name: its workflow.yaml section model}`` for the plugins that declare one."""
    return {plugin_name(p): model for p in plugins if (model := getattr(p, "config_model", None))}


def load_settings(plugins: Sequence[object] = (), *args: Any, **kwargs: Any) -> Settings:
    """``backend.config.read_settings`` with the sections of ``plugins``; the sections of plugins
    that aren't loaded are skipped."""
    sections = config_sections(plugins)
    return read_settings(sections, set(available_plugins()) - set(sections), *args, **kwargs)


def plugin_name(plugin: object) -> str:
    name: str | None = getattr(plugin, "name", None)
    return name or type(plugin).__name__


def create_plugin_manager(plugins: Iterable[object] = ()) -> pluggy.PluginManager:
    """A manager with ``plugins`` registered so that hooks run in the order they are listed."""
    pm = pluggy.PluginManager(hookspecs.PROJECT)
    pm.add_hookspecs(hookspecs)
    # pluggy calls the most recently registered implementation first.
    for plugin in reversed(list(plugins)):
        pm.register(plugin, name=plugin_name(plugin))
    pm.check_pending()
    return pm


def _flatten(results: list[list[Any]]) -> list[Any]:
    return [item for result in results for item in result]


def _merge(results: list[dict[str, Any]], what: str) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for result in results:
        for key, value in result.items():
            if key in merged:
                raise ValueError(f"{what} {key!r} is registered by two plugins")
            merged[key] = value
    return merged


def off_reasons(pm: pluggy.PluginManager, context: PluginContext) -> dict[str, str]:
    """``{plugin name: why it is off}`` from every registered plugin's ``app_off_reason``."""
    reasons: dict[str, str] = _merge(pm.hook.app_off_reason(context=context), "Off reason")
    return reasons


def preflight(pm: pluggy.PluginManager, context: PluginContext) -> dict[str, str]:
    """Every plugin's pre-flight check, in ``PLUGINS`` order: ``{plugin name: why it can't run}``.
    Each check is called on its own: one that raises, or answers something other than ``None`` or a
    message, fails only its plugin. Each plugin named is unregistered from ``pm``, so none of its
    other hooks runs."""
    failed: dict[str, str] = {}
    kwargs = {"context": context}
    for impl in reversed(pm.hook.app_preflight.get_hookimpls()):  # pluggy calls the last registered first
        try:
            answer = impl.function(**{arg: kwargs[arg] for arg in impl.argnames})
        except Exception as e:
            logger.debug("Pre-flight of %s raised", impl.plugin_name, exc_info=True)
            answer = f"pre-flight raised {type(e).__name__}"  # the type only: a message may carry a URL or a token
        if isinstance(answer, str):
            failed[impl.plugin_name] = answer
        elif answer is not None:
            failed[impl.plugin_name] = f"pre-flight answered {type(answer).__name__}, not a message"
    for name in failed:
        pm.unregister(name=name)
    return failed


@dataclass
class Extensions:
    """Everything the app's extension seams accept, merged from all plugins."""

    tools: list[BaseTool] = field(default_factory=list)
    middleware: list[AgentMiddleware] = field(default_factory=list)
    subagents: list[SubAgent | CompiledSubAgent] = field(default_factory=list)
    # Read-only filesystem routes: prefix -> backend or per-operation factory (see ``core/hooks.py``).
    backend_routes: dict[str, Any] = field(default_factory=dict)
    interrupt_handlers: list[InterruptHandler] = field(default_factory=list)
    event_filters: list[EventFilter] = field(default_factory=list)
    routers: list[APIRouter] = field(default_factory=list)
    credential_resolvers: dict[str, CredentialResolver] = field(default_factory=dict)
    # Owner -> a credential the plugins' configuration needs (checked against the chain at startup).
    credential_specs: dict[str, CredentialSpec] = field(default_factory=dict)
    lifespans: list[AbstractAsyncContextManager[None]] = field(default_factory=list)
    client_config: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def collect(cls, pm: pluggy.PluginManager, context: PluginContext) -> Extensions:
        hook = pm.hook
        return cls(
            tools=_flatten(hook.agent_tools(context=context)),
            middleware=_flatten(hook.agent_middleware(context=context)),
            subagents=_flatten(hook.agent_subagents(context=context)),
            backend_routes=_merge(hook.agent_backend_routes(context=context), "Backend route"),
            interrupt_handlers=_flatten(hook.agent_interrupt_handlers(context=context)),
            event_filters=_flatten(hook.run_event_filters(context=context)),
            routers=hook.app_router(context=context),
            credential_resolvers=_merge(hook.app_credential_resolvers(context=context), "Credential resolver"),
            credential_specs=_merge(hook.app_credential_specs(context=context), "Credential owner"),
            lifespans=hook.app_lifespan(context=context),
            client_config=_merge(hook.app_client_config(context=context), "Client config"),
        )

    @asynccontextmanager
    async def lifespan(self) -> AsyncGenerator[None]:
        """Enter every plugin lifespan in order; leave them in reverse."""
        async with AsyncExitStack() as stack:
            for lifespan in self.lifespans:
                await stack.enter_async_context(lifespan)
            yield
