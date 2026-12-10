"""Plugin hooks: the specs a plugin may implement, and the ``PluginContext`` every hook gets.

A plugin is any object with ``@hookimpl`` methods named after the specs below; no base class.
A plugin with a ``workflow.yaml`` section names its model (a ``core.config.Section``) in a
``config_model`` class attribute.
``pluggy`` checks them against the specs at startup. An implementation may take any subset of a
spec's arguments; all hooks are optional. Per-run values reach tools as ``runtime.context``.
"""

from __future__ import annotations

import enum
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar

import pluggy

if TYPE_CHECKING:
    from ag_ui.core import BaseEvent, RunAgentInput
    from deepagents import CompiledSubAgent, SubAgent
    from deepagents.backends.protocol import BackendProtocol
    from fastapi import APIRouter
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.tools import BaseTool
    from langgraph.runtime import Runtime

    from .credentials import Caller, CredentialResolver, CredentialSpec
    from .storage import DocStore

PROJECT = "agent_app"

hookspec = pluggy.HookspecMarker(PROJECT)
hookimpl = pluggy.HookimplMarker(PROJECT)

T = TypeVar("T")


class _Unset(enum.Enum):
    """Sentinel type for ``Late``: ``None`` can be a valid value, so it can't mark "not set"."""

    UNSET = enum.auto()


class Late(Generic[T]):
    """A value set once, after the object holding it was built (see ``PluginContext.runner``)."""

    def __init__(self, what: str = "value") -> None:
        self.what = what
        self._value: T | Literal[_Unset.UNSET] = _Unset.UNSET

    def set(self, value: T) -> None:
        if self._value is not _Unset.UNSET:
            raise RuntimeError(f"{self.what} is already set")
        self._value = value

    def get(self) -> T:
        if self._value is _Unset.UNSET:
            raise RuntimeError(f"{self.what} is not available until build_services has built it")
        return self._value


@dataclass(frozen=True)
class PluginContext:
    """What the app hands every hook: configuration and shared services.

    ``store`` keeps a plugin's own data as namespaced JSON documents per user or app-wide.
    ``runner`` serves other transports over the shared run function. It is built after the hooks
    run: read it at request or run time. The app sets every field; unit tests set only what the
    code under test reads.
    """

    # Every setting (``backend.config.Settings``), with a field per loaded plugin's section: a
    # plugin reads its own as ``context.settings.<plugin name>``.
    settings: Any = field(compare=False)  # a Pydantic model with lists: not hashable
    memory: Any
    store: DocStore | None = None
    # The agent's name, e.g. for an A2A agent card.
    agent_name: str = ""
    # The caller of the in-flight request. Only valid inside a request.
    caller: Callable[[], Caller] | None = None
    # The app's OpenTelemetry instruments (``backend/platform/telemetry.py``).
    telemetry: Any = None
    # Wraps an httpx transport in one that retries with backoff (``backend/platform/resilience.py``).
    retry_transport: Any = None
    # ``FilesystemBackend`` that refuses every write, for read-only agent filesystem routes.
    read_only_backend: type[BackendProtocol] | None = None
    late_runner: Late[Any] = field(default_factory=lambda: Late("PluginContext.runner"), repr=False, compare=False)

    @property
    def runner(self) -> Any:
        return self.late_runner.get()


# ── runner layer ──
# Gets the request and the graph's events; yields the events the client gets.
EventFilter = Callable[["RunAgentInput", "AsyncIterator[BaseEvent]"], "AsyncIterator[BaseEvent]"]


@hookspec
def run_event_filters(context: PluginContext) -> list[EventFilter]:
    """Wrap every run's AG-UI event stream, on the way to the client; the first plugin's filter
    is outermost. A filter changes what the client sees, never the graph's state."""


# ── graph layer ──
@hookspec
def agent_tools(context: PluginContext) -> list[BaseTool]:
    """Tools added to the agent."""


@hookspec
def agent_middleware(context: PluginContext) -> list[AgentMiddleware]:
    """Middleware can also carry tools, state and model/tool-call hooks."""


@hookspec
def agent_subagents(context: PluginContext) -> list[SubAgent | CompiledSubAgent]:
    """Subagents the agent can delegate to. A spec's ``tools`` may name tools (str); an unknown
    name fails at startup. Omitting ``tools`` gives the subagent every main-agent tool."""


@hookspec
def agent_backend_routes(
    context: PluginContext,
) -> dict[str, BackendProtocol | Callable[[Runtime | None], BackendProtocol | None]]:
    """Read-only filesystem routes (``"/<name>/"``) next to ``/skills/`` for the main agent and
    declarative subagents. A callable is resolved on every file operation with the run's
    ``Runtime``, so a route can be scoped per caller: keep it cheap, and return ``None`` (an
    empty route) when it gets ``None``. A prefix that is malformed, taken or overlapping a
    reserved one raises at startup."""


@hookspec
def agent_interrupt_handlers(context: PluginContext) -> list[Any]:
    """Only for interrupts that don't map one-to-one onto AG-UI (see ``backend/server/interrupts.py``)."""


# ── host layer ──
@hookspec
def app_router(context: PluginContext) -> APIRouter | None:
    """Routes mounted on the app, under ``/api/<plugin name>/`` unless a protocol fixes the path
    (``/a2a/``)."""


@hookspec
def app_credential_resolvers(context: PluginContext) -> dict[str, CredentialResolver]:
    """Credential resolvers by name. They join the chain at their place in
    ``credentials.resolvers`` (workflow.yaml), or after the built-ins when not listed there."""


@hookspec
def app_credential_specs(context: PluginContext) -> dict[str, CredentialSpec]:
    """Credentials the plugin's configuration needs that no tool declares, by owner (e.g.
    ``"A2A agent 'hr'"``). At startup a resolver must be able to serve each, or the app fails
    naming the owner. Leave out credentials the plugin can work without."""


@hookspec
def app_lifespan(context: PluginContext) -> AbstractAsyncContextManager[None] | None:
    """Work to run while the app is up, as an ``asynccontextmanager``. Entered in plugin order,
    exited in reverse."""


@hookspec
def app_client_config(context: PluginContext) -> dict[str, dict[str, Any]]:
    """``{plugin name: values}`` exposed to the browser under ``window.__APP_CONFIG__.plugins``."""


@hookspec
def app_preflight(context: PluginContext) -> str | None:
    """Why this plugin can't run, naming the fix, or ``None`` when it can or is off. A plain ``def``:
    runs at startup before every other hook and may call a service. A plugin that answers a reason,
    or whose check raises or answers anything else, is unregistered and the app starts without it."""


@hookspec
def app_off_reason(context: PluginContext) -> dict[str, str]:
    """``{plugin name: what stopped it at startup}`` (Mem0's failed space or ping), or ``{}``
    while it is on.
    Asked when the plugins are collected, and again for the startup lines once their lifespans have
    started (or one has raised): a plugin named only the second time logs as failed."""
