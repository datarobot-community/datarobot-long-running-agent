"""Composition root: builds the services, the agent and the FastAPI app, and wires plugins in.

Everything is constructed here, in one place and in order, instead of as module globals, so
plugins and tests get the same objects the routes use. ``backend/main.py`` loads the
plugins ``PLUGINS`` names (``extensions.load_plugins``); this module is the mechanics.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import threading
from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from functools import partial
from types import FrameType
from typing import cast

from fastapi import FastAPI
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from core.storage import CheckpointStore, ThreadStore

from ..config import Settings
from ..extensions import (
    Extensions,
    PluginContext,
    create_plugin_manager,
    off_reasons,
    plugin_name,
    preflight,
)
from ..graph import AGENT_NAME, build_graph, get_profile, llm_endpoint
from ..loader import ReadOnlyFilesystemBackend, merge_subagents
from ..platform import capture, telemetry, tracing
from ..platform.audience import AudienceCheck
from ..platform.checkpointer import MemoryCheckpointStore
from ..platform.credentials import build_default_chain, credential_spec
from ..platform.credentials.platform_oauth import oauth_component
from ..platform.doc_store import MemoryDocStore
from ..platform.identity import IdentityMiddleware, current_caller
from ..platform.memory import MemoryContext
from ..platform.resilience import RetryTransport
from ..platform.threads import MemoryThreadStore
from .agui import AgentAdapter
from .commands import commands_config
from .interrupts import ToolApprovalHandler, approval_args_schemas
from .routes import (
    agui_router,
    completions_router,
    debug_router,
    meta_router,
    mount_spa,
    settings_router,
    threads_router,
)
from .run_version import agent_version, graph_version
from .runs import AgentRunner

logger = logging.getLogger(__name__)


@dataclass
class Services:
    settings: Settings
    memory: MemoryContext
    store: MemoryDocStore
    threads: ThreadStore
    checkpointer: CheckpointStore
    extensions: Extensions
    runner: AgentRunner
    log_plugin_states: Callable[[bool], None]


class StreamingHeadersMiddleware:
    """Ask intermediate proxies not to buffer SSE responses."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                if any(k.lower() == b"content-type" and v.startswith(b"text/event-stream") for k, v in headers):
                    headers += [(b"x-accel-buffering", b"no"), (b"cache-control", b"no-cache")]
                    message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_wrapper if scope["type"] == "http" else send)


def _on_exit_signal(shutdown: Callable[[], None]) -> Callable[[], None]:
    """Call ``shutdown`` on the event loop when SIGTERM or SIGINT arrives, then let the
    server's own handler run. Returns the undo.

    The server runs the lifespan's exit only after every open request has ended, and a
    stream attached to a run never ends by itself. Without this, a pod with an attached
    client is killed at the end of its grace period with its runs still marked ``running``.
    """
    if threading.current_thread() is not threading.main_thread():
        return lambda: None
    loop = asyncio.get_running_loop()
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    if not all(callable(handler) for handler in previous.values()):
        return lambda: None  # no server installed handlers (tests): nothing to run ahead of

    def handle(sig: int, frame: FrameType | None) -> None:
        loop.call_soon_threadsafe(shutdown)
        cast("Callable[[int, FrameType | None], None]", previous[signal.Signals(sig)])(sig, frame)

    def undo() -> None:
        for sig, handler in previous.items():
            signal.signal(sig, handler)

    for sig in previous:
        signal.signal(sig, handle)
    return undo


def build_services(settings: Settings, plugins: Sequence[object] = ()) -> Services:
    """``settings`` must carry the sections of ``plugins`` (``backend.config.load_settings``)."""
    if settings.run_version_mismatch not in ("flag", "refuse"):
        raise ValueError(f"RUN_VERSION_MISMATCH={settings.run_version_mismatch!r}: use flag or refuse")
    if settings.storage != "memory":
        raise ValueError(f"STORAGE={settings.storage!r}: the only storage is memory")
    memory = MemoryContext(settings)
    store = MemoryDocStore(memory)
    threads = MemoryThreadStore(memory)
    checkpointer = MemoryCheckpointStore(memory, cached_threads=settings.cached_threads)

    # Plugin clients and platform OAuth count their retries in agent.retries (a call's own on_retry wins).
    retry_transport = partial(RetryTransport, on_retry=telemetry.retry_recorder("http"))
    plugin_context = PluginContext(
        settings=settings,
        memory=memory,
        store=store,
        agent_name=AGENT_NAME,
        caller=current_caller,
        telemetry=telemetry,
        retry_transport=retry_transport,
        read_only_backend=ReadOnlyFilesystemBackend,
    )
    pm = create_plugin_manager(plugins)
    failed = preflight(pm, plugin_context)
    extensions = Extensions.collect(pm, plugin_context)
    off = off_reasons(pm, plugin_context)

    def log_plugin_states(started: bool) -> None:
        # Off now but on at collect: it stopped while starting (Mem0's failed startup).
        failures = failed | off_reasons(pm, plugin_context)
        for name in map(plugin_name, plugins):
            if name in off:
                logger.info("Plugin %s: off (%s)", name, off[name])
            elif name in failures:
                suffix = "; the app starts without it" if started else ""
                logger.warning("Plugin %s: failed (%s)%s", name, failures[name], suffix)
            else:
                logger.info("Plugin %s: %s", name, "on" if started else "not started")

    graph = build_graph(settings, checkpointer, extensions, store)
    adapter = AgentAdapter(
        name=AGENT_NAME,
        graph=graph,
        # The graph's bound config (a custom graph.py's recursion_limit) wins over the adapter's default.
        config=graph.config,
        # Tool approval is core; plugin handlers come after it. The profile's args_schemas are
        # shown on approval cards and checked against edits (LangChain doesn't forward them).
        interrupt_handlers=[
            ToolApprovalHandler(approval_args_schemas(get_profile(settings.agent_profile).interrupt_on)),
            *extensions.interrupt_handlers,
        ],
        # Interrupts end the run with RUN_FINISHED(outcome=interrupt) and are answered with
        # RunAgentInput.resume[] (the AG-UI standard, which assistant-ui speaks), not the
        # legacy on_interrupt CUSTOM event + forwardedProps.command.resume.
        enable_legacy_on_interrupt_event=False,
        emit_interrupt_outcome=True,
        emit_raw_events=False,
        # Subagent runs stream as SUBAGENT_* lifecycle events plus subagent_run_id-tagged
        # events (ag-ui-langgraph rejects an unknown value here, at startup).
        subagent_visibility=settings.subagent_visibility,
    )
    credentials = build_default_chain(
        settings.credentials.resolvers,
        header_providers=settings.credentials.header_providers,
        external_provider=settings.external_token_provider,
        oauth_providers=settings.oauth.ids,
        strict=settings.strict_identity,
        datarobot_endpoint=settings.oauth_endpoint or settings.datarobot_endpoint,
        datarobot_api_token=settings.datarobot_api_token,
        store=store,
        session_secret_key=settings.session_secret_key,
        session_secret_key_previous=settings.session_secret_key_previous,
        cache_seconds=settings.credentials.cache_seconds,
        extra=extensions.credential_resolvers,
        oauth_factory=partial(oauth_component, retry_transport=retry_transport),
    )
    # IDN-17: a credential configured nowhere fails here, not at the first call.
    profile = get_profile(settings.agent_profile)
    tools = [*profile.tools, *extensions.tools]
    credentials.check(
        {
            **{f"tool {t.name!r}": spec for t in tools if (spec := credential_spec(t)) is not None},
            **extensions.credential_specs,
        }
    )
    # RES-9, POL-5: every run is stamped with this; see backend.server.run_version for what it covers.
    endpoint = llm_endpoint(settings)
    model = endpoint.model
    version = agent_version(
        instructions=profile.instructions,
        tools=tools,
        subagents=merge_subagents(profile.subagents, extensions.subagents),
        interrupt_on=profile.interrupt_on,
        model=model,
        plugins=[plugin_name(p) for p in plugins],
        graph=graph_version(profile.graph_factory),
    )
    runner = AgentRunner(
        adapter,
        threads,
        checkpointer,
        credentials,
        agent_name=AGENT_NAME,
        provider=tracing.provider_name(model),
        llm_gateway=endpoint.gateway,
        version=version,
        refuse_version_mismatch=settings.run_version_mismatch == "refuse",
        capture_content=settings.otel_capture_message_content,
        event_filters=extensions.event_filters,
    )
    plugin_context.late_runner.set(runner)  # plugins read context.runner at request time
    return Services(settings, memory, store, threads, checkpointer, extensions, runner, log_plugin_states)


def create_app(settings: Settings, plugins: Sequence[object] = ()) -> FastAPI:
    """``settings`` must carry the sections of ``plugins`` (``backend.config.load_settings``)."""
    telemetry.configure(settings)
    capture.install(settings)  # dev only: tensile envelopes for Build Studio, on the providers above
    services = build_services(settings, plugins)
    ext = services.extensions

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        space = await services.memory.space()
        logger.info(
            "Memory space %s; URL prefix %r; LLM %s at %s; profile %s; agent version %s",
            space.id,
            settings.root_path,
            llm_endpoint(settings).model,
            llm_endpoint(settings).base_url,
            settings.agent_profile,
            services.runner.version,
        )
        async with AsyncExitStack() as stack:
            # First in, so last out: what closing the others logs or traces is still exported.
            stack.callback(telemetry.shutdown)
            stack.push_async_callback(services.memory.aclose)
            stack.push_async_callback(services.runner.credentials.aclose)
            started = False
            try:
                await stack.enter_async_context(ext.lifespan())
                started = True
            finally:
                services.log_plugin_states(started)
            stack.push_async_callback(services.runner.live.aclose)  # before storage closes
            stack.callback(_on_exit_signal(services.runner.live.shutdown))
            yield

    app = FastAPI(title="Long-Running Agent", lifespan=lifespan, telemetry=telemetry.FASTAPI_TELEMETRY)
    app.state.services = services
    if settings.otel_metrics_enabled:
        telemetry.instrument_app(app)
    app.add_middleware(StreamingHeadersMiddleware)
    app.add_middleware(IdentityMiddleware, strict=settings.strict_identity)
    if settings.xaa and settings.xaa.claim_validation and settings.xaa.token_audience:  # XAAConfig checks both
        app.add_middleware(AudienceCheck, audience=settings.xaa.token_audience)

    app.include_router(meta_router())
    if settings.memory_call_counts:
        logger.warning("MEMORY_CALL_COUNTS is on: /api/debug/memory-calls is served without auth")
        app.include_router(debug_router(services.memory))
    app.include_router(threads_router(services.threads, services.runner))
    app.include_router(settings_router(services.store))
    app.include_router(agui_router(services.runner))
    app.include_router(completions_router(services.runner))
    for router in ext.routers:
        app.include_router(router)
    commands = commands_config(get_profile(settings.agent_profile).skill_commands, settings.slash_builtins)
    mount_spa(app, settings, ext.client_config, commands)
    return app
