"""The agent's graph. The user's agent definition (prompt, tools, skills, subagents, and an
optional ``graph.py``) lives in the top-level ``agent/`` package and is loaded by
``backend.loader``; plugins add to it through ``build_parts(..., extensions)``.

``build_graph`` assembles the host's side (``build_parts``: a ``core.graph.GraphParts``), calls
the profile's ``graph_factory(parts)`` (or ``deep_agent`` for a profile without ``graph.py``),
and checks the result (``check_graph``), all at startup."""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Callable
from functools import cache
from typing import Any, NamedTuple

import httpx
from deepagents import create_deep_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from pydantic import SecretStr

from core.graph import GraphParts
from core.storage import DocStore

from .config import Settings
from .extensions import Extensions
from .loader import (
    Profile,
    apply_main_approvals,
    compose_backend,
    load_profile,
    main_agent_tools,
    merge_permissions,
    merge_subagents,
    merge_tools,
    resolve_subagent_tools,
    route_permissions,
)
from .platform import telemetry
from .platform.credentials import CredentialMiddleware
from .platform.net import gateway_http_client
from .platform.resilience import ResilientChatOpenAI
from .platform.subagent_middleware import subagents_with_base
from .server.context import RunContext
from .server.interrupts import ApprovalEditMiddleware
from .server.replay_safety import ReplaySafetyMiddleware

logger = logging.getLogger(__name__)

AGENT_NAME = "assistant"

# AGENT_PROFILE selects one: a name here, or the path of any importable package in the agent/
# layout (e.g. AGENT_PROFILE=my_profiles.support), so a new profile needs no edit here. Loaded
# on first use, so a broken profile only breaks itself. "default" is agent/ at the repo root;
# "travel" is the example in examples/travel/.
PROFILES: dict[str, Callable[[], Profile]] = {
    "default": lambda: load_profile("agent"),
    "travel": lambda: load_profile("examples.travel"),
}


@cache
def get_profile(name: str) -> Profile:
    if name in PROFILES:
        return PROFILES[name]()
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):  # a parent package is missing, or the name is malformed
        spec = None
    if spec is None or spec.submodule_search_locations is None:
        raise ValueError(
            f"AGENT_PROFILE={name!r} is neither a profile name ({', '.join(sorted(PROFILES))}) "
            "nor an importable package (a directory with prompt.md, tools/, ...)"
        )
    return load_profile(name)


def gateway_model(name: str) -> str:
    """The LLM Gateway model for a LiteLLM model name (``LLM_MODEL``).

    ``datarobot/<provider>/<model>`` is the gateway's ``<provider>/<model>``. A name without the
    ``datarobot/`` prefix is taken as a gateway name as it is. The gateway answers 404 to the
    prefixed name, and ``build_model`` calls it with an OpenAI client, not LiteLLM, so nothing
    else removes it.
    """
    return name.removeprefix("datarobot/")


class LLMEndpoint(NamedTuple):
    base_url: str
    model: str
    gateway: bool = False  # the LLM Gateway, for the datarobot.llm_gateway span attribute


def llm_endpoint(settings: Settings) -> LLMEndpoint:
    """Where the agent's chat completions go, and the model name to send there.

    ``LLM_BASE_URL`` wins, then ``LLM_WORKLOAD_ID``, then the LLM Gateway. Only the gateway
    rewrites ``LLM_MODEL`` (``gateway_model``); a workload or custom URL gets it as it is, since
    the name is whatever that server expects. All three are called with the DataRobot API token.
    """
    if settings.llm_base_url:
        return LLMEndpoint(settings.llm_base_url.rstrip("/"), settings.llm_model)
    if settings.llm_workload_id:
        # The workload's OpenAI-compatible server, behind the DataRobot API like a NIM.
        url = f"{settings.datarobot_endpoint}/endpoints/workloads/{settings.llm_workload_id}/v1"
        return LLMEndpoint(url, settings.llm_model)
    return LLMEndpoint(f"{settings.datarobot_endpoint}/genai/llmgw", gateway_model(settings.llm_model), gateway=True)


def build_model(settings: Settings) -> ChatOpenAI:
    # Chat Completions (not the Responses API) against the LLM Gateway or an LLM workload.
    # Timeouts, SDK retries and the first-token watchdog: see docs/concepts/architecture.md, "Resilience".
    endpoint = llm_endpoint(settings)
    return ResilientChatOpenAI(
        model=endpoint.model,
        api_key=SecretStr(settings.datarobot_api_token),
        base_url=endpoint.base_url,
        use_responses_api=False,
        stream_usage=True,
        max_completion_tokens=settings.llm_max_tokens,  # the field max_tokens, by its alias
        http_async_client=gateway_http_client(),
        timeout=httpx.Timeout(settings.llm_timeout, read=settings.llm_stream_timeout),
        max_retries=settings.llm_max_retries,
        stream_chunk_timeout=settings.llm_stream_timeout,
        ttft_timeout=settings.llm_ttft_timeout or None,
        ttft_retries=settings.llm_ttft_retries,
        on_retry=telemetry.retry_recorder("llm"),
    )


def build_parts(
    settings: Settings, checkpointer: BaseCheckpointSaver[Any], extensions: Extensions, store: DocStore
) -> GraphParts:
    """What the host hands the profile's ``graph_factory``: the profile and the plugins merged,
    with the startup checks (names, approval floors, subagent-only tools) already done."""
    profile = get_profile(settings.agent_profile)
    model = build_model(settings)
    # Reviewer-edited tool args first, so everything outside HITL (credentials, plugins) sees
    # the call that runs; then the credential seam, so plugin middleware sees the
    # credential_required outcome. GenAI spans come from the runner's callbacks, not
    # middleware (backend.platform.tracing).
    base: list[AgentMiddleware[Any, Any]] = [ApprovalEditMiddleware(), CredentialMiddleware()]
    # Any context: the base middleware subclasses AgentMiddleware bare (context None), the graph's is RunContext.
    middleware: list[AgentMiddleware[Any, Any]] = [*base, *extensions.middleware, *profile.middleware]
    tools = merge_tools(profile.tools, extensions.tools)
    # Subagents get the base middleware too (CompiledSubAgents can't; see
    # backend.platform.subagent_middleware), so reviewer edits apply to their tool calls and
    # their tools can pause for credential_required. A spec's tools may name agent or plugin tools (str).
    # The profile's approval gates are a floor: a spec's own interrupt_on can't drop them.
    specs = apply_main_approvals(
        resolve_subagent_tools(merge_subagents(profile.subagents, extensions.subagents), tools),
        profile.interrupt_on,
    )
    tools = main_agent_tools(tools, specs, profile.subagent_only_tools)
    subagents = subagents_with_base(
        specs,
        base,
        model=model,
        main_middleware=middleware,
        skills=profile.skills,
    )
    # Plugin routes mount next to /skills/ (read-only); the main agent and every declarative
    # subagent share this backend. Route denials go first: the first matching rule wins.
    backend = compose_backend(profile.routes, extensions.backend_routes)
    permissions = merge_permissions(route_permissions(extensions.backend_routes), profile.permissions)
    return GraphParts(
        model=model,
        tools=tools,
        system_prompt=profile.instructions,
        # Replay safety (docs/concepts/replay-safety.md) after the plugins, so guardrails' tool stage
        # wraps it. The main agent's only: subagents_with_base above never sees it.
        middleware=[*base, *extensions.middleware, ReplaySafetyMiddleware(store), *profile.middleware],
        subagents=subagents,
        interrupt_on=profile.interrupt_on,
        # Skills are read from disk at /skills/ (read-only); other files stay in graph state.
        skills=profile.skills,
        backend=backend,
        permissions=permissions,
        # Tools and middleware read the caller and credentials from runtime.context.
        context_schema=RunContext,
        checkpointer=checkpointer,
        name=AGENT_NAME,
    )


def deep_agent(parts: GraphParts):
    """The graph for a profile without ``graph.py``: the same call as ``agent/graph.py``'s
    ``graph_factory`` (backend/ can't import agent/; a test keeps the two equal)."""
    return create_deep_agent(
        model=parts.model,
        tools=parts.tools,
        system_prompt=parts.system_prompt,
        middleware=parts.middleware,
        subagents=parts.subagents or None,
        interrupt_on=parts.interrupt_on,
        skills=parts.skills,
        backend=parts.backend,
        permissions=parts.permissions,
        context_schema=parts.context_schema,
        checkpointer=parts.checkpointer,
        name=parts.name,
    )


def check_graph(graph: object, parts: GraphParts, where: str) -> CompiledStateGraph[Any]:
    """Refuse at startup what the runner can't serve: anything but a compiled StateGraph, and a graph
    not compiled with ``parts.checkpointer`` (threads, approvals and resume wouldn't persist)."""
    if not isinstance(graph, CompiledStateGraph):
        raise ValueError(
            f"{where} graph_factory returned {type(graph).__name__}; it must return a compiled "
            "StateGraph: builder.compile(checkpointer=parts.checkpointer)"
        )
    if graph.checkpointer is None:
        raise ValueError(
            f"{where} graph_factory returned a graph compiled without a checkpointer; "
            "compile it with checkpointer=parts.checkpointer"
        )
    if graph.checkpointer is not parts.checkpointer:
        raise ValueError(
            f"{where} graph_factory returned a graph compiled with a different checkpointer "
            f"({type(graph.checkpointer).__name__}); use parts.checkpointer, the Memory Service "
            "saver the runner reads and writes"
        )
    return graph


def build_graph(
    settings: Settings, checkpointer: BaseCheckpointSaver[Any], extensions: Extensions, store: DocStore
) -> CompiledStateGraph[Any]:
    """The compiled graph the server runs: the profile's ``graph_factory(parts)``, checked."""
    profile = get_profile(settings.agent_profile)
    parts = build_parts(settings, checkpointer, extensions, store)
    if profile.graph_factory is None:
        return check_graph(deep_agent(parts), parts, f"AGENT_PROFILE={settings.agent_profile!r} (default)")
    # A custom graph applies only the parts it uses, and nothing else can tell which: say what it
    # was handed, so an operator can see the gates and middleware it has to apply itself.
    logger.info(
        "AGENT_PROFILE=%r: graph.py graph_factory builds the graph. It was handed approval gates "
        "for [%s] and middleware [%s]; a custom graph applies only what it uses.",
        settings.agent_profile,
        ", ".join(sorted(parts.interrupt_on or {})),
        ", ".join(type(m).__name__ for m in parts.middleware),
    )
    return check_graph(profile.graph_factory(parts), parts, f"AGENT_PROFILE={settings.agent_profile!r}: graph.py")
