"""The graph contract: what the host hands the agent's ``graph_factory(parts)``, and what it gets back.

A profile (``agent/`` by default) may define ``graph.py`` with ``graph_factory(parts)``. The host
builds a ``GraphParts`` at startup, calls the factory once, and checks the result before the
server listens:

- it must be a compiled ``StateGraph`` (``builder.compile(...)``, or ``create_deep_agent``);
- it must be compiled with ``parts.checkpointer``, the Memory Service saver the runner reads and
  writes. Without it, threads, approvals and resume don't persist.

Anything else fails at startup with a message naming the profile. The template's factory
(``agent/graph.py``) passes every part to ``create_deep_agent``. A custom graph may use only the
parts it wants (usually ``model``, ``tools`` and ``checkpointer``). It then gives up what lives in
the other parts: plugin middleware (guardrails, credentials, reviewer edits), approval gates,
skills, subagents and the read-only routes. The runner still traces its runs, resumes its
interrupts and passes ``RunContext`` as ``runtime.context``. See docs/guides/customizing.md, "The graph".
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from deepagents import FilesystemPermission
    from deepagents.backends.protocol import BackendProtocol
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.language_models import BaseChatModel
    from langchain_core.tools import BaseTool
    from langgraph.checkpoint.base import BaseCheckpointSaver


@dataclass(frozen=True)
class GraphParts:
    """The pieces the host has assembled from the profile and the plugins, ready to use.

    The host has already merged the agent's own pieces (``prompt.md``, ``tools/``, ``skills/``,
    ``subagents/``) with the plugins' and run the startup checks on them (duplicate names,
    approval floors, subagent-only tools), so the template's factory is one call.
    """

    model: BaseChatModel
    """The chat model (the LLM Gateway, with timeouts and retries)."""
    tools: list[BaseTool]
    """The main agent's tools: the profile's, then the plugins', less the subagent-only ones."""
    system_prompt: str
    """The profile's ``prompt.md``."""
    middleware: list[AgentMiddleware]
    """In order: the host's (reviewer edits, credentials), the plugins', the profile's skills middleware."""
    subagents: list[Any]
    """The profile's and the plugins' subagents, with their tools resolved, the main agent's
    approval gates applied and the host's middleware attached. Empty when there are none."""
    interrupt_on: dict[str, Any] | None
    """The main agent's approval gates, from the profile's ``INTERRUPT_ON``."""
    skills: list[str] | None
    """The skills sources for ``create_deep_agent`` (``["/skills/"]``), or None without skills."""
    backend: BackendProtocol | None
    """The filesystem: ``/skills/`` and the plugins' read-only routes, or None (deepagents' default)."""
    permissions: list[FilesystemPermission] | None
    """Filesystem rules that refuse writes to the read-only routes, or None."""
    context_schema: type[Any]
    """The per-run context type (``RunContext``) tools and middleware read as ``runtime.context``."""
    checkpointer: BaseCheckpointSaver[Any]
    """The Memory Service saver. The graph must be compiled with this exact object."""
    name: str
    """The agent's name, used in traces."""


GraphFactory = Callable[[GraphParts], Any]
"""``graph_factory(parts)``: returns a ``StateGraph`` compiled with ``parts.checkpointer``."""
