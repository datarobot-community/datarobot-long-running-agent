"""The agent version a run is stamped with (RES-9, POL-5; see docs/concepts/runs.md).

A sha256 over what defines the agent's behaviour: the system prompt, every tool the model
can call (name, description, argument schema), every subagent spec, the approval policy
(``interrupt_on``), ``LLM_MODEL``, the plugin names, and the graph (``graph_version``: the
profile's ``graph.py``, or the host's default deep agent). Nothing else: endpoints, tokens,
timeouts and other env vars are left out, so an unrelated config change flags no run.
Not covered: tool code behind an unchanged schema, skill files, plugin settings, and code a
``graph.py`` imports from other modules.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel


def agent_version(
    *,
    instructions: str,
    tools: Iterable[BaseTool],
    subagents: Iterable[Mapping[str, Any]],
    interrupt_on: Mapping[str, Any] | None,
    model: str,
    plugins: Iterable[str],
    graph: str,
) -> str:
    definition = {
        "instructions": instructions,
        "tools": sorted((_canon(convert_to_openai_tool(t)) for t in tools), key=lambda t: t["function"]["name"]),
        "subagents": sorted((_canon(dict(s)) for s in subagents), key=lambda s: s["name"]),
        "interrupt_on": _canon(dict(interrupt_on or {})),
        "model": model,
        "plugins": sorted(plugins),
        "graph": graph,
    }
    blob = json.dumps(definition, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def graph_version(graph_factory: Callable[..., Any] | None) -> str:
    """What builds the graph: ``"default"`` (the host's ``deep_agent``) for a profile without
    ``graph.py``, otherwise the factory's name and a hash of its module's source, so editing or
    replacing ``graph.py`` changes the version (a paused run's checkpoint may not fit the new graph)."""
    if graph_factory is None:
        return "default"
    name = str(_canon(graph_factory))
    try:
        source = inspect.getsource(sys.modules[graph_factory.__module__])
    except (KeyError, OSError, TypeError):  # no module, or no source on disk: the name alone
        return name
    return f"{name}:{hashlib.sha256(source.encode()).hexdigest()[:16]}"


def _canon(value: Any) -> Any:
    """``value`` as JSON that is the same in every process: objects by their name or type,
    never by ``repr`` (which carries memory addresses)."""
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Mapping):
        return {str(k): _canon(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        items = [_canon(v) for v in value]
        return sorted(items, key=json.dumps) if isinstance(value, set | frozenset) else items
    if isinstance(value, BaseTool):
        return value.name
    if isinstance(value, type) and issubclass(value, BaseModel):
        return value.model_json_schema()
    if isinstance(value, BaseModel):
        return _canon(value.model_dump(mode="json"))
    if callable(value) and hasattr(value, "__qualname__"):
        return f"{getattr(value, '__module__', '')}.{value.__qualname__}"
    return f"{type(value).__module__}.{type(value).__qualname__}"
