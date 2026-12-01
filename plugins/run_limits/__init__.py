"""Run limits plugin: per-run ceilings, so a run that goes wrong stops itself (BUD-3, BUD-4).

The defaults below apply unless ``RUN_LIMITS`` overrides some of them: ``tokens=500000,minutes=20``
(the rest keep their defaults). An unknown key or a bad value fails at startup.

The counters live in checkpointed graph state, so a run resumed after an approval continues
with what it has left. A run that reaches a ceiling ends with an ordinary assistant reply that
says which one; the human's "continue" is a new run with a fresh budget. The mechanics are in
``middleware``; its ``README.md`` says what is counted and what stays with the platform.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any

from core.hooks import PluginContext, hookimpl

if TYPE_CHECKING:
    from langchain.agents.middleware import AgentMiddleware

ENV = "RUN_LIMITS"


@dataclass(frozen=True)
class Limits:
    tokens: int = 1_000_000  # usage_metadata.total_tokens of every model response
    model_calls: int = 150
    tool_calls: int = 300  # tool calls the model asked for
    minutes: float = 30  # active wall-clock: time parked for a human doesn't count
    parallel_subagents: int = 5  # task calls run from one model turn; the rest are refused
    interrupts: int = 10  # pauses for a human; the run stops at its next model call after the last


def parse(raw: str | None) -> Limits:
    """``RUN_LIMITS`` as ``Limits``: the defaults with its overrides."""
    text = (raw or "").strip()
    if not text:
        return Limits()
    kinds = {f.name: f.type for f in fields(Limits)}
    overrides: dict[str, Any] = {}  # int or float, per the field
    for item in text.split(","):
        key, sep, value = (part.strip() for part in item.partition("="))
        if not sep or key not in kinds:
            raise ValueError(f"{ENV}: unknown entry {item.strip()!r} (keys: {', '.join(kinds)})")
        try:
            number = int(value) if kinds[key] == "int" else float(value)
        except ValueError:
            raise ValueError(
                f"{ENV}: {key} must be {'an integer' if kinds[key] == 'int' else 'a number'}, got {value!r}"
            ) from None
        if number <= 0:
            raise ValueError(f"{ENV}: {key} must be positive, got {value!r}")
        overrides[key] = number
    return replace(Limits(), **overrides)


class RunLimitsPlugin:
    name = "run_limits"

    def __init__(self, limits: Limits | None = None) -> None:
        self.limits = limits or parse(os.getenv(ENV))

    @hookimpl
    def agent_middleware(self, context: PluginContext) -> list[AgentMiddleware]:
        from .middleware import RunLimitsMiddleware

        return [RunLimitsMiddleware(self.limits, getattr(context.telemetry, "runs_stopped", None))]


def plugin() -> RunLimitsPlugin:
    """The plugin object ``PLUGINS=run_limits`` loads (``backend.extensions.load_plugins``)."""
    return RunLimitsPlugin()
