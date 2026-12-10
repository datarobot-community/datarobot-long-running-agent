"""Run limits plugin: per-run ceilings, so a run that goes wrong stops itself (BUD-3, BUD-4).

The ``run_limits`` section of workflow.yaml overrides some of the defaults below (``tokens:
500000``); the rest keep theirs. An unknown key or a value that isn't positive fails at startup.

The counters live in checkpointed graph state, so a run resumed after an approval continues
with what it has left. A run that reaches a ceiling ends with an ordinary assistant reply that
says which one; the human's "continue" is a new run with a fresh budget. The mechanics are in
``middleware``; its ``README.md`` says what is counted and what stays with the platform.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import PositiveFloat, PositiveInt

from core.config import Section
from core.hooks import PluginContext, hookimpl

if TYPE_CHECKING:
    from langchain.agents.middleware import AgentMiddleware


class Limits(Section):
    """The ``run_limits`` section."""

    tokens: PositiveInt = 1_000_000  # usage_metadata.total_tokens of every model response
    model_calls: PositiveInt = 150
    tool_calls: PositiveInt = 300  # tool calls the model asked for
    minutes: PositiveFloat = 30  # active wall-clock: time parked for a human doesn't count
    parallel_subagents: PositiveInt = 5  # task calls run from one model turn; the rest are refused
    interrupts: PositiveInt = 10  # pauses for a human; the run stops at its next model call after the last


class RunLimitsPlugin:
    name = "run_limits"
    config_model = Limits

    @hookimpl
    def agent_middleware(self, context: PluginContext) -> list[AgentMiddleware]:
        from .middleware import RunLimitsMiddleware

        return [RunLimitsMiddleware(context.settings.run_limits, getattr(context.telemetry, "runs_stopped", None))]


def plugin() -> RunLimitsPlugin:
    """The plugin object ``PLUGINS=run_limits`` loads (``backend.extensions.load_plugins``)."""
    return RunLimitsPlugin()
