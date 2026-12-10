"""The run_limits section and the plugin's defaults; the reducer."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.hooks import PluginContext
from plugins.run_limits import Limits, RunLimitsPlugin
from plugins.run_limits.middleware import merge, reached, stopped_reply
from tests.conftest import fake_settings


def test_no_section_uses_the_defaults():
    assert (
        fake_settings([RunLimitsPlugin()]).run_limits
        == Limits()
        == Limits(
            tokens=1_000_000,
            model_calls=150,
            tool_calls=300,
            minutes=30,
            parallel_subagents=5,
            interrupts=10,
        )
    )


def test_overrides_keep_the_other_defaults():
    assert Limits.model_validate({"tokens": 500000, "minutes": 2.5}) == Limits(tokens=500_000, minutes=2.5)


@pytest.mark.parametrize(
    "section, message",
    [
        ({"budget": 5}, "budget"),
        ({"tokens": "lots"}, "tokens"),
        ({"tokens": 1.5}, "tokens"),
        ({"minutes": "soon"}, "minutes"),
        ({"model_calls": 0}, "model_calls"),
    ],
)
def test_a_bad_value_fails_at_startup(section, message):
    with pytest.raises(ValidationError, match=message):
        fake_settings([RunLimitsPlugin()], run_limits=section)


def test_the_plugin_contributes_one_middleware():
    plugin = RunLimitsPlugin()
    context = PluginContext(settings=fake_settings([plugin], run_limits={"tool_calls": 7}), memory=None)
    (middleware,) = plugin.agent_middleware(context=context)
    assert middleware.limits == Limits(tool_calls=7)


def test_the_reducer_adds_deltas_and_a_new_run_replaces():
    start = merge(None, {"run": "a"})
    assert start == {"run": "a", "tokens": 0, "model_calls": 0, "tool_calls": 0, "active_s": 0, "interrupts": 0}
    one = merge(start, {"model_calls": 1, "tokens": 8})
    both = merge(one, {"model_calls": 1, "tool_calls": 2, "active_s": 1.5})  # two deltas in one step
    assert both == {"run": "a", "tokens": 8, "model_calls": 2, "tool_calls": 2, "active_s": 1.5, "interrupts": 0}
    assert merge(both, None) == both
    new_run = merge(both, {"run": "b"})
    assert new_run is not None and new_run["model_calls"] == 0


def test_reached_names_the_first_ceiling_hit():
    limits = Limits(tokens=10, model_calls=2, tool_calls=3, minutes=1)
    assert reached(limits, {"tokens": 9, "model_calls": 1, "tool_calls": 2, "active_s": 59}) is None
    assert reached(limits, {"model_calls": 2}) == ("model_calls", 2, 2)
    assert reached(limits, {"active_s": 90}) == ("minutes", 1.5, 1)
    assert reached(Limits(interrupts=2), {"interrupts": 2}) == ("interrupts", 2, 2)
    reply = stopped_reply("tool_calls", 300, 300)
    assert reply.content == "Stopped: this run reached its tool-call limit (300). Say *continue* to carry on."
    assert reply.response_metadata["run_limits"] == {"limit": "tool_calls", "used": 300, "max": 300}
