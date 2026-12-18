"""The guardrails plugin's pieces: the shipped guards, the dome adapter (verdicts, timeouts),
the middleware hooks with a scripted moderator, and the plugin glue (inert, disabled, built
once, startup warm-up). Run-level behavior is in ``test_guardrails_run.py``."""

from __future__ import annotations

import ast
import asyncio
import http.client
import json
import logging
import os
import socket
import ssl
import subprocess
import sys
import urllib.error

import pytest
import yaml
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from backend import graph
from backend.extensions import Extensions, PluginContext, create_plugin_manager, hookimpl
from backend.platform.checkpointer import MemoryCheckpointStore
from backend.platform.memory import MemoryContext
from plugins.guardrails import GuardrailsPlugin
from plugins.guardrails import moderation as moderation_module
from plugins.guardrails.middleware import (
    TOOL_UNCHECKED,
    TOOL_WITHHELD,
    UNAVAILABLE_REPLY,
    UNCHECKED_ANSWER,
    GuardrailsMiddleware,
)
from plugins.guardrails.moderation import BLOCKED_PROMPT, MARKER, UNCHECKED_PROMPT, Verdict, _verdict, load_config
from tests.backend.test_loader import CONFIG, build, call, scripted
from tests.backend.test_plugin_host import GUARDRAILS_LIBRARIES, PLUGIN_ENV, PLUGINS_DIR, REPO
from tests.conftest import fake_settings
from tests.fakes.guardrails import FakeModerator, config, moderator, token_guard

GUARDRAILS_DIR = PLUGINS_DIR / "guardrails"


@pytest.fixture(autouse=True)
def no_plugin_env(monkeypatch):
    for name in PLUGIN_ENV:
        monkeypatch.delenv(name, raising=False)


# The guardrails section workflow.yaml ships.
SHIPPED = yaml.safe_load((REPO / "workflow.yaml").read_text())["guardrails"]


def context(guardrails: dict | None = None, **overrides) -> PluginContext:
    """A context whose workflow.yaml has ``guardrails`` as its section (default: the shipped one)."""
    section = SHIPPED if guardrails is None else guardrails
    return PluginContext(settings=fake_settings([GuardrailsPlugin()], guardrails=section, **overrides), memory=None)


# ── shipped guards (workflow.yaml) ──


def test_shipped_default_config_validates():
    from datarobot_dome.schema.guards import OOTBGuardSchema

    cfg = load_config(SHIPPED["moderation"])
    guards = set()
    for t in cfg.targets:
        for g in t.guards:
            assert isinstance(g, OOTBGuardSchema) and g.intervention is not None, g
            guards.add((g.stage, g.ootb_type, g.intervention.action))
    assert guards == {("prompt", "token_count", "block"), ("response", "token_count", "report")}
    assert cfg.timeout_action == "score" and cfg.timeout_sec == 10


def test_shipped_default_config_builds_offline(offline_dome):
    from datarobot_dome.api import ModerationPipeline
    from datarobot_dome.pipeline.llm_pipeline import LLMPipeline

    from plugins.guardrails.moderation import Moderator

    cfg = load_config(SHIPPED["moderation"])
    m = Moderator(
        ModerationPipeline(LLMPipeline.from_config(cfg, endpoint="https://example.invalid", api_token="t")), cfg
    )
    assert m.guards("prompt") == ["Prompt Token Limit"] and m.guards("response") == ["Response Token Limit"]
    assert asyncio.run(m.prompt("word " * 4001)).action == "block"
    assert asyncio.run(m.prompt("word " * 10)).action == "pass"
    assert not m.holds_response  # the response guard only reports: answers stream live


# ── the adapter ──


async def test_prompt_block_and_pass(offline_dome):
    m = moderator(config(token_guard("prompt", message="Too long.")))
    blocked = await m.prompt("one two three four")
    assert (blocked.action, blocked.text) == ("block", "Too long.")
    assert blocked.metrics["Prompts_token_count"] == 4 and isinstance(blocked.metrics["Prompts_token_count"], int)
    assert (await m.prompt("one two")).action == "pass"


async def test_response_report_passes_and_logs_metrics(offline_dome, caplog):
    caplog.set_level(logging.INFO, logger="plugins.guardrails.moderation")
    m = moderator(config(token_guard("response", "report", 2)))
    verdict = await m.response("a b c d e", prompt="hi")
    assert verdict == Verdict("pass", None, verdict.metrics)
    assert verdict.metrics["Responses_token_count"] == 5
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("guardrails response")]
    assert "pass in" in line and "'Responses_token_count': 5" in line and "a b c" not in line


def test_verdict_mapping_block_wins_over_replace():
    from datarobot_dome.api import EvaluationResult

    both = EvaluationResult(blocked=True, blocked_message="no", replaced=True, replacement="masked")
    assert _verdict(both).action == "block" and _verdict(both).text == "no"
    replaced = EvaluationResult(blocked=False, replaced=True, replacement="masked")
    assert (_verdict(replaced).action, _verdict(replaced).text) == ("replace", "masked")
    assert _verdict(EvaluationResult(blocked=False)).action == "pass"


async def test_hanging_guard_is_cut_off_by_the_dome(offline_dome, monkeypatch, caplog):
    """Under block the dome's fail-closed timeout block is unavailable, not a policy block."""
    from datarobot_dome.guard_executor import AsyncGuardExecutor

    async def hang(self, guard, copy_df, stage):
        await asyncio.sleep(10)

    monkeypatch.setattr(AsyncGuardExecutor, "run_ootb_guard", hang)
    monkeypatch.setattr(moderation_module, "RETRY_DELAYS", ())  # one try
    m = moderator(config(token_guard("prompt"), timeout_sec=2, timeout_action="block"))
    started = asyncio.get_running_loop().time()
    verdict = await m.prompt("hi")
    assert (verdict.action, verdict.text) == ("unavailable", "no score from Prompt Token Limit")
    assert 1.9 < asyncio.get_running_loop().time() - started < 2.9
    assert "guardrails prompt: unavailable (no score from Prompt Token Limit) after 1 tries" in caplog.text


async def test_timeout_adapter_is_unavailable(offline_dome, monkeypatch, caplog):
    """A hanging dome hits the adapter's deadline: unavailable."""

    async def hang(text):
        await asyncio.sleep(10)

    monkeypatch.setattr(moderation_module, "RETRY_DELAYS", ())  # one try
    m = moderator(config(token_guard("prompt"), timeout_sec=2))
    m.pipeline.evaluate_prompt_async = hang
    started = asyncio.get_running_loop().time()
    verdict = await m.prompt("hi")
    assert (verdict.action, verdict.text) == ("unavailable", "timed out after 3s")
    assert 2.9 < asyncio.get_running_loop().time() - started < 4
    assert "guardrails prompt: unavailable (timed out after 3s) after 1 tries" in caplog.text


def nim_guard(action: str = "block") -> dict:
    return {
        "name": "Jailbreak",
        "type": "ootb",
        "ootb_type": "nim_jailbreak",
        "stage": "prompt",
        "nim_endpoint": "https://nim.example.invalid",
        "intervention": {
            "action": action,
            "message": "Jailbreak.",
            "conditions": [{"comparator": "greaterThan", "comparand": 0.5}],
        },
    }


@pytest.mark.parametrize("action", ["block", "score"])
async def test_native_timeout_is_unavailable_not_a_block(offline_dome, monkeypatch, action):
    """A guard timeout inside the dome is unavailable under either timeout_action."""
    from datarobot_dome.guards.nim_jailbreak_guard import NIMJailbreakGuard

    async def timeout(self, text, session):
        raise TimeoutError

    monkeypatch.setattr(NIMJailbreakGuard, "classify", timeout)
    m = moderator(config(nim_guard(), timeout_sec=2, timeout_action=action))
    assert m.pipeline._pipeline.guard_timeout_action == action  # not overridden
    verdict = await m.prompt("hi")
    assert (verdict.action, verdict.text) == ("unavailable", "no score from Jailbreak")


@pytest.mark.parametrize("action", ["block", "score"])
async def test_a_policy_block_wins_over_a_guard_that_failed(offline_dome, monkeypatch, action):
    """A scored guard's block stays a block when another guard times out."""
    from datarobot_dome.guards.nim_jailbreak_guard import NIMJailbreakGuard

    async def timeout(self, text, session):
        raise TimeoutError

    monkeypatch.setattr(NIMJailbreakGuard, "classify", timeout)
    m = moderator(config(token_guard("prompt", limit=1, message="Too long."), nim_guard(), timeout_action=action))
    verdict = await m.prompt("one two three")
    assert verdict.action == "block" and (verdict.text or "").startswith("Too long.")  # the dome joins its messages


async def test_a_block_no_failed_guard_explains_stays_a_block(offline_dome):
    """Every guard scored, but the block's column isn't found: fail closed, never a pass."""
    m = moderator(config(token_guard("prompt", limit=1, message="Too long.")))
    m.blocking["prompt"] = [("Prompt Token Limit", "renamed_enforced_column")]
    assert (await m.prompt("one two three")).action == "block"


async def test_guard_error_is_unavailable_and_retried(offline_dome, caplog):
    """A token_count guard that raises: the dome lets the input through with no score."""
    import datarobot_dome.guard_executor

    calls = []

    def broken(text, encoding="cl100k_base"):
        calls.append(text)
        raise OSError("no encoding")

    offline_dome.setattr(datarobot_dome.guard_executor, "get_token_count", broken)
    m = moderator(config(token_guard("prompt")))
    verdict = await m.prompt("hi")
    assert (verdict.action, verdict.text) == ("unavailable", "no score from Prompt Token Limit")
    assert len(calls) == 3  # bounded: one try and two retries
    assert "guardrails prompt: unavailable (no score from Prompt Token Limit) after 3 tries" in caplog.text


@pytest.mark.parametrize("action", ["block", "score"])
async def test_failing_report_only_guard_does_not_make_the_stage_unavailable(offline_dome, action):
    """A failing report guard passes, even under block."""
    import datarobot_dome.guard_executor

    def broken(text, encoding="cl100k_base"):
        raise OSError("no encoding")

    offline_dome.setattr(datarobot_dome.guard_executor, "get_token_count", broken)
    m = moderator(config(token_guard("response", "report"), timeout_action=action))
    assert (await m.response("a b", prompt="q")).action == "pass"


async def test_raising_pipeline_is_unavailable_then_recovers(offline_dome):
    m = moderator(config(token_guard("prompt", limit=100)))
    real = m.pipeline.evaluate_prompt_async
    calls = []

    def flaky(text):
        calls.append(text)
        if len(calls) == 1:
            raise ConnectionError("judge unreachable")
        return real(text)

    m.pipeline.evaluate_prompt_async = flaky
    assert (await m.prompt("hi")).action == "pass" and len(calls) == 2

    def down(text):
        calls.append(text)
        raise ConnectionError("judge unreachable")

    m.pipeline.evaluate_prompt_async = down
    calls.clear()
    verdict = await m.prompt("hi")
    assert (verdict.action, verdict.text) == ("unavailable", "ConnectionError") and len(calls) == 3


async def test_outcome_is_set_on_the_current_span(offline_dome, spans):
    from opentelemetry import trace

    m = moderator(config(token_guard("prompt"), token_guard("response")))
    with trace.get_tracer("t").start_as_current_span("run"):
        await m.prompt("one two three four")
        await m.response("ok", prompt="q")
    (run,) = [s for s in spans.get_finished_spans() if s.name == "run"]
    assert run.attributes["guardrails.prompt.outcome"] == "block"
    assert run.attributes["guardrails.response.outcome"] == "pass"


# ── metrics ──


def otel_moderator(monkeypatch, cfg: dict):
    """An offline moderator reporting OTel metrics, with force_flush a no-op so ``collected``
    still sees delta counters."""
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector.invalid")
    m = moderator(cfg)
    session = m.pipeline._pipeline.otel_metrics_session
    assert session is not None
    monkeypatch.setattr(session, "force_flush", lambda: None)
    return m


def collected(reader) -> dict[str, float]:
    """Each ``datarobot.moderations.*`` metric's value (a histogram's count)."""
    out = {}
    for rm in reader.get_metrics_data().resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                if metric.name.startswith("datarobot.moderations."):
                    (point,) = metric.data.data_points
                    out[metric.name.removeprefix("datarobot.moderations.")] = getattr(point, "value", None) or getattr(
                        point, "count", 0
                    )
    return out


async def test_a_request_reports_its_guard_metrics_as_one_row(offline_dome, monkeypatch, metric_reader):
    """report_metrics adds guard scores, enforced counts, blocks and violations to the stage totals."""
    m = otel_moderator(
        monkeypatch, config(token_guard("prompt", limit=3), token_guard("response", action="report", limit=1))
    )
    prompt = await m.prompt("one two")
    response = await m.response("one two three", prompt="one two")
    assert (prompt.action, response.action) == ("pass", "pass")
    assert prompt.frame is not None and response.frame is not None
    before = collected(metric_reader)
    assert "prompt_token_limit_guard_average_score_for_prompts" not in before
    assert before["total_prompts"] == before["total_responses"] == 1

    m.report_metrics([prompt], response)
    await m.drain()
    after = collected(metric_reader)
    assert after["prompt_token_limit_guard_average_score_for_prompts"] == 2
    assert after["response_token_limit_guard_average_score_for_responses"] == 3
    assert after["response_token_limit_guard_reported_responses"] == 1
    assert after["blocked_prompts"] == after["blocked_responses"] == 0
    assert after["violation_count"] == 1
    assert "total_prompts" not in after  # the stage calls counted them; not counted twice


async def test_a_blocked_prompt_reports_its_row_alone(offline_dome, monkeypatch, metric_reader):
    m = otel_moderator(monkeypatch, config(token_guard("prompt", limit=1), token_guard("response", limit=100)))
    verdict = await m.prompt("one two")
    assert verdict.action == "block"
    collected(metric_reader)
    rows = []
    record = m.metrics._llm_pipeline._set_individual_otel_metrics_entries
    monkeypatch.setattr(
        m.metrics._llm_pipeline, "_set_individual_otel_metrics_entries", lambda df: rows.append(record(df))
    )
    m.hold_metrics("t1", [verdict])
    m.release_metrics("t1")  # the prompt stage ends the run
    m.release_metrics("t1")  # aafter_agent: nothing held, no answer, so no second row
    await m.drain()
    assert len(rows) == 1
    after = collected(metric_reader)
    assert after["blocked_prompts"] == after["prompt_token_limit_guard_blocked_prompts"] == 1
    assert after["violation_count"] == 1
    assert "blocked_responses" not in after  # no response row (gauges keep their last value, counters don't)


async def test_a_fail_closed_pass_is_not_counted_as_blocked(offline_dome, monkeypatch, metric_reader):
    """A failing report guard under block: the dome blocks, the plugin passes, metrics count no block."""
    import datarobot_dome.guard_executor

    def broken(text, encoding="cl100k_base"):
        raise OSError("no encoding")

    m = otel_moderator(monkeypatch, config(token_guard("prompt", "report")))
    offline_dome.setattr(datarobot_dome.guard_executor, "get_token_count", broken)
    verdict = await m.prompt("hi")
    assert verdict.action == "pass"
    assert not verdict.frame[m.blocked_column["prompt"]].any()
    collected(metric_reader)
    m.report_metrics([verdict])
    await m.drain()
    assert collected(metric_reader)["blocked_prompts"] == 0


async def test_close_reports_held_prompts_and_drains(offline_dome, monkeypatch):
    m = moderator(config(token_guard("prompt", limit=3)))
    assert m.metrics is not None
    reports = []
    monkeypatch.setattr(
        m.metrics, "report", lambda prescores=(), postscore=None: reports.append((list(prescores), postscore))
    )
    m.hold_metrics("t1", [Verdict("pass", frame="p1")])
    m.hold_metrics("t2", [Verdict("pass", frame="p2")])
    await m.close()
    assert reports == [(["p1"], None), (["p2"], None)]


async def test_close_gives_up_on_a_stuck_export(offline_dome, monkeypatch, caplog):
    m = moderator(config(token_guard("prompt", limit=3)))
    assert m.metrics is not None
    monkeypatch.setattr(m.metrics, "drain", lambda: asyncio.sleep(10))
    await m.close(grace=0.01)
    assert "exports still running after 0.01s at shutdown" in caplog.text


async def test_report_metrics_rows(offline_dome, monkeypatch):
    """Verdict frames go to the reporter, one report per request; a held prompt joins its response."""
    m = moderator(config(token_guard("prompt", limit=3)))
    reports = []
    assert m.metrics is not None
    monkeypatch.setattr(
        m.metrics, "report", lambda prescores=(), postscore=None: reports.append((list(prescores), postscore))
    )
    m.report_metrics(
        [Verdict("pass", frame="p1"), Verdict("unavailable", "timed out"), Verdict("pass", frame="p2")],
        Verdict("pass", frame="r"),
    )
    m.hold_metrics("thread", [Verdict("pass", frame="p3")])
    m.release_metrics("thread", Verdict("pass", frame="r3"))
    m.release_metrics("other")
    assert reports == [(["p1", None, "p2"], "r"), (["p3"], "r3"), ([], None)]


async def test_a_metrics_failure_only_logs(offline_dome, monkeypatch, caplog):
    m = otel_moderator(monkeypatch, config(token_guard("prompt", limit=3)))
    verdict = await m.prompt("hi")

    def down(df):
        raise ConnectionError("collector down")

    # The reporter records each request; the SDK's periodic reader exports, outside the request.
    monkeypatch.setattr(m.pipeline._pipeline, "_set_individual_otel_metrics_entries", down)
    m.report_metrics([verdict])
    await m.drain()
    assert "Guard metrics not reported: ConnectionError" in caplog.text


# ── the middleware hooks ──


def state(*messages) -> dict:
    return {"messages": list(messages)}


async def test_prompt_block_appends_a_marked_reply_and_jumps_to_end():
    fake = FakeModerator(prompts=[Verdict("block", "Nope.")])
    out = await GuardrailsMiddleware(fake).abefore_agent(state(HumanMessage("hi", id="h1")), None)
    assert out is not None
    withheld, reply = out["messages"]
    # The blocked text leaves state: the user message is rewritten by id to the placeholder.
    assert isinstance(withheld, HumanMessage) and withheld.id == "h1" and withheld.content == BLOCKED_PROMPT
    assert withheld.response_metadata[MARKER] == {"stage": "prompt", "action": "block"}
    assert out["jump_to"] == "end" and isinstance(reply, AIMessage) and reply.content == "Nope."
    assert reply.response_metadata[MARKER] == {"stage": "prompt", "action": "block"}
    # ... which the response stage then skips.
    assert await GuardrailsMiddleware(fake).aafter_agent(state(HumanMessage("hi", id="h1"), reply), None) is None
    assert fake.stage("response") == []


async def test_prompt_replace_rewrites_the_user_message_by_id():
    fake = FakeModerator(prompts=[Verdict("replace", "my card is ****")])
    out = await GuardrailsMiddleware(fake).abefore_agent(state(HumanMessage("my card is 4111", id="h1")), None)
    assert out is not None
    (msg,) = out["messages"]
    assert isinstance(msg, HumanMessage) and msg.id == "h1" and msg.content == "my card is ****"
    assert "jump_to" not in out


async def test_prompt_pass_marks_the_user_message():
    fake = FakeModerator()
    out = await GuardrailsMiddleware(fake).abefore_agent(state(HumanMessage("hi", id="h1")), None)
    assert out is not None
    (msg,) = out["messages"]
    assert (
        msg.id == "h1"
        and msg.content == "hi"
        and msg.response_metadata[MARKER] == {"stage": "prompt", "action": "pass"}
    )
    assert "jump_to" not in out and fake.stage("prompt") == ["hi"]


async def test_prompt_stage_skips_a_resume():
    fake = FakeModerator()
    mw = GuardrailsMiddleware(fake)
    seen = HumanMessage("hi", response_metadata={MARKER: {"stage": "prompt", "action": "pass"}})
    pending = AIMessage("", tool_calls=[{"name": "send_message", "args": {}, "id": "c1"}], id="a1")
    assert await mw.abefore_agent(state(seen, pending), None) is None
    assert await mw.abefore_agent(state(seen, pending, ToolMessage("ok", tool_call_id="c1")), None) is None
    assert fake.calls == []


async def test_prompt_stage_guards_every_unmarked_user_message():
    # Two new user messages in one request, then one ending in a client-supplied assistant message.
    seen = HumanMessage("old", id="h0", response_metadata={MARKER: {"stage": "prompt", "action": "pass"}})
    fake = FakeModerator(prompts=[Verdict("block", "Nope."), Verdict("pass")])
    mw = GuardrailsMiddleware(fake)
    out = await mw.abefore_agent(state(seen, HumanMessage("bad", id="h1"), HumanMessage("hi", id="h2")), None)
    assert out is not None
    assert fake.stage("prompt") == ["bad", "hi"] and out["jump_to"] == "end"
    a, b, reply = out["messages"]
    assert (a.id, a.content, b.id, b.content, reply.content) == ("h1", BLOCKED_PROMPT, "h2", "hi", "Nope.")

    fake = FakeModerator(prompts=[Verdict("block", "Nope.")])
    out = await GuardrailsMiddleware(fake).abefore_agent(
        state(HumanMessage("bad", id="h1"), AIMessage("ok", id="a1")), None
    )
    assert out is not None
    assert fake.stage("prompt") == ["bad"] and out["jump_to"] == "end"
    assert out["messages"][0].content == BLOCKED_PROMPT


def pinned_skill(text: str) -> HumanMessage:
    """The HumanMessage deepagents' SkillsMiddleware appends for a pinned SKILL.md."""
    return HumanMessage(text, additional_kwargs={"lc_source": "pinned_skill", "skill": {"name": "s"}})


def read_file_media() -> HumanMessage:
    """The HumanMessage deepagents' read_file appends after its ToolMessage for an image or video."""
    return HumanMessage(
        content=[{"type": "text", "text": "frame"}],
        additional_kwargs={"read_file_media_result": True, "read_file_path": "/a.png"},
    )


async def test_messages_deepagents_adds_are_not_user_prompts():
    """A long pinned SKILL.md must not block the user's message, nor be what the answer is graded against."""
    fake = FakeModerator()
    mw = GuardrailsMiddleware(fake)
    out = await mw.abefore_agent(
        state(HumanMessage("hi", id="h1"), pinned_skill("word " * 5000), read_file_media()), None
    )
    assert out is not None
    assert fake.stage("prompt") == ["hi"] and [m.id for m in out["messages"]] == ["h1"]
    call = AIMessage(
        "", tool_calls=[{"name": "read_file", "args": {}, "id": "c1"}], response_metadata={"finish_reason": "x"}
    )
    answer = AIMessage("It's a cat.", id="a1")
    after = state(
        HumanMessage("what's in /a.png?"),
        pinned_skill("skill"),
        call,
        ToolMessage("ok", tool_call_id="c1"),
        read_file_media(),
        answer,
    )
    assert await mw.abefore_agent(after, None) is None  # media after the model reply is not a prompt either
    await mw.aafter_agent(after, None)
    assert fake.calls[-1] == ("response", "It's a cat.", "what's in /a.png?")


async def test_answered_history_is_neither_evaluated_nor_rewritten():
    """Guardrails turned on for a thread with history: only the new message is guarded,
    so an old message can't block the run, and the old messages stay as they are."""
    old = HumanMessage("an old message the guard would block", id="h0")
    reply = AIMessage("An old reply.", id="a0", response_metadata={"finish_reason": "stop", "model_name": "m"})
    fake = FakeModerator(prompts=[Verdict("pass")])
    out = await GuardrailsMiddleware(fake).abefore_agent(state(old, reply, HumanMessage("new", id="h1")), None)
    assert out is not None
    assert fake.stage("prompt") == ["new"] and [m.id for m in out["messages"]] == ["h1"] and "jump_to" not in out
    # A reply known only from usage metadata counts too; a client-supplied one (no metadata) doesn't.
    used = AIMessage(
        "An old reply.", id="a0", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
    )
    fake = FakeModerator()
    await GuardrailsMiddleware(fake).abefore_agent(state(old, used, HumanMessage("new", id="h1")), None)
    assert fake.stage("prompt") == ["new"]


async def test_response_replace_swaps_the_answer_by_id():
    fake = FakeModerator(responses=[Verdict("replace", "masked")])
    out = await GuardrailsMiddleware(fake).aafter_agent(state(HumanMessage("q"), AIMessage("secret", id="a1")), None)
    assert out is not None
    (msg,) = out["messages"]
    assert isinstance(msg, AIMessage) and msg.id == "a1" and msg.content == "masked"
    assert msg.response_metadata[MARKER] == {"stage": "response", "action": "replace"}
    assert fake.calls == [("response", "secret", "q")]


async def test_response_stage_skips_tool_calls_and_marked_messages():
    fake = FakeModerator()
    mw = GuardrailsMiddleware(fake)
    calling = AIMessage("", tool_calls=[{"name": "t", "args": {}, "id": "c1"}])
    marked = AIMessage("x", response_metadata={MARKER: {"stage": "response", "action": "block"}})
    for last in (calling, marked, ToolMessage("r", tool_call_id="c1"), HumanMessage("q")):
        assert await mw.aafter_agent(state(HumanMessage("q"), last), None) is None
    assert fake.calls == []


async def test_response_pass_leaves_state_alone():
    fake = FakeModerator()
    assert await GuardrailsMiddleware(fake).aafter_agent(state(HumanMessage("q"), AIMessage("fine")), None) is None
    assert fake.stage("response") == ["fine"]


UNAVAILABLE = Verdict("unavailable", "timed out after 11s")


async def test_prompt_unavailable_under_block_withholds_and_ends_the_run():
    fake = FakeModerator(prompts=[UNAVAILABLE])
    out = await GuardrailsMiddleware(fake).abefore_agent(state(HumanMessage("hi", id="h1")), None)
    assert out is not None
    withheld, reply = out["messages"]
    assert (withheld.id, withheld.content) == ("h1", UNCHECKED_PROMPT) and out["jump_to"] == "end"
    assert withheld.response_metadata[MARKER] == {"stage": "prompt", "action": "unavailable"}
    assert reply.content == UNAVAILABLE_REPLY and reply.response_metadata[MARKER] == {
        "stage": "prompt",
        "action": "unavailable",
    }


async def test_prompt_unavailable_under_score_goes_ahead_marked_unavailable():
    fake = FakeModerator(prompts=[UNAVAILABLE], block_unavailable=False)
    out = await GuardrailsMiddleware(fake).abefore_agent(state(HumanMessage("hi", id="h1")), None)
    assert out is not None
    (msg,) = out["messages"]
    assert (msg.content, msg.response_metadata[MARKER]["action"]) == ("hi", "unavailable") and "jump_to" not in out


async def test_a_real_block_wins_over_unavailable():
    fake = FakeModerator(prompts=[UNAVAILABLE, Verdict("block", "Nope.")])
    out = await GuardrailsMiddleware(fake).abefore_agent(
        state(HumanMessage("a", id="h1"), HumanMessage("b", id="h2")), None
    )
    assert out is not None
    a, b, reply = out["messages"]
    assert (a.content, b.content, reply.content, out["jump_to"]) == (UNCHECKED_PROMPT, BLOCKED_PROMPT, "Nope.", "end")
    assert reply.response_metadata[MARKER]["action"] == "block"


@pytest.mark.parametrize(("blocks", "content"), [(True, UNCHECKED_ANSWER), (False, "secret")])
async def test_response_unavailable(blocks, content):
    fake = FakeModerator(responses=[UNAVAILABLE], block_unavailable=blocks)
    out = await GuardrailsMiddleware(fake).aafter_agent(state(HumanMessage("q"), AIMessage("secret", id="a1")), None)
    assert out is not None
    (msg,) = out["messages"]
    assert (msg.id, msg.content) == ("a1", content)
    assert msg.response_metadata[MARKER] == {"stage": "response", "action": "unavailable"}


@pytest.mark.parametrize(("action", "blocks"), [("block", True), ("score", False)])
def test_timeout_action_decides_what_unavailable_does(offline_dome, action, blocks):
    assert moderator(config(token_guard("prompt"), timeout_action=action)).block_unavailable is blocks


def test_the_answer_is_held_only_when_a_response_guard_could_swap_it(offline_dome):
    def holds(*guards, action="block"):
        return moderator(config(*guards, timeout_action=action)).holds_response

    assert holds(token_guard("response")) and holds(token_guard("response", action="report"))
    assert not holds(token_guard("response", action="report"), action="score")
    assert not holds(token_guard("prompt"))


# ── the plugin glue ──


def test_without_a_section_nothing_is_moderated(caplog):
    mine = config(token_guard("prompt"))
    section = context({"moderation": mine}).settings.guardrails
    assert section.moderation == mine and section.tool_moderation is None
    off = PluginContext(settings=fake_settings([GuardrailsPlugin()]), memory=None)
    plugin = GuardrailsPlugin()
    assert plugin.agent_middleware(off) == [] and plugin.run_event_filters(off) == []
    with caplog.at_level(logging.WARNING, logger="plugins.guardrails"):
        assert plugin.app_lifespan(off) is None
    assert "nothing is moderated" in caplog.text


def test_an_unknown_guardrails_key_fails():
    with pytest.raises(ValueError, match="moderation_config"):
        context({"moderation_config": "mine.yaml"})


def test_plugin_builds_pipeline_once_with_the_service_token(offline_dome, monkeypatch):
    import datarobot_dome.api

    checks: list[tuple] = []
    monkeypatch.setattr(datarobot_dome.api, "_verify_datarobot_credentials", lambda *a: checks.append(a))
    built = []
    real = datarobot_dome.api.ModerationPipeline.from_config.__func__
    monkeypatch.setattr(
        datarobot_dome.api.ModerationPipeline,
        "from_config",
        classmethod(lambda cls, *a, **k: built.append(k) or real(cls, *a, **k)),
    )
    ctx = context(datarobot_endpoint="https://dr.example.invalid/api/v2", datarobot_api_token="service-token")
    plugin = GuardrailsPlugin()
    (mw,) = plugin.agent_middleware(ctx)
    assert isinstance(mw, GuardrailsMiddleware) and mw.name == "Guardrails"
    assert plugin.app_lifespan(ctx) is not None
    plugin.agent_middleware(ctx)
    assert checks == []  # local token-count guards skip the live credential check
    assert built == [{"endpoint": "https://dr.example.invalid/api/v2", "api_token": "service-token"}]


@pytest.mark.parametrize(("key", "stage"), [("moderation", "moderator"), ("tool_moderation", "tool_moderator")])
def test_bad_config_fails_at_startup(offline_dome, key, stage):
    bad = {key: {"timeout_sec": 1, "guards": []}}  # timeout_sec must be > 1
    with pytest.raises(ValueError, match="timeout_sec"):
        getattr(GuardrailsPlugin(), stage)(context(bad))


@pytest.mark.parametrize(
    ("reply", "tries"),
    [
        (503, 2),
        (urllib.error.URLError(ConnectionRefusedError(61, "refused")), 2),
        (urllib.error.URLError(socket.gaierror(8, "nodename nor servname provided")), 2),
        (http.client.RemoteDisconnected("closed"), 2),
        (500, 1),
        (urllib.error.URLError(ssl.SSLCertVerificationError(1, "certificate verify failed")), 1),
    ],
    ids=["503", "refused", "dns", "dropped", "500", "certificate"],
)
def test_the_startup_check_retries_only_a_transient_failure(monkeypatch, reply, tries):
    """The dome's real credential check, with ``urlopen`` failing once with ``reply`` (a status or an
    exception), then answering 200."""
    import contextlib
    import urllib.request

    import datarobot_dome.api as dome

    checked: list[str] = []

    def urlopen(request, **kwargs):
        checked.append(request.full_url)
        if len(checked) > 1:
            return contextlib.nullcontext()
        if isinstance(reply, Exception):
            raise reply
        raise urllib.error.HTTPError(request.full_url, reply, "error", {}, None)

    def from_config(cls, config, model_dir=None, *, endpoint, api_token):
        dome._verify_datarobot_credentials(endpoint, api_token)
        return object()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(dome.ModerationPipeline, "from_config", classmethod(from_config))
    with contextlib.nullcontext() if tries == 2 else pytest.raises(RuntimeError):
        moderation_module.build_moderator(
            SHIPPED["moderation"], endpoint="https://dr.example.invalid/api/v2", api_token="t", sleep=lambda _: None
        )
    assert len(checked) == tries


async def test_lifespan_logs_guards_and_warms_the_token_counter(offline_dome, monkeypatch, caplog):
    import datarobot_dome.guard_executor

    warmed: list[str] = []
    monkeypatch.setattr(datarobot_dome.guard_executor, "get_token_count", lambda text: warmed.append(text) or 1)
    caplog.set_level(logging.INFO)
    lifespan = GuardrailsPlugin(
        moderator=moderator(config(token_guard("prompt"), token_guard("response")))
    ).app_lifespan(context())
    async with lifespan:
        pass
    assert warmed == ["warm"]
    assert "prompt guards [Prompt Token Limit], response guards [Response Token Limit]" in caplog.text
    assert "guard metrics off (no OTEL_EXPORTER_OTLP_ENDPOINT)" in caplog.text


async def test_lifespan_survives_a_failed_warm_up(offline_dome, caplog):
    import datarobot_dome.guard_executor

    def offline(text):
        raise OSError("no egress")

    offline_dome.setattr(datarobot_dome.guard_executor, "get_token_count", offline)
    async with GuardrailsPlugin(moderator=FakeModerator()).app_lifespan(context()):
        pass
    assert "could not load the tiktoken encoding (no egress)" in caplog.text


def test_an_app_without_guardrails_in_plugins_loads_no_guardrails_libraries():
    """In a fresh interpreter: PLUGINS unset loads neither datarobot_dome nor the plugin's mechanics."""
    code = f"""
import json, sys
import backend.server.factory
backend.server.factory.create_app = lambda settings, plugins: None
import backend.main
from backend.extensions import Extensions, PluginContext, create_plugin_manager
ext = Extensions.collect(create_plugin_manager(backend.main.plugins), PluginContext(settings=backend.main.settings, memory=None))
print(json.dumps({{"empty": ext.middleware == [] and ext.lifespans == [], "loaded": [m for m in {GUARDRAILS_LIBRARIES!r} if m in sys.modules]}}))
"""
    env = {k: v for k, v in os.environ.items() if k not in (*PLUGIN_ENV, "PLUGINS")}
    env |= {
        "DATAROBOT_ENDPOINT": "https://example.invalid/api/v2",
        "DATAROBOT_API_TOKEN": "t",
    }
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout.strip().splitlines()[-1]) == {"empty": True, "loaded": []}


def test_mechanics_import_nothing_from_backend():
    """moderation.py and middleware.py are mechanics: no ``backend.*`` import (relative
    imports may only reach their own package)."""
    for name in ("moderation.py", "middleware.py"):
        for node in ast.walk(ast.parse((GUARDRAILS_DIR / name).read_text())):
            if isinstance(node, ast.ImportFrom):
                assert node.level <= 1 and not (node.module or "").startswith("backend"), (name, node.module)
            elif isinstance(node, ast.Import):
                assert not any(a.name.startswith("backend") for a in node.names), name


def test_glue_stays_small():
    assert len((GUARDRAILS_DIR / "__init__.py").read_text().splitlines()) < 150


# ── where it sits, and what it costs ──


class _OtherPlugin:
    name = "other"

    @hookimpl
    def agent_middleware(self):
        return [_Named("Jdbc"), _Named("MCP")]


class _Named(AgentMiddleware):
    def __init__(self, name: str) -> None:
        super().__init__()
        self._name = name

    @property
    def name(self) -> str:
        return self._name


def test_guardrails_middleware_comes_after_other_plugins_middleware(monkeypatch):
    seen = {}
    real = graph.build_parts
    monkeypatch.setattr(graph, "build_parts", lambda *a: seen.update(middleware=(p := real(*a)).middleware) or p)
    ext = Extensions.collect(
        create_plugin_manager([_OtherPlugin(), GuardrailsPlugin(moderator=FakeModerator())]),
        context(),
    )
    build(monkeypatch, scripted(), extensions=ext)
    names = [m.name for m in seen["middleware"]]
    assert names.index("Guardrails") > names.index("Jdbc") > 0 and names.index("Guardrails") > names.index("MCP")


async def test_guardrails_memory_calls_per_turn(fake, monkeypatch):
    """test_loader.test_memory_calls_per_turn (21 calls) with the plugin enabled and every
    guard passing: before_agent and after_agent are one more super-step each, so one more
    checkpoint (+2 appends) per stage per run."""
    memory = MemoryContext(fake_settings(memory_call_counts=True), transport=fake.transport)
    await memory.space()
    saver = MemoryCheckpointStore(memory)
    fake_moderator = FakeModerator()
    ext = Extensions.collect(create_plugin_manager([GuardrailsPlugin(moderator=fake_moderator)]), context())
    graph = build(
        monkeypatch, scripted(call("get_current_time"), AIMessage("It is noon.")), extensions=ext, checkpointer=saver
    )
    assert memory.calls is not None
    memory.calls.clear()
    with saver.run_scope():
        await graph.ainvoke({"messages": [("user", "time?")]}, CONFIG)
    assert memory.calls.snapshot()["total"] == 21 + 4
    assert [c[0] for c in fake_moderator.calls] == ["prompt", "response"]
    await memory.aclose()


# ── tool stage ──


def tool_result(text: str = "page text", call_id: str = "c1") -> ToolMessage:
    return ToolMessage(content=text, tool_call_id=call_id, name="fetch", id="tm1")


def returning(result):
    async def handler(_request):
        return result

    return handler


async def test_moderator_tool_uses_the_prompt_guards_labelled_tool(offline_dome, caplog, spans):
    from opentelemetry import trace

    caplog.set_level(logging.INFO)
    m = moderator(config(token_guard("prompt", limit=3)))
    with trace.get_tracer("t").start_as_current_span("tool"):
        assert (await m.tool("one two three four", {"gen_ai.tool.call.id": "c1"})).action == "block"
        assert (await m.tool("one two", {"gen_ai.tool.call.id": "c2"})).action == "pass"
    (span,) = [s for s in spans.get_finished_spans() if s.name == "tool"]
    assert span.attributes["guardrails.tool.outcome"] == "pass"  # the last one wins...
    # ...but each evaluation's event is kept, so an earlier block still shows.
    assert [dict(e.attributes) for e in span.events if e.name == "guardrails.outcome"] == [
        {"gen_ai.tool.call.id": "c1", "guardrails.stage": "tool", "guardrails.outcome": "block"},
        {"gen_ai.tool.call.id": "c2", "guardrails.stage": "tool", "guardrails.outcome": "pass"},
    ]
    assert "guardrails tool: block" in caplog.text and "guardrails prompt" not in caplog.text


async def test_tool_stage_off_passes_results_through_untouched():
    result = tool_result()
    mw = GuardrailsMiddleware(FakeModerator())
    assert await mw.awrap_tool_call(None, returning(result)) is result


@pytest.mark.parametrize(
    ("verdict", "content", "status", "action"),
    [
        (Verdict("pass"), "page text", "success", "pass"),
        (Verdict("block", "injection"), TOOL_WITHHELD.format("injection"), "error", "block"),
        (Verdict("replace", "redacted"), "redacted", "success", "replace"),
        (Verdict("unavailable", "down"), TOOL_UNCHECKED, "error", "unavailable"),
    ],
)
async def test_tool_stage_verdicts(verdict, content, status, action):
    fake = FakeModerator(tools=[verdict])
    out = await GuardrailsMiddleware(None, fake).awrap_tool_call(None, returning(tool_result()))
    assert fake.stage("tool") == ["page text"] and fake.stage("prompt") == []
    assert (out.content, out.status, out.tool_call_id, out.id) == (content, status, "c1", "tm1")
    assert out.response_metadata[MARKER] == {"stage": "tool", "action": action}


async def test_tool_stage_unavailable_under_score_passes_marked():
    fake = FakeModerator(tools=[Verdict("unavailable", "down")], block_unavailable=False)
    out = await GuardrailsMiddleware(None, fake).awrap_tool_call(None, returning(tool_result()))
    assert out.content == "page text" and out.response_metadata[MARKER]["action"] == "unavailable"


async def test_tool_stage_unavailable_under_block_withholds():
    fake = FakeModerator(tools=[Verdict("unavailable", "down")])
    out = await GuardrailsMiddleware(None, fake).awrap_tool_call(None, returning(tool_result()))
    assert out.content == TOOL_UNCHECKED


async def test_tool_stage_skips_commands_empty_results_and_marked_results():
    from langgraph.types import Command

    fake = FakeModerator()
    mw = GuardrailsMiddleware(None, fake)
    command = Command(update={"files": {}})
    assert await mw.awrap_tool_call(None, returning(command)) is command
    image = ToolMessage(content=[{"type": "image", "url": "https://example.invalid/x.png"}], tool_call_id="c1")
    assert await mw.awrap_tool_call(None, returning(image)) is image
    done = await mw.awrap_tool_call(None, returning(tool_result()))
    assert await mw.awrap_tool_call(None, returning(done)) is done
    assert fake.stage("tool") == ["page text"]


async def test_tool_stage_lets_inner_interrupts_through():
    from langgraph.errors import GraphInterrupt

    async def pausing(_request):
        raise GraphInterrupt(())

    fake = FakeModerator()
    with pytest.raises(GraphInterrupt):
        await GuardrailsMiddleware(None, fake).awrap_tool_call(None, pausing)
    assert fake.calls == []


async def test_tool_only_config_skips_the_prompt_and_response_stages():
    mw = GuardrailsMiddleware(None, FakeModerator())
    assert await mw.abefore_agent(state(HumanMessage("hi", id="h1")), None) is None
    assert await mw.aafter_agent(state(HumanMessage("hi", id="h1"), AIMessage("yo", id="a1")), None) is None


def test_tool_config_turns_on_the_middleware_alone_or_with_the_prompt_config(offline_dome, monkeypatch):
    import datarobot_dome.api

    monkeypatch.setattr(datarobot_dome.api, "_verify_datarobot_credentials", lambda *a: None)
    tools = {"tool_moderation": config(token_guard("prompt", name="Tool Injection"))}
    (alone,) = GuardrailsPlugin(moderator=False).agent_middleware(context(tools))
    assert alone.moderator is None and alone.tool_moderator is not None
    plugin = GuardrailsPlugin()
    (both,) = plugin.agent_middleware(context({**SHIPPED, **tools}))
    assert both.moderator is not None and both.tool_moderator is not None and both.moderator is not both.tool_moderator
    assert plugin.app_lifespan(context({**SHIPPED, **tools})) is not None


def test_without_tool_config_no_second_pipeline_is_built(offline_dome, monkeypatch):
    import datarobot_dome.api

    built = []
    real = datarobot_dome.api.ModerationPipeline.from_config.__func__
    monkeypatch.setattr(
        datarobot_dome.api.ModerationPipeline,
        "from_config",
        classmethod(lambda cls, *a, **k: built.append(k) or real(cls, *a, **k)),
    )
    (mw,) = GuardrailsPlugin().agent_middleware(context())
    assert mw.tool_moderator is None and len(built) == 1


async def test_lifespan_logs_the_tool_stage(offline_dome, caplog):
    caplog.set_level(logging.INFO)
    plugin = GuardrailsPlugin(
        moderator=False, tool_moderator=moderator(config(token_guard("prompt", name="Tool Injection")))
    )
    async with plugin.app_lifespan(context()):
        pass
    assert "Guardrails: off; tool outputs: prompt guards [Tool Injection]" in caplog.text


async def test_tool_stage_checks_the_tool_message_inside_a_command():
    from langgraph.types import Command

    fake = FakeModerator(tools=[Verdict("block", "no")])
    command = Command(update={"files": {"a": 1}, "messages": [tool_result("subagent answer")]})
    out = await GuardrailsMiddleware(None, fake).awrap_tool_call(None, returning(command))
    assert isinstance(out, Command) and out.update["files"] == {"a": 1}
    (message,) = out.update["messages"]
    assert message.content == TOOL_WITHHELD.format("no") and fake.stage("tool") == ["subagent answer"]


# ── HoldBack: the answer streams only as far as the response guards have seen ──


async def collect(*events, moderator=None) -> list:
    from ag_ui.core import RunAgentInput

    from plugins.guardrails.filters import HoldBack

    async def source():
        for event in events:
            yield event

    req = RunAgentInput(thread_id="t", run_id="r", messages=[], tools=[], context=[], state={}, forwarded_props={})
    return [e async for e in HoldBack(moderator or FakeModerator()).events(req, source())]


def start(message_id="a1"):
    from ag_ui.core import TextMessageStartEvent

    return TextMessageStartEvent(message_id=message_id, role="assistant")


def delta(text, message_id="a1"):
    from ag_ui.core import TextMessageContentEvent

    return TextMessageContentEvent(message_id=message_id, delta=text)


def snapshot(content, message_id="a1"):
    from ag_ui.core import AssistantMessage, MessagesSnapshotEvent

    return MessagesSnapshotEvent(messages=[AssistantMessage(id=message_id, role="assistant", content=content)])


def deltas(out) -> list[str]:
    return [e.delta for e in out if e.type == "TEXT_MESSAGE_CONTENT"]


async def test_the_answer_goes_out_as_the_snapshot_has_it():
    assert deltas(await collect(start(), delta("bad "), delta("words"), snapshot("Nope."))) == ["Nope."]
    assert deltas(await collect(start(), delta("fine "), delta("words"), snapshot("fine words"))) == ["fine ", "words"]


async def test_text_before_a_tool_call_goes_out_as_it_streamed():
    from ag_ui.core import ToolCallStartEvent

    tool = ToolCallStartEvent(tool_call_id="c1", tool_call_name="t", parent_message_id="a0")
    out = await collect(start("a0"), delta("Let me look.", "a0"), tool)
    assert [e.type for e in out] == ["TEXT_MESSAGE_START", "TEXT_MESSAGE_CONTENT", "TOOL_CALL_START"]


async def test_a_run_that_ends_without_a_snapshot_drops_the_held_text():
    from ag_ui.core import RunErrorEvent

    out = await collect(start(), delta("unchecked"), RunErrorEvent(message="boom"))
    assert [e.type for e in out] == ["RUN_ERROR"]


async def test_with_a_threshold_text_streams_in_checked_batches():
    fake = FakeModerator(stream_threshold=5)
    out = await collect(start(), delta("hello"), delta(" world"), delta("!"), snapshot("hello world!"), moderator=fake)
    assert deltas(out) == ["hello", " world", "!"]
    assert fake.stage("response") == ["hello", "hello world"]  # "!" waited for the snapshot


async def test_a_mid_stream_block_sends_the_guard_text_and_drops_the_rest():
    fake = FakeModerator(stream_threshold=5, responses=[Verdict("pass"), Verdict("block", "Nope.")])
    events = (start(), delta("hello"), delta(" bad words"), delta(" more"), snapshot("Nope."))
    assert deltas(await collect(*events, moderator=fake)) == ["hello", "Nope."]


def test_the_threshold_is_set_only_when_every_enforcing_response_guard_has_one(offline_dome):
    def threshold(*guards):
        return moderator(config(*guards)).stream_threshold

    def guard(limit, chars=None, action="block"):
        g = token_guard("response", limit=limit, action=action)
        return {**g, "streaming_character_threshold": chars} if chars else g

    assert threshold(guard(3, 500)) == 500
    assert threshold(guard(3, 500), {**guard(4, 200), "name": "Other"}) == 200
    assert threshold(guard(3, 500), {**guard(4), "name": "Other"}) is None
    assert threshold(guard(3)) is None and threshold(guard(3, 500, action="report")) is None


def test_the_filter_is_on_only_when_a_response_guard_could_swap_the_answer():
    assert GuardrailsPlugin(moderator=FakeModerator()).run_event_filters(context())
    assert not GuardrailsPlugin(moderator=FakeModerator(holds_response=False)).run_event_filters(context())
    assert not GuardrailsPlugin(moderator=False, tool_moderator=FakeModerator()).run_event_filters(context())
