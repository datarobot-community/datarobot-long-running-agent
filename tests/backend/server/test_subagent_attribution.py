"""Subagent attribution over AG-UI: ``subagent_visibility`` reaches every per-run clone, and
a delegated run streams SUBAGENT_* lifecycle events with ``subagent_run_id``-tagged events."""

from __future__ import annotations

import logging
import uuid
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from backend.config import Settings
from backend.platform.identity import Caller, scope_for
from backend.platform.threads import thread_key
from backend.server.factory import build_services
from backend.server.interrupts import ToolApprovalHandler
from tests.conftest import fake_settings
from tests.fakes.genai import CALLER, ScriptedChatModel, answer, collect, make_runner, run_input, tool_call


def test_default_is_attributed(monkeypatch):
    monkeypatch.delenv("AGENT_SUBAGENT_VISIBILITY", raising=False)
    assert Settings(datarobot_endpoint="e", datarobot_api_token="t").subagent_visibility == "attributed"


@pytest.mark.parametrize("visibility", ["attributed", "inline", "hidden"])
def test_clone_keeps_visibility(visibility):
    runner = build_services(fake_settings(subagent_visibility=visibility)).runner
    clone = runner.adapter.for_run(runner.context(Caller(user="ada", scope=scope_for("ada")), "t1"))
    assert clone is not runner.adapter
    assert runner.adapter.subagent_visibility == clone.subagent_visibility == visibility
    assert clone.emit_subagent_events is (visibility == "attributed")


def test_unknown_visibility_fails_at_startup():
    with pytest.raises(ValueError, match="subagent_visibility"):
        build_services(fake_settings(subagent_visibility="loud"))


# --- the attributed event stream (scripted delegation through AgentRunner) ---

TASK = tool_call("task", {"description": "Find the time", "subagent_type": "general-purpose"}, "call_task")


def by_type(events, kind: str) -> list:
    return [e for e in events if e.type.value == kind]


def tagged(events, kinds: tuple[str, ...]) -> list:
    return [e for e in events if e.type.value in kinds]


async def delegate(monkeypatch, memory, script, visibility="attributed", thread_id=None, **input_extra):
    model = ScriptedChatModel(script=script)
    runner = make_runner(monkeypatch, memory, fake_settings(subagent_visibility=visibility), model)
    thread_id = thread_id or str(uuid.uuid4())
    events = await collect(runner, run_input(thread_id, "Delegate the time.", **input_extra))
    return runner, thread_id, events


async def test_attributed_lifecycle(monkeypatch, memory):
    _, thread_id, events = await delegate(
        monkeypatch,
        memory,
        [TASK, tool_call("get_current_time", {"timezone": "UTC"}, "call_sub_t"), answer("Noon."), answer("Done.")],
    )
    (started,) = by_type(events, "SUBAGENT_STARTED")
    assert started.name == "general-purpose" and started.parent_tool_call_id == "call_task"
    run_id = started.subagent_run_id
    (finished,) = by_type(events, "SUBAGENT_FINISHED")
    assert finished.subagent_run_id == run_id and events.index(finished) > events.index(started)
    assert finished.outcome is None or finished.outcome.type == "success"
    assert not by_type(events, "SUBAGENT_ERROR")

    calls = tagged(events, ("TOOL_CALL_START", "TOOL_CALL_ARGS", "TOOL_CALL_END", "TOOL_CALL_RESULT"))
    sub_calls = [e for e in calls if e.tool_call_id == "call_sub_t"]
    assert {e.type.value for e in sub_calls} >= {"TOOL_CALL_START", "TOOL_CALL_END"}
    assert all(e.subagent_run_id == run_id for e in sub_calls)
    assert all(e.subagent_run_id is None for e in calls if e.tool_call_id == "call_task")

    texts = tagged(events, ("TEXT_MESSAGE_START", "TEXT_MESSAGE_CONTENT", "TEXT_MESSAGE_END"))
    sub_text = "".join(e.delta for e in texts if e.type.value == "TEXT_MESSAGE_CONTENT" and e.subagent_run_id == run_id)
    main_text = "".join(e.delta for e in texts if e.type.value == "TEXT_MESSAGE_CONTENT" and e.subagent_run_id is None)
    assert sub_text == "Noon." and main_text == "Done."
    assert all(e.subagent_run_id in (run_id, None) for e in texts)

    # The runner's public thread id rewrite still applies.
    assert events[0].thread_id == events[-1].thread_id == thread_id


@pytest.mark.parametrize("visibility", ["attributed", "inline"])
async def test_hitl_inside_subagent(monkeypatch, memory, caplog, visibility):
    script = [
        TASK,
        tool_call("send_message", {"to": "ada@example.com", "body": "green"}, "call_sub_s"),
        answer("Sent it."),
        answer("Done."),
    ]
    runner, thread_id, first = await delegate(monkeypatch, memory, script, visibility)
    outcome = first[-1].outcome
    assert first[-1].type.value == "RUN_FINISHED" and outcome.type == "interrupt"
    (interrupt,) = outcome.interrupts
    # Raised inside the subagent, still a tool_approval interrupt ToolApprovalHandler owns.
    assert interrupt.reason == ToolApprovalHandler.reason
    assert interrupt.metadata["action"] == {"name": "send_message", "args": {"to": "ada@example.com", "body": "green"}}
    if visibility == "attributed":
        (started,) = by_type(first, "SUBAGENT_STARTED")
        (finished,) = by_type(first, "SUBAGENT_FINISHED")
        assert finished.outcome.type == "suspended" and finished.outcome.interrupt_ids == [interrupt.id]
        assert interrupt.subagent_run_id == started.subagent_run_id
    else:
        assert not by_type(first, "SUBAGENT_STARTED") and not by_type(first, "SUBAGENT_FINISHED")

    resume = [{"interruptId": interrupt.id, "status": "resolved", "payload": {"approved": True}}]
    with caplog.at_level(logging.ERROR, logger="backend.server.runs"):
        second = await collect(runner, run_input(thread_id, resume=resume))
    assert "Failed to save chat history" not in caplog.text
    assert any(e.type.value == "TOOL_CALL_RESULT" and "Message sent" in e.content for e in second)
    text = "".join(e.delta for e in second if e.type.value == "TEXT_MESSAGE_CONTENT" and e.subagent_run_id is None)
    if visibility == "attributed":
        # The resumed subagent keeps its run id: the UI moves the same block from waiting to done.
        (restarted,) = by_type(second, "SUBAGENT_STARTED")
        (done,) = by_type(second, "SUBAGENT_FINISHED")
        assert restarted.subagent_run_id == done.subagent_run_id == started.subagent_run_id
        assert done.outcome is None or done.outcome.type == "success"
        assert text == "Done."
    else:
        assert not by_type(second, "SUBAGENT_STARTED")
        assert text.endswith("Done.")  # inline: the subagent's text streams as the parent's
    await assert_answered_once(runner, thread_id)


async def assert_answered_once(runner, thread_id: str) -> None:
    state = await runner.adapter.graph.aget_state({"configurable": {"thread_id": thread_key(CALLER.scope, thread_id)}})
    messages = state.values["messages"]
    calls = [str(c["id"]) for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
    results = [m.tool_call_id for m in messages if isinstance(m, ToolMessage)]
    assert sorted(results) == sorted(calls) and len(set(results)) == len(results), (calls, results)


async def test_hitl_resume_with_echoed_subagent_result(monkeypatch, memory):
    # The client may echo the subagent's tool result back on resume (by tool call id).
    script = [
        TASK,
        tool_call("send_message", {"to": "a@x", "body": "b"}, "call_sub_s"),
        answer("Sent."),
        answer("Done."),
    ]
    runner, thread_id, first = await delegate(monkeypatch, memory, script)
    (interrupt,) = first[-1].outcome.interrupts
    echo = [{"id": "call_sub_s", "role": "tool", "toolCallId": "call_sub_s", "content": "Message sent to a@x."}]
    resume = [{"interruptId": interrupt.id, "status": "resolved", "payload": {"approved": True}}]
    second = await collect(runner, run_input(thread_id, resume=resume, messages=echo))
    assert second[-1].type.value == "RUN_FINISHED"
    await assert_answered_once(runner, thread_id)


# --- history ---


@pytest.mark.parametrize("visibility", ["attributed", "inline"])
async def test_history_after_delegation(monkeypatch, memory, visibility):
    runner, thread_id, events = await delegate(
        monkeypatch,
        memory,
        [TASK, tool_call("get_current_time", {}, "call_sub_t"), answer("Noon."), answer("Done.")],
        visibility,
    )
    history = await runner.threads.history(CALLER.scope, thread_id)
    main = [m for m in history["messages"] if "subagentRunId" not in m]
    assert [m["role"] for m in main] == ["user", "assistant", "tool", "assistant"]
    assert main[1]["toolCalls"][0]["id"] == "call_task" and main[2]["toolCallId"] == "call_task"
    assert main[3]["content"] == "Done."
    sub = [m for m in history["messages"] if "subagentRunId" in m]
    if visibility == "inline":
        assert sub == []
        return
    (started,) = by_type(events, "SUBAGENT_STARTED")
    assert sub and {m["subagentRunId"] for m in sub} == {started.subagent_run_id}
    assert all(
        m["subagent"] == {"name": "general-purpose", "description": "Find the time", "parentToolCallId": "call_task"}
        for m in sub
    )
    assert any(m["role"] == "tool" and m["toolCallId"] == "call_sub_t" for m in sub)


async def test_history_keeps_subagent_messages_of_earlier_runs(monkeypatch, memory):
    script = [TASK, answer("Noon."), answer("Done."), answer("Thanks!")]
    runner, thread_id, _ = await delegate(monkeypatch, memory, script)
    before = [m["id"] for m in (await runner.threads.history(CALLER.scope, thread_id))["messages"] if "subagent" in m]
    assert before
    await collect(runner, run_input(thread_id, "Thanks."))
    after = (await runner.threads.history(CALLER.scope, thread_id))["messages"]
    assert [m["id"] for m in after if "subagent" in m] == before
    assert [m["role"] for m in after if "subagent" not in m] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
        "assistant",
    ]


# --- the next turn after a delegation: what assistant-ui sends back ---


def _export(turn1_ids: dict[str, str], *, tagged_run: str | None) -> list[dict]:
    """The turn-2 request body assistant-ui sends after a delegating turn (as the browser
    sends it; ids replaced). With ``tagged_run`` the subagent's messages come back
    tagged with their subagentRunId (what ag-ui expects); without it, folded untagged into
    the parent assistant message, which is what this runtime version does."""
    parent: dict[str, Any] = {
        "id": turn1_ids["parent"],
        "role": "assistant",
        "content": "",
        "toolCalls": [
            {
                "id": "call_task",
                "type": "function",
                "function": {
                    "name": "task",
                    "arguments": '{"description": "Find the time", "subagent_type": "general-purpose"}',
                },
            },
        ],
    }
    sub_result = {
        "id": "call_sub_t",
        "role": "tool",
        "toolCallId": "call_sub_t",
        "content": "2026-10-19T12:00:00+00:00",
    }
    messages: list[dict[str, Any]] = [
        {"id": turn1_ids["user"], "role": "user", "content": "Delegate the time."},
        parent,
        {"id": turn1_ids["task_result"], "role": "tool", "toolCallId": "call_task", "content": "Noon."},
    ]
    if tagged_run is None:
        parent["toolCalls"].append(
            {"id": "call_sub_t", "type": "function", "function": {"name": "get_current_time", "arguments": "{}"}}
        )
        messages.append(sub_result)
    else:
        sub_call = {
            "id": turn1_ids["sub_call"],
            "role": "assistant",
            "content": "",
            "subagentRunId": tagged_run,
            "toolCalls": [
                {"id": "call_sub_t", "type": "function", "function": {"name": "get_current_time", "arguments": "{}"}}
            ],
        }
        messages += [sub_call, {**sub_result, "subagentRunId": tagged_run}]
    messages += [
        {"id": turn1_ids["answer"], "role": "assistant", "content": "Done."},
        {"id": str(uuid.uuid4()), "role": "user", "content": "Thanks. Which timezone?"},
    ]
    return messages


@pytest.mark.parametrize("shape", ["folded", "tagged"])
async def test_next_turn_after_delegation(monkeypatch, memory, shape):
    script = [TASK, tool_call("get_current_time", {}, "call_sub_t"), answer("Noon."), answer("Done."), answer("UTC.")]
    runner, thread_id, events = await delegate(monkeypatch, memory, script)
    snapshot = by_type(events, "MESSAGES_SNAPSHOT")[-1].messages
    main = [m for m in snapshot if getattr(m, "subagent_run_id", None) is None]
    sub = [m for m in snapshot if getattr(m, "subagent_run_id", None) is not None]
    ids = {"user": main[0].id, "parent": main[1].id, "task_result": main[2].id, "answer": main[3].id}
    ids["sub_call"] = next((m.id for m in sub if m.role == "assistant" and m.tool_calls), "sub-call")
    run_id = by_type(events, "SUBAGENT_STARTED")[0].subagent_run_id
    body = run_input(thread_id, messages=_export(ids, tagged_run=run_id if shape == "tagged" else None))
    second = await collect(runner, body)
    assert second[-1].type.value == "RUN_FINISHED", second[-1]
    assert "".join(e.delta for e in second if e.type.value == "TEXT_MESSAGE_CONTENT") == "UTC."
    await assert_answered_once(runner, thread_id)
    state = await runner.adapter.graph.aget_state({"configurable": {"thread_id": thread_key(CALLER.scope, thread_id)}})
    tool_ids = [m.tool_call_id for m in state.values["messages"] if isinstance(m, ToolMessage)]
    assert tool_ids == ["call_task"]  # no subagent result in the main conversation
