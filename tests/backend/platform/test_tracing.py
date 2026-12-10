"""GenAI semconv spans: invoke_agent per run, chat per model call, execute_tool per tool call."""

from __future__ import annotations

import json
import uuid

import pytest
from ag_ui.core import EventType
from langchain_core.tools import tool
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from backend import graph as graph_module
from backend.graph import Profile
from backend.platform import tracing
from backend.platform.threads import thread_key
from tests.conftest import env_settings, fake_settings
from tests.fakes.genai import (
    CALLER,
    INPUT_TOKENS,
    MODEL,
    OUTPUT_TOKENS,
    ScriptedChatModel,
    answer,
    collect,
    make_runner,
    run_input,
    tool_call,
)

PROMPT = "What time is it in Lisbon?"
TOOL_ARG = "Europe/Lisbon"
ANSWER = "It is noon in Lisbon, friend."


def time_script() -> list:
    return [tool_call("get_current_time", {"timezone": TOOL_ARG}, "call_t1"), answer(ANSWER)]


def by_name(finished, prefix: str):
    return [s for s in finished if s.name.startswith(prefix)]


def dump(finished) -> str:
    """Every attribute and event of every span, as text."""
    out = []
    for s in finished:
        out.append(json.dumps(dict(s.attributes), default=str))
        out.append(s.status.description or "")
        for e in s.events:
            out.append(e.name + json.dumps(dict(e.attributes), default=str))
    return "\n".join(out)


async def run_time(monkeypatch, memory, settings=None):
    model = ScriptedChatModel(script=time_script())
    runner = make_runner(monkeypatch, memory, settings or fake_settings(), model)
    thread_id = str(uuid.uuid4())
    events = await collect(runner, run_input(thread_id, PROMPT))
    assert model.streamed == model.calls == 2
    return thread_id, events


async def test_span_tree(monkeypatch, memory, spans):
    thread_id, events = await run_time(monkeypatch, memory)
    assert events[-1].type == EventType.RUN_FINISHED
    finished = spans.get_finished_spans()

    roots = [s for s in finished if s.parent is None]
    assert [s.name for s in roots] == ["invoke_agent assistant"]
    root = roots[0]
    chats = by_name(finished, f"chat {MODEL}")
    tools = by_name(finished, "execute_tool get_current_time")
    assert len(chats) >= 2 and len(tools) == 1
    for s in [*chats, *tools]:
        assert s.context.trace_id == root.context.trace_id
        assert s.parent.span_id == root.context.span_id
    for s in finished:
        assert s.attributes[tracing.OPERATION_NAME] in ("invoke_agent", "chat", "execute_tool")

    assert root.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert root.attributes["gen_ai.agent.name"] == "assistant"
    assert root.attributes["gen_ai.conversation.id"] == thread_id
    assert root.attributes["gen_ai.conversation.id"] != thread_key(CALLER.scope, thread_id)
    assert root.attributes["datarobot.session_id"] == thread_id
    assert root.attributes["gen_ai.provider.name"] == "anthropic"
    assert root.status.status_code == StatusCode.UNSET

    for s in chats:
        assert s.kind == trace.SpanKind.CLIENT
        assert s.attributes["gen_ai.operation.name"] == "chat"
        assert s.attributes["gen_ai.request.model"] == MODEL
        assert s.attributes["gen_ai.response.model"] == MODEL
        assert s.attributes["gen_ai.request.max_tokens"] == 256
        assert s.attributes["gen_ai.usage.input_tokens"] == INPUT_TOKENS
        assert s.attributes["gen_ai.usage.output_tokens"] == OUTPUT_TOKENS
        assert s.attributes["gen_ai.response.id"].startswith("chatcmpl-fake-")
    assert {s.attributes["gen_ai.response.finish_reasons"] for s in chats} == {("tool_calls",), ("stop",)}

    (t,) = tools
    assert t.attributes["gen_ai.operation.name"] == "execute_tool"
    assert t.attributes["gen_ai.tool.name"] == "get_current_time"
    assert t.attributes["gen_ai.tool.call.id"] == "call_t1"
    assert t.attributes["gen_ai.tool.type"] == "function"


# What DataRobot's trace view and dragent read; a rename breaks the view with no other test failing.
RUN_SPAN_KEYS = {
    "gen_ai.operation.name",
    "gen_ai.agent.name",
    "gen_ai.conversation.id",
    "gen_ai.provider.name",
    "datarobot.session_id",
    "datarobot.llm_gateway",
}
TOOL_SPAN_KEYS = {
    "gen_ai.operation.name",
    "gen_ai.agent.name",
    "gen_ai.tool.name",
    "gen_ai.tool.call.id",
    "gen_ai.tool.type",
}
CONTENT_RUN_KEYS = {"gen_ai.prompt", "gen_ai.completion"}
CONTENT_TOOL_KEYS = {"gen_ai.tool.call.arguments", "gen_ai.tool.call.result"}


@pytest.mark.parametrize("capture", [False, True])
async def test_attribute_contract(monkeypatch, memory, spans, capture):
    if capture:
        monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")
    thread_id, _ = await run_time(monkeypatch, memory, env_settings() if capture else None)
    finished = spans.get_finished_spans()
    (root,) = by_name(finished, "invoke_agent")
    (t,) = by_name(finished, "execute_tool ")
    assert set(root.attributes) == RUN_SPAN_KEYS | (CONTENT_RUN_KEYS if capture else set())
    assert set(t.attributes) == TOOL_SPAN_KEYS | (CONTENT_TOOL_KEYS if capture else set())
    assert root.attributes["datarobot.session_id"] == thread_id
    assert t.attributes["gen_ai.agent.name"] == root.attributes["gen_ai.agent.name"]
    if capture:
        assert root.attributes["gen_ai.prompt"] == PROMPT
        assert root.attributes["gen_ai.completion"] == ANSWER


@pytest.mark.parametrize(
    "overrides, gateway",
    [
        ({"llm_workload_id": None, "llm_base_url": None}, True),
        ({"llm_workload_id": "wl-1", "llm_base_url": None}, False),
        ({"llm_workload_id": None, "llm_base_url": "https://llm.example/v1"}, False),
    ],
)
async def test_llm_gateway_attribute(monkeypatch, memory, spans, overrides, gateway):
    await run_time(monkeypatch, memory, fake_settings(**overrides))
    finished = spans.get_finished_spans()
    for s in [*by_name(finished, "invoke_agent"), *by_name(finished, "chat ")]:
        assert s.attributes[tracing.LLM_GATEWAY] is gateway


async def test_no_content_by_default(monkeypatch, memory, spans):
    _, events = await run_time(monkeypatch, memory)
    result = next(e.content for e in events if e.type == EventType.TOOL_CALL_RESULT)
    text = dump(spans.get_finished_spans())
    for secret in (PROMPT, ANSWER, "noon", TOOL_ARG, "Lisbon", result):
        assert secret not in text
    assert "gen_ai.input.messages" not in text and "gen_ai.tool.call.arguments" not in text


async def test_content_capture_on(monkeypatch, memory, spans):
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")
    _, events = await run_time(monkeypatch, memory, env_settings())
    result = next(e.content for e in events if e.type == EventType.TOOL_CALL_RESULT)
    finished = spans.get_finished_spans()
    chats = by_name(finished, "chat ")
    assert PROMPT in chats[0].attributes["gen_ai.input.messages"]
    assert "get_current_time" in chats[0].attributes["gen_ai.output.messages"]
    prompt = graph_module.get_profile("default").instructions  # agent/prompt.md
    assert prompt.splitlines()[0] in chats[0].attributes["gen_ai.system_instructions"]
    assert ANSWER in chats[-1].attributes["gen_ai.output.messages"]
    (t,) = by_name(finished, "execute_tool ")
    assert json.loads(t.attributes["gen_ai.tool.call.arguments"]) == {"timezone": TOOL_ARG}
    assert t.attributes["gen_ai.tool.call.result"] == result


def failed_runs(reader) -> list:
    data = reader.get_metrics_data()
    points = []
    for rm in data.resource_metrics if data else []:
        for sm in rm.scope_metrics:
            for m in sm.metrics:
                if m.name == "agent.runs.failed":
                    points += [(dict(p.attributes), p.value) for p in m.data.data_points]
    return points


async def test_model_error(monkeypatch, memory, spans, metric_reader):
    model = ScriptedChatModel(script=[RuntimeError("gateway said: " + PROMPT)])
    runner = make_runner(monkeypatch, memory, fake_settings(), model)
    events = await collect(runner, run_input(str(uuid.uuid4()), PROMPT))
    assert events[-1].type == EventType.RUN_ERROR

    finished = spans.get_finished_spans()
    (root,) = by_name(finished, "invoke_agent")
    (chat,) = by_name(finished, "chat ")
    assert chat.status.status_code == StatusCode.ERROR
    assert chat.attributes["error.type"] == "RuntimeError"
    assert root.status.status_code == StatusCode.ERROR
    # ag-ui turns the exception into RUN_ERROR, which the runner counts as "run_error".
    assert root.attributes["error.type"] == "run_error"
    assert failed_runs(metric_reader) == [({"error.type": "run_error"}, 1)]
    assert PROMPT not in dump(finished)  # no exception message with capture off


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order."""
    raise ValueError(f"unknown order {order_id}")


@pytest.fixture
def order_profile(monkeypatch):
    """AGENT_PROFILE=default with only lookup_order (PROFILES holds factories; get_profile caches)."""
    graph_module.get_profile.cache_clear()
    monkeypatch.setitem(graph_module.PROFILES, "default", lambda: Profile("You help.", [lookup_order]))
    yield
    graph_module.get_profile.cache_clear()


async def test_tool_error(monkeypatch, memory, spans, metric_reader, order_profile):
    model = ScriptedChatModel(script=[tool_call("lookup_order", {"order_id": "SECRET-42"}, "call_o1"), answer("ok")])
    runner = make_runner(monkeypatch, memory, fake_settings(), model)
    events = await collect(runner, run_input(str(uuid.uuid4()), "Where is my order?"))
    assert events[-1].type == EventType.RUN_ERROR

    finished = spans.get_finished_spans()
    (root,) = by_name(finished, "invoke_agent")
    (t,) = by_name(finished, "execute_tool lookup_order")
    assert t.parent.span_id == root.context.span_id
    assert t.status.status_code == StatusCode.ERROR and t.attributes["error.type"] == "ValueError"
    assert root.status.status_code == StatusCode.ERROR and root.attributes["error.type"] == "run_error"
    assert failed_runs(metric_reader) == [({"error.type": "run_error"}, 1)]
    assert "SECRET-42" not in dump(finished)  # the exception message carries the argument


async def test_tool_error_recorded_with_capture(monkeypatch, memory, spans, order_profile):
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")
    model = ScriptedChatModel(script=[tool_call("lookup_order", {"order_id": "SECRET-42"}, "call_o1"), answer("ok")])
    runner = make_runner(monkeypatch, memory, env_settings(), model)
    await collect(runner, run_input(str(uuid.uuid4()), "Where is my order?"))
    (t,) = by_name(spans.get_finished_spans(), "execute_tool lookup_order")
    assert [e.name for e in t.events] == ["exception"]


async def test_unknown_tool_gets_an_error_span(monkeypatch, memory, spans):
    """A hallucinated tool name never reaches a tool (no tool callback), but keeps its span."""
    model = ScriptedChatModel(script=[tool_call("no_such_tool", {"q": "x"}, "call_x"), answer("ok")])
    runner = make_runner(monkeypatch, memory, fake_settings(), model)
    await collect(runner, run_input(str(uuid.uuid4()), "Hi"))
    finished = spans.get_finished_spans()
    (root,) = by_name(finished, "invoke_agent")
    (t,) = by_name(finished, "execute_tool no_such_tool")
    assert t.parent.span_id == root.context.span_id and t.attributes["gen_ai.tool.call.id"] == "call_x"
    assert t.status.status_code == StatusCode.ERROR and t.attributes["error.type"] == "tool_error"


@pytest.mark.parametrize("visibility", ["attributed", "inline"])  # the default flipped to attributed in 1a'
async def test_hitl_resume(monkeypatch, memory, spans, visibility):
    model = ScriptedChatModel(
        script=[tool_call("send_message", {"to": "ada@example.com", "body": "green"}, "call_s1"), answer("Sent.")]
    )
    runner = make_runner(monkeypatch, memory, fake_settings(subagent_visibility=visibility), model)
    thread_id = str(uuid.uuid4())

    first = await collect(runner, run_input(thread_id, "Tell ada the build is green."))
    interrupts = first[-1].outcome.interrupts
    assert interrupts
    run1 = spans.get_finished_spans()
    assert not by_name(run1, "execute_tool send_message")
    spans.clear()

    resume = [{"interruptId": i.id, "status": "resolved", "payload": {"approved": True}} for i in interrupts]
    second = await collect(runner, run_input(thread_id, resume=resume))
    assert any(e.type == EventType.TOOL_CALL_RESULT and "Message sent" in e.content for e in second)
    run2 = spans.get_finished_spans()

    (root1,) = by_name(run1, "invoke_agent")
    (root2,) = by_name(run2, "invoke_agent")
    assert root1.attributes["gen_ai.conversation.id"] == root2.attributes["gen_ai.conversation.id"] == thread_id
    # Both traces of one chat share its DataRobot session.
    assert root1.attributes["datarobot.session_id"] == root2.attributes["datarobot.session_id"] == thread_id
    assert root1.context.trace_id != root2.context.trace_id
    assert root1.status.status_code == root2.status.status_code == StatusCode.UNSET
    (send,) = by_name(run2, "execute_tool send_message")
    assert send.context.trace_id == root2.context.trace_id and send.parent.span_id == root2.context.span_id


def delegate_script(*sub: object) -> list:
    """task(general-purpose) -> the subagent's scripted calls -> the main agent's answer."""
    return [
        tool_call("task", {"description": "Say hi", "subagent_type": "general-purpose"}, "call_task"),
        *(sub or [answer("hi")]),
        answer("Done."),
    ]


async def test_task_subagent_nests(monkeypatch, memory, spans):
    model = ScriptedChatModel(script=delegate_script())
    runner = make_runner(monkeypatch, memory, fake_settings(), model)
    await collect(runner, run_input(str(uuid.uuid4()), "Delegate a greeting."))
    assert model.calls == 3
    finished = spans.get_finished_spans()
    (root,) = by_name(finished, "invoke_agent")
    (task,) = by_name(finished, "execute_tool task")
    assert task.parent.span_id == root.context.span_id
    # The runner's callbacks reach the general-purpose subagent:
    # two main-agent chat spans under invoke_agent, one subagent chat span under the task.
    chats = by_name(finished, "chat ")
    assert len(chats) == 3
    assert len([s for s in chats if s.parent.span_id == root.context.span_id]) == 2
    (sub,) = [s for s in chats if s.parent.span_id == task.context.span_id]
    assert {s.context.trace_id for s in finished} == {root.context.trace_id}
    assert sub.attributes["gen_ai.usage.input_tokens"] == INPUT_TOKENS
    assert sub.attributes["gen_ai.usage.output_tokens"] == OUTPUT_TOKENS
    assert sub.attributes["gen_ai.response.finish_reasons"] == ("stop",)


async def test_gp_subagent_tool_nests(monkeypatch, memory, spans):
    model = ScriptedChatModel(
        script=delegate_script(tool_call("get_current_time", {"timezone": "UTC"}, "call_sub_t"), answer("noon"))
    )
    runner = make_runner(monkeypatch, memory, fake_settings(), model)
    await collect(runner, run_input(str(uuid.uuid4()), "Delegate the time."))
    assert model.calls == 4
    finished = spans.get_finished_spans()
    (root,) = by_name(finished, "invoke_agent")
    (task,) = by_name(finished, "execute_tool task")
    (t,) = by_name(finished, "execute_tool get_current_time")
    assert t.parent.span_id == task.context.span_id
    assert t.attributes["gen_ai.tool.call.id"] == "call_sub_t"
    assert {s.context.trace_id for s in finished} == {root.context.trace_id}
    sub_chats = [s for s in by_name(finished, "chat ") if s.parent.span_id == task.context.span_id]
    assert len(sub_chats) == 2


async def test_subagent_content_capture(monkeypatch, memory, spans):
    # The same handler (and so the same capture flag) sees the subagent's calls.
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")
    runner = make_runner(monkeypatch, memory, env_settings(), ScriptedChatModel(script=delegate_script()))
    await collect(runner, run_input(str(uuid.uuid4()), "Delegate a greeting."))
    finished = spans.get_finished_spans()
    (task,) = by_name(finished, "execute_tool task")
    (sub,) = [s for s in by_name(finished, "chat ") if s.parent.span_id == task.context.span_id]
    assert "Say hi" in sub.attributes["gen_ai.input.messages"]
    assert "hi" in sub.attributes["gen_ai.output.messages"]


@pytest.mark.parametrize("delegate", [False, True], ids=["main", "delegating"])
async def test_tracing_adds_no_memory_calls(monkeypatch, memory, fake, spans, delegate):
    def script():
        if delegate:
            return delegate_script(tool_call("get_current_time", {"timezone": "UTC"}, "c"), answer("now"))
        return [tool_call("get_current_time", {"timezone": "UTC"}, "c"), answer("now")]

    real_tracer = tracing._tracer
    monkeypatch.setattr(tracing, "_tracer", trace.NoOpTracer())
    runner = make_runner(monkeypatch, memory, fake_settings(), ScriptedChatModel(script=script()))
    await collect(runner, run_input(str(uuid.uuid4()), "time?"))
    baseline = dict(fake.calls)
    assert not spans.get_finished_spans()
    fake.reset_calls()

    monkeypatch.setattr(tracing, "_tracer", real_tracer)
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")
    runner = make_runner(monkeypatch, memory, fake_settings(), ScriptedChatModel(script=script()))
    await collect(runner, run_input(str(uuid.uuid4()), "time?"))
    assert spans.get_finished_spans()
    assert dict(fake.calls) == baseline


def test_provider_name():
    assert tracing.provider_name("anthropic/claude-haiku-4-5") == "anthropic"
    assert tracing.provider_name("gpt-4o") == tracing.DEFAULT_PROVIDER
    assert tracing.provider_name(None) == tracing.DEFAULT_PROVIDER
