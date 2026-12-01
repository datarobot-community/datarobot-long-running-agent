"""GenAI spans and metrics for a custom graph (a plain ``StateGraph``, no deep agent and no
middleware) run through ``AgentRunner.run``: the runner's callbacks trace any graph."""

from __future__ import annotations

import json
import uuid

from ag_ui.core import EventType
from langchain_core.tools import tool
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from tests.conftest import fake_settings
from tests.fakes.genai import (
    INPUT_TOKENS,
    MODEL,
    OUTPUT_TOKENS,
    ScriptedChatModel,
    answer,
    collect,
    custom_runner,
    run_input,
    tool_call,
)

PROMPT = "What time is it in Lisbon?"


@tool
def get_current_time(timezone: str = "UTC") -> str:
    """The current time in a timezone."""
    return f"12:00 in {timezone}"


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order."""
    raise ValueError(f"unknown order {order_id}")


def by_name(finished, prefix: str):
    return [s for s in finished if s.name.startswith(prefix)]


def collected(reader) -> dict[str, object]:
    data = reader.get_metrics_data()
    return {m.name: m for rm in data.resource_metrics for sm in rm.scope_metrics for m in sm.metrics}


async def run_custom(memory, script, tools=(get_current_time,)):
    model = ScriptedChatModel(script=script)
    runner = custom_runner(memory, fake_settings(), model, list(tools))
    thread_id = str(uuid.uuid4())
    events = await collect(runner, run_input(thread_id, PROMPT))
    return model, thread_id, events


async def test_custom_graph_span_tree(memory, spans, metric_reader):
    script = [tool_call("get_current_time", {"timezone": "Europe/Lisbon"}, "call_t1"), answer("Noon.")]
    model, thread_id, events = await run_custom(memory, script)
    assert events[-1].type == EventType.RUN_FINISHED
    assert model.streamed == model.calls == 2
    finished = spans.get_finished_spans()

    (root,) = [s for s in finished if s.parent is None]
    assert root.name == "invoke_agent custom"
    assert root.attributes["gen_ai.conversation.id"] == thread_id
    assert root.status.status_code == StatusCode.UNSET
    chats = by_name(finished, f"chat {MODEL}")
    (t,) = by_name(finished, "execute_tool get_current_time")
    assert len(chats) == 2
    for s in [*chats, t]:
        assert s.context.trace_id == root.context.trace_id
        assert s.parent.span_id == root.context.span_id
    for s in chats:
        assert s.kind == trace.SpanKind.CLIENT
        assert s.attributes["gen_ai.operation.name"] == "chat"
        assert s.attributes["gen_ai.request.model"] == s.attributes["gen_ai.response.model"] == MODEL
        assert s.attributes["gen_ai.request.max_tokens"] == 256
        assert s.attributes["gen_ai.usage.input_tokens"] == INPUT_TOKENS
        assert s.attributes["gen_ai.usage.output_tokens"] == OUTPUT_TOKENS
        assert s.attributes["gen_ai.response.id"].startswith("chatcmpl-fake-")
        assert "gen_ai.input.messages" not in s.attributes  # capture is off by default
    assert {s.attributes["gen_ai.response.finish_reasons"] for s in chats} == {("tool_calls",), ("stop",)}
    assert t.attributes["gen_ai.tool.name"] == "get_current_time"
    assert t.attributes["gen_ai.tool.call.id"] == "call_t1"
    assert t.attributes["gen_ai.tool.type"] == "function"
    assert "gen_ai.tool.call.arguments" not in t.attributes

    got = collected(metric_reader)
    usage = {p.attributes["gen_ai.token.type"]: p for p in got["gen_ai.client.token.usage"].data.data_points}
    assert usage["input"].count == usage["output"].count == 2
    assert usage["input"].sum == 2 * INPUT_TOKENS and usage["output"].sum == 2 * OUTPUT_TOKENS
    (duration,) = got["gen_ai.client.operation.duration"].data.data_points
    assert duration.count == 2


async def test_custom_graph_content_capture(monkeypatch, memory, spans):
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")
    script = [tool_call("get_current_time", {"timezone": "Europe/Lisbon"}, "call_t1"), answer("Noon.")]
    await run_custom(memory, script)
    finished = spans.get_finished_spans()
    chats = by_name(finished, "chat ")
    assert PROMPT in chats[0].attributes["gen_ai.input.messages"]
    assert "gen_ai.system_instructions" not in chats[0].attributes  # no system message
    assert "get_current_time" in chats[0].attributes["gen_ai.output.messages"]
    assert "Noon." in chats[-1].attributes["gen_ai.output.messages"]
    (t,) = by_name(finished, "execute_tool ")
    assert json.loads(t.attributes["gen_ai.tool.call.arguments"]) == {"timezone": "Europe/Lisbon"}
    assert t.attributes["gen_ai.tool.call.result"] == "12:00 in Europe/Lisbon"


async def test_custom_graph_tool_error(memory, spans):
    script = [tool_call("lookup_order", {"order_id": "SECRET-42"}, "call_o1"), answer("ok")]
    _, _, events = await run_custom(memory, script, tools=(lookup_order,))
    finished = spans.get_finished_spans()
    (root,) = by_name(finished, "invoke_agent")
    (t,) = by_name(finished, "execute_tool lookup_order")
    assert t.parent.span_id == root.context.span_id
    assert t.status.status_code == StatusCode.ERROR and t.attributes["error.type"] == "ValueError"
    assert not t.events  # no exception message with capture off
    assert events[-1].type == EventType.RUN_ERROR
    assert root.attributes["error.type"] == "run_error"
