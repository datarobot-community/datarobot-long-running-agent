"""GenAITracingCallbacks under the sync callback manager (``graph.invoke``), and its edges:
untraced runs and spans left open by an abandoned stream."""

from __future__ import annotations

import uuid

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import ToolException, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt
from opentelemetry.trace import StatusCode

from backend.platform import tracing
from backend.platform.tracing import GenAITracingCallbacks
from tests.fakes.genai import MODEL, ScriptedChatModel, answer, custom_graph, tool_call


@tool
def get_current_time(timezone: str = "UTC") -> str:
    """The current time in a timezone."""
    return f"secret result for {timezone}"


@tool
def flaky(query: str) -> str:
    """Fails softly."""
    raise ToolException("bad")


flaky.handle_tool_error = True  # an error ToolMessage, not an exception


@tool
def ask(question: str) -> str:
    """Asks the user."""
    return interrupt(question)


def run_sync(script, tools, capture=False, checkpointer=None, history=()):
    root = tracing.invoke_agent_span("custom", "conv", None)
    handler = GenAITracingCallbacks(root, capture)
    graph = custom_graph(ScriptedChatModel(script=script), tools, checkpointer)
    config = {"callbacks": [handler], "configurable": {"thread_id": str(uuid.uuid4())}}
    try:
        graph.invoke({"messages": [*history, HumanMessage("secret prompt")]}, config)
    finally:
        handler.close()
        root.end()
    return root


async def run_async(script, tools, capture=False):
    root = tracing.invoke_agent_span("custom", "conv", None)
    handler = GenAITracingCallbacks(root, capture)
    graph = custom_graph(ScriptedChatModel(script=script), tools)
    try:
        await graph.ainvoke({"messages": [HumanMessage("secret prompt")]}, {"callbacks": [handler]})
    finally:
        handler.close()
        root.end()
    return root


def test_sync_model_and_tool_calls(spans):
    root = run_sync(
        [tool_call("get_current_time", {"timezone": "secret-arg"}, "call_1"), answer("secret answer")],
        [get_current_time],
    )
    finished = spans.get_finished_spans()
    chats = [s for s in finished if s.name == f"chat {MODEL}"]
    (t,) = [s for s in finished if s.name == "execute_tool get_current_time"]
    assert len(chats) == 2
    for s in [*chats, t]:
        assert s.parent.span_id == root.context.span_id
    assert chats[0].attributes["gen_ai.usage.input_tokens"] == 11
    assert chats[0].attributes["gen_ai.response.id"].startswith("chatcmpl-fake-")
    assert t.attributes["gen_ai.tool.call.id"] == "call_1"
    assert t.status.status_code == StatusCode.UNSET
    assert "secret" not in str([dict(s.attributes) for s in finished])


def test_sync_model_call_error(spans):
    with pytest.raises(TimeoutError):
        run_sync([TimeoutError("secret prompt echoed")], [get_current_time])
    (span,) = [s for s in spans.get_finished_spans() if s.name.startswith("chat ")]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "TimeoutError"
    assert not span.events


def test_sync_tool_error_message_and_interrupt(spans):
    run_sync([tool_call("flaky", {"query": "secret-arg"}, "call_1"), answer("ok")], [flaky], capture=True)
    run_sync([tool_call("ask", {"question": "q?"}, "call_2")], [ask], checkpointer=InMemorySaver())
    finished = spans.get_finished_spans()
    (errored,) = [s for s in finished if s.name == "execute_tool flaky"]
    (interrupted,) = [s for s in finished if s.name == "execute_tool ask"]
    assert errored.attributes["error.type"] == "tool_error" and errored.status.status_code == StatusCode.ERROR
    assert errored.attributes["gen_ai.tool.call.arguments"] == '{"query": "secret-arg"}'
    assert errored.attributes["gen_ai.tool.call.result"] == "bad"
    assert interrupted.status.status_code == StatusCode.UNSET and "error.type" not in interrupted.attributes


def test_untraced_tag_skips_the_run(spans):
    root = tracing.invoke_agent_span("custom", "conv", None)
    handler = GenAITracingCallbacks(root)
    relay = GenericFakeChatModel(messages=iter([AIMessage("relayed")]))
    relay.invoke([], config={"callbacks": [handler], "tags": [tracing.UNTRACED_TAG]})
    assert not spans.get_finished_spans()
    GenericFakeChatModel(messages=iter([AIMessage("real")])).invoke([], config={"callbacks": [handler]})
    (chat,) = spans.get_finished_spans()
    assert chat.name.startswith("chat ") and chat.parent.span_id == root.context.span_id


def test_close_cancels_spans_left_open(spans):
    root = tracing.invoke_agent_span("custom", "conv", None)
    handler = GenAITracingCallbacks(root)
    run_id = uuid.uuid4()
    handler.on_tool_start({"name": "slow"}, "{}", run_id=run_id, inputs={}, tool_call_id="call_1")
    assert not spans.get_finished_spans()
    handler.close()
    (span,) = spans.get_finished_spans()
    assert span.name == "execute_tool slow" and span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "CancelledError"
    handler.on_tool_end("late", run_id=run_id)  # an end after close is ignored
    # A task still unwinding after the run ended starts no span under the ended root.
    late = uuid.uuid4()
    handler.on_tool_start({"name": "late"}, "{}", run_id=late, inputs={}, tool_call_id="call_2")
    handler.on_tool_end("done", run_id=late)
    assert len(spans.get_finished_spans()) == 1


def tool_call_pair() -> AIMessage:
    """One model turn with a call to an unknown tool and a call whose args fail the schema."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "no_such_tool", "args": {"x": 1}, "id": "call_unknown"},
            {"name": "get_current_time", "args": {"timezone": 5}, "id": "call_invalid"},  # not a str
        ],
    )


def assert_rejected_calls(spans, root):
    """Both calls end as ``tool_error``, like the error ToolMessage the model gets back: one
    never reached a tool (no tool callback), the other failed validation inside it."""
    finished = spans.get_finished_spans()
    (unknown,) = [s for s in finished if s.name == "execute_tool no_such_tool"]
    (invalid,) = [s for s in finished if s.name == "execute_tool get_current_time"]
    for span, call_id in ((unknown, "call_unknown"), (invalid, "call_invalid")):
        assert span.parent.span_id == root.context.span_id
        assert span.attributes["gen_ai.tool.call.id"] == call_id
        assert span.attributes["error.type"] == "tool_error" and span.status.status_code == StatusCode.ERROR
    assert "gen_ai.tool.call.arguments" not in unknown.attributes
    assert "no_such_tool is not a valid tool" in unknown.attributes["gen_ai.tool.call.result"]
    assert len([s for s in finished if s.name.startswith("execute_tool ")]) == 2


def test_sync_unknown_tool_and_invalid_args(spans):
    root = run_sync([tool_call_pair(), answer("ok")], [get_current_time], capture=True)
    assert_rejected_calls(spans, root)


async def test_async_unknown_tool_and_invalid_args(spans):
    root = await run_async([tool_call_pair(), answer("ok")], [get_current_time], capture=True)
    assert_rejected_calls(spans, root)


def test_error_tool_messages_in_history_get_no_span(spans):
    """An error ToolMessage from an earlier turn is in the graph's output state, not a ToolNode's."""
    history = [
        HumanMessage("earlier"),
        AIMessage("", tool_calls=[{"name": "gone", "args": {}, "id": "call_old", "type": "tool_call"}]),
        ToolMessage("Error: gone is not a valid tool", tool_call_id="call_old", name="gone", status="error"),
        AIMessage("sorry"),
    ]
    run_sync([answer("ok")], [get_current_time], history=history)
    assert not [s for s in spans.get_finished_spans() if s.name.startswith("execute_tool ")]
