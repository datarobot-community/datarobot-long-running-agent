"""A scripted, streaming fake chat model and a runner assembled like ``factory.build_services``.

The fake streams like ``ChatOpenAI(stream_usage=True)`` through the gateway: text arrives in
chunks and ``usage_metadata`` + ``response_metadata`` arrive on the last chunk.
"""

from __future__ import annotations

import itertools
import json
import uuid
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ag_ui.core import BaseEvent, RunAgentInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from backend import graph as graph_module
from backend.extensions import Extensions
from backend.platform.checkpointer import MemoryCheckpointStore
from backend.platform.doc_store import MemoryDocStore
from backend.platform.identity import Caller, scope_for
from backend.platform.threads import MemoryThreadStore
from backend.platform.tracing import provider_name
from backend.server.agui import AgentAdapter
from backend.server.interrupts import ToolApprovalHandler
from backend.server.runs import AgentRunner

MODEL = "anthropic/fake-model"
INPUT_TOKENS = 11
OUTPUT_TOKENS = 7
_ids = itertools.count(1)


def tool_call(name: str, args: dict[str, Any], call_id: str | None = None) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id or f"call_{name}"}])


def answer(text: str) -> AIMessage:
    return AIMessage(content=text)


class ScriptedChatModel(BaseChatModel):
    """Answers each call with the next scripted AIMessage (or raises it, if an exception)."""

    script: list[Any]
    model_name: str = MODEL
    max_tokens: int | None = 256
    calls: int = 0
    streamed: int = 0  # calls served through _astream, the path ag-ui drives in production

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:
        return self

    def _next(self) -> AIMessage:
        item = self.script[self.calls]
        self.calls += 1
        if isinstance(item, BaseException):
            raise item
        return item

    def _chunks(self) -> Iterator[ChatGenerationChunk]:
        message = self._next()
        response_id = f"chatcmpl-fake-{next(_ids)}"
        text = message.content if isinstance(message.content, str) else ""
        pieces = [text[: len(text) // 2], text[len(text) // 2 :]] if text else []
        for piece in pieces:
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece, id=response_id))
        finish = "tool_calls" if message.tool_calls else "stop"
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                id=response_id,
                tool_call_chunks=[
                    {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                    for i, c in enumerate(message.tool_calls)
                ],
                usage_metadata={
                    "input_tokens": INPUT_TOKENS,
                    "output_tokens": OUTPUT_TOKENS,
                    "total_tokens": INPUT_TOKENS + OUTPUT_TOKENS,
                },
                response_metadata={"model_name": self.model_name, "finish_reason": finish},
                chunk_position="last",
            )
        )

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        chunk = None
        for c in self._chunks():
            chunk = c if chunk is None else chunk + c
        assert chunk is not None
        message = AIMessage(
            **{
                k: v
                for k, v in chunk.message.model_dump().items()
                if k not in ("type", "tool_call_chunks", "chunk_position")
            }
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any
    ) -> Iterator[ChatGenerationChunk]:
        for chunk in self._chunks():
            if run_manager and chunk.message.content:
                run_manager.on_llm_new_token(chunk.message.content, chunk=chunk)
            yield chunk

    async def _astream(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        self.streamed += 1
        for chunk in self._chunks():
            if run_manager and chunk.message.content:
                await run_manager.on_llm_new_token(chunk.message.content, chunk=chunk)
            yield chunk


def make_runner(
    monkeypatch, memory, settings, model: ScriptedChatModel, extensions: Extensions | None = None
) -> AgentRunner:
    """The runner ``factory.build_services`` builds, over ``memory`` and the scripted model."""
    monkeypatch.setattr(graph_module, "build_model", lambda _settings: model)
    threads = MemoryThreadStore(memory)
    checkpointer = MemoryCheckpointStore(memory, cached_threads=settings.cached_threads)
    extensions = extensions or Extensions()
    graph = graph_module.build_graph(settings, checkpointer, extensions, MemoryDocStore(memory))
    adapter = AgentAdapter(
        name=graph_module.AGENT_NAME,
        graph=graph,
        config=graph.config,
        interrupt_handlers=[ToolApprovalHandler(), *extensions.interrupt_handlers],
        enable_legacy_on_interrupt_event=False,
        emit_interrupt_outcome=True,
        emit_raw_events=False,
        subagent_visibility=settings.subagent_visibility,
    )
    return AgentRunner(
        adapter,
        threads,
        checkpointer,
        agent_name=graph_module.AGENT_NAME,
        provider=provider_name(graph_module.llm_endpoint(settings).model),
        llm_gateway=graph_module.llm_endpoint(settings).gateway,
        capture_content=settings.otel_capture_message_content,
    )


CALLER = Caller(user="ada", scope=scope_for("ada"))


def run_input(thread_id: str, text: str | None = None, **extra: Any) -> RunAgentInput:
    messages = [{"id": str(uuid.uuid4()), "role": "user", "content": text}] if text else []
    return RunAgentInput.model_validate(
        {
            "threadId": thread_id,
            "runId": str(uuid.uuid4()),
            "messages": messages,
            "tools": [],
            "context": [],
            "state": {},
            "forwardedProps": {},
            **extra,
        }
    )


async def collect(runner: AgentRunner, data: RunAgentInput, caller: Caller = CALLER) -> list[BaseEvent]:
    return [event async for event in runner.run(caller, data)]


def custom_graph(model: BaseChatModel, tools: list[Any], checkpointer: Any = None) -> Any:
    """A plain ``StateGraph``, not a deep agent: a model node and a ``ToolNode``, with no
    middleware anywhere. Its nodes run sync under ``invoke`` and async under ``astream``."""
    from langchain_core.runnables import RunnableLambda
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    bound = model.bind_tools(tools)

    def call(state: MessagesState) -> dict[str, Any]:
        return {"messages": [bound.invoke(state["messages"])]}

    async def acall(state: MessagesState) -> dict[str, Any]:
        return {"messages": [await bound.ainvoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("model", RunnableLambda(call, afunc=acall, name="model"))
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", tools_condition)
    builder.add_edge("tools", "model")
    return builder.compile(checkpointer=checkpointer, name="custom")


def custom_runner(memory, settings, model: BaseChatModel, tools: list[Any]) -> AgentRunner:
    """``AgentRunner`` over ``custom_graph``, wired like ``factory.build_services`` but with no
    ``graph_factory`` contract: any compiled graph the adapter can serve."""
    checkpointer = MemoryCheckpointStore(memory, cached_threads=settings.cached_threads)
    adapter = AgentAdapter(
        name="custom",
        graph=custom_graph(model, tools, checkpointer),
        enable_legacy_on_interrupt_event=False,
        emit_interrupt_outcome=True,
        emit_raw_events=False,
    )
    return AgentRunner(
        adapter,
        MemoryThreadStore(memory),
        checkpointer,
        agent_name="custom",
        provider=provider_name(graph_module.llm_endpoint(settings).model),
        llm_gateway=graph_module.llm_endpoint(settings).gateway,
        capture_content=settings.otel_capture_message_content,
    )
