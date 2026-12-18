"""OpenTelemetry GenAI spans: ``invoke_agent`` per run, ``chat {model}`` per model call and
``execute_tool {tool}`` per tool call, following the OTel GenAI semantic conventions.

Mechanics only (no app or plugin imports beyond ``telemetry``): ``AgentRunner.run`` wraps
each run with ``invoke_agent_span`` + ``bind`` + ``finish_invoke_agent``, and puts a
``GenAITracingCallbacks`` handler in the run's config, so every model and tool call in the
graph gets a span, whatever the graph is. Spans go to the global tracer provider, which
``telemetry.configure`` installs only when ``OTEL_TRACES_ENABLED`` is set; until then every
call here is a no-op on the API's proxy tracer.

It is a callback handler rather than an instrumentor because the semconv's reference
instrumentations don't cover LangGraph, and it keeps the dependency set unchanged.

Message content (prompts, completions, tool arguments and results) is recorded only when
``capture_content`` is on (``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT``). With it
off, exceptions are reduced to their type: their messages can echo tool arguments or prompts.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextvars import ContextVar
from typing import Any, override
from uuid import UUID

from datarobot_opentelemetry.semconv.traces import SpanAttributes
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from pydantic import ValidationError

from . import telemetry

# --- Semconv names, in one place, from datarobot-opentelemetry's SpanAttributes where it has
# them. A switch to an older revision (gen_ai.system, gen_ai.usage.prompt_tokens/completion_tokens)
# only touches this block. ---
OP_INVOKE_AGENT = "invoke_agent"
OP_CHAT = "chat"
OP_EXECUTE_TOOL = "execute_tool"

OPERATION_NAME = SpanAttributes.GEN_AI_OPERATION_NAME
AGENT_NAME = SpanAttributes.GEN_AI_AGENT_NAME
CONVERSATION_ID = SpanAttributes.GEN_AI_CONVERSATION_ID
# DataRobot groups a chat's traces by this: one session per thread, so it equals CONVERSATION_ID.
SESSION_ID = SpanAttributes.DATAROBOT_SESSION_ID
PROVIDER_NAME = SpanAttributes.GEN_AI_PROVIDER_NAME
REQUEST_MODEL = SpanAttributes.GEN_AI_REQUEST_MODEL
REQUEST_MAX_TOKENS = SpanAttributes.GEN_AI_REQUEST_MAX_TOKENS
RESPONSE_MODEL = SpanAttributes.GEN_AI_RESPONSE_MODEL
RESPONSE_ID = SpanAttributes.GEN_AI_RESPONSE_ID
RESPONSE_FINISH_REASONS = SpanAttributes.GEN_AI_RESPONSE_FINISH_REASONS
USAGE_INPUT_TOKENS = SpanAttributes.GEN_AI_USAGE_INPUT_TOKENS
USAGE_OUTPUT_TOKENS = SpanAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
# Metric attribute, not in SpanAttributes.
TOKEN_TYPE = "gen_ai.token.type"
TOOL_NAME = SpanAttributes.GEN_AI_TOOL_NAME
TOOL_CALL_ID = SpanAttributes.GEN_AI_TOOL_CALL_ID
TOOL_TYPE = SpanAttributes.GEN_AI_TOOL_TYPE
TOOL_CALL_ARGUMENTS = SpanAttributes.GEN_AI_TOOL_CALL_ARGUMENTS
TOOL_CALL_RESULT = SpanAttributes.GEN_AI_TOOL_CALL_RESULT
INPUT_MESSAGES = SpanAttributes.GEN_AI_INPUT_MESSAGES
OUTPUT_MESSAGES = SpanAttributes.GEN_AI_OUTPUT_MESSAGES
SYSTEM_INSTRUCTIONS = SpanAttributes.GEN_AI_SYSTEM_INSTRUCTIONS
ERROR_TYPE = SpanAttributes.ERROR_TYPE
# Not semconv: what DataRobot's trace table reads for its Prompt and Completion columns, as
# datarobot-genai's dragent sends them. Both are content (see capture_content).
PROMPT = "gen_ai.prompt"
COMPLETION = "gen_ai.completion"
# Not semconv: true when the agent's model calls go through the DataRobot LLM Gateway, false for
# an LLM workload or LLM_BASE_URL.
LLM_GATEWAY = "datarobot.llm_gateway"
# Not semconv: a run that pauses and resumes. Each segment is its own trace; a
# resume links to the first segment's invoke_agent span.
RUN_PARKED = "agent.run.parked"  # interrupt reasons a segment ended paused on
RUN_RESUMED = "agent.run.resumed"
RUN_PARKED_SECONDS = "agent.run.parked_seconds"
RUN_LINK = "agent.run.link"  # on the link: "resume"
RUN_REFUSED = "agent.run.refused"  # a start refused as busy: it never ran
# A run tag: chat model and tool runs carrying it get no span (e.g. a fake model that only
# relays text into the event stream). Pass it as ``config={"tags": [UNTRACED_TAG]}``. Plugins,
# which may not import backend, use the string itself.
UNTRACED_TAG = "genai:untraced"
# Provider when LLM_MODEL has no "<provider>/" prefix (the gateway speaks the OpenAI API).
DEFAULT_PROVIDER = "openai"

_tracer = trace.get_tracer("agent-app")

# The chat span of the model call this task is making, for code inside the call: the model
# makes it current around the SDK request (``ResilientChatOpenAI``), so an SDK-level hook such
# as tensile's records that span, not ``invoke_agent``. ``GenAITracingCallbacks`` sets it in
# ``on_chat_model_start``, which runs inline in the calling task, so concurrent calls (parallel
# subagents, each in its own task) each see their own. Never reset: a stale value is an ended
# span, which ``current_chat_span`` drops.
_chat_span: ContextVar[Span | None] = ContextVar("genai_chat_span", default=None)


def current_chat_span() -> Span | None:
    """The span of the chat model call in progress in this task, or None (not traced, already
    ended, or tracing off)."""
    span = _chat_span.get()
    return span if span is not None and span.is_recording() else None


def provider_name(model_name: str | None) -> str:
    """``anthropic/claude-...`` -> ``anthropic``; no prefix -> ``DEFAULT_PROVIDER``."""
    if model_name and "/" in model_name:
        return model_name.split("/", 1)[0]
    return DEFAULT_PROVIDER


# --- invoke_agent ---


def invoke_agent_span(agent_name: str, conversation_id: str, provider: str | None, llm_gateway: bool = False) -> Span:
    """Start (not as current) the span for one run; end it with ``finish_invoke_agent``."""
    attributes: dict[str, Any] = {
        OPERATION_NAME: OP_INVOKE_AGENT,
        AGENT_NAME: agent_name,
        CONVERSATION_ID: conversation_id,
        SESSION_ID: conversation_id,
        LLM_GATEWAY: llm_gateway,
    }
    if provider:
        attributes[PROVIDER_NAME] = provider
    return _tracer.start_span(f"{OP_INVOKE_AGENT} {agent_name}", kind=SpanKind.INTERNAL, attributes=attributes)


async def bind(span: Span, events: AsyncIterator[Any]) -> AsyncIterator[Any]:
    """Iterate ``events`` with ``span`` as the current span during each step.

    The context is attached and detached within one step, never across a ``yield``: the
    streaming response may close this generator from another task (client disconnect),
    where detaching a token attached elsewhere fails. Tasks LangGraph starts during a step
    copy the context, so model and tool spans become children of ``span``.
    """
    ctx = trace.set_span_in_context(span)
    while True:
        token = otel_context.attach(ctx)
        try:
            event = await anext(events)
        except StopAsyncIteration:
            return
        finally:
            otel_context.detach(token)
        yield event


_propagator = TraceContextTextMapPropagator()


def traceparent(span: Span) -> str:
    """``span``'s W3C traceparent, or "" when it isn't recording (tracing off)."""
    carrier: dict[str, str] = {}
    _propagator.inject(carrier, context=trace.set_span_in_context(span))
    return carrier.get("traceparent", "")


def mark_resumed(span: Span, origin: str, parked_seconds: float | None) -> None:
    """Mark ``span`` as a resume segment and link it to the run's first segment ``origin``.

    A link, not a parent: the origin ended when the run paused, maybe days ago, and a child
    of it would stretch that trace over the whole wait.
    """
    span.set_attribute(RUN_RESUMED, True)
    if parked_seconds is not None:
        span.set_attribute(RUN_PARKED_SECONDS, round(parked_seconds, 3))
    context = trace.get_current_span(_propagator.extract({"traceparent": origin})).get_span_context()
    if origin and context.is_valid:
        span.add_link(context, {RUN_LINK: "resume"})


def finish_invoke_agent(span: Span, error_type: str | None) -> None:
    if error_type is not None:
        span.set_attribute(ERROR_TYPE, error_type)
        span.set_status(Status(StatusCode.ERROR, error_type))
    span.end()


# --- model and tool calls ---


def _message_parts(message: BaseMessage) -> dict[str, Any]:
    parts: list[dict[str, Any]] = []
    if isinstance(message.content, str):
        if message.content:
            parts.append({"type": "text", "content": message.content})
    else:
        for block in message.content:
            if isinstance(block, str):
                parts.append({"type": "text", "content": block})
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append({"type": "text", "content": block.get("text", "")})
    for call in getattr(message, "tool_calls", None) or []:
        parts.append({"type": "tool_call", "id": call.get("id"), "name": call["name"], "arguments": call.get("args")})
    if isinstance(message, ToolMessage):
        parts = [{"type": "tool_call_response", "id": message.tool_call_id, "response": message.content}]
    role = {"human": "user", "ai": "assistant", "tool": "tool", "system": "system"}.get(message.type, message.type)
    return {"role": role, "parts": parts}


def _json(value: Any) -> str:
    return json.dumps(value, default=str, ensure_ascii=False)


def _ai_message(result: Any) -> AIMessage | None:
    """The AIMessage of a model run's ``LLMResult``."""
    for generations in getattr(result, "generations", None) or []:
        for generation in generations:
            message = getattr(generation, "message", None)
            if isinstance(message, AIMessage):
                return message
    return None


def _first(*values: Any) -> Any:
    return next((v for v in values if v), None)


class _ModelCall:
    """Span and metrics for one chat model run."""

    def __init__(
        self,
        parent: Span,
        messages: list[BaseMessage],
        invocation_params: dict[str, Any],
        metadata: dict[str, Any],
        capture: bool,
        llm_gateway: bool = False,
    ) -> None:
        name = _first(
            invocation_params.get("model_name"), invocation_params.get("model"), metadata.get("ls_model_name")
        )
        self.model_name = name if isinstance(name, str) else "unknown"
        self.provider = provider_name(self.model_name)
        self.capture = capture
        self.started = time.perf_counter()
        attributes: dict[str, Any] = {
            OPERATION_NAME: OP_CHAT,
            REQUEST_MODEL: self.model_name,
            PROVIDER_NAME: self.provider,
            LLM_GATEWAY: llm_gateway,
        }
        max_tokens = _first(invocation_params.get("max_tokens"), metadata.get("ls_max_tokens"))
        if isinstance(max_tokens, int):
            attributes[REQUEST_MAX_TOKENS] = max_tokens
        self.span = _tracer.start_span(
            f"{OP_CHAT} {self.model_name}",
            context=trace.set_span_in_context(parent),
            kind=SpanKind.CLIENT,
            attributes=attributes,
        )
        if capture:
            # The leading system message(s) are the instructions, the rest the conversation.
            split = next((i for i, m in enumerate(messages) if not isinstance(m, SystemMessage)), len(messages))
            if split:
                parts = [p for m in messages[:split] for p in _message_parts(m)["parts"]]
                self.span.set_attribute(SYSTEM_INSTRUCTIONS, _json(parts))
            self.span.set_attribute(INPUT_MESSAGES, _json([_message_parts(m) for m in messages[split:]]))

    def _metric_attributes(self, error_type: str | None = None) -> dict[str, Any]:
        # Low cardinality: never the conversation or thread id.
        attributes = {OPERATION_NAME: OP_CHAT, PROVIDER_NAME: self.provider, REQUEST_MODEL: self.model_name}
        if error_type:
            attributes[ERROR_TYPE] = error_type
        return attributes

    def finish(self, result: Any) -> None:
        span = self.span
        message = _ai_message(result)
        attributes = self._metric_attributes()
        if message is not None:
            metadata = message.response_metadata or {}
            if model := metadata.get("model_name") or metadata.get("model"):
                span.set_attribute(RESPONSE_MODEL, model)
            if reason := metadata.get("finish_reason") or metadata.get("stop_reason"):
                span.set_attribute(RESPONSE_FINISH_REASONS, (str(reason),))
            response_id = metadata.get("id") or (
                message.id if message.id and not message.id.startswith("lc_") else None
            )
            if response_id:
                span.set_attribute(RESPONSE_ID, response_id)
            usage = message.usage_metadata
            if usage:
                span.set_attribute(USAGE_INPUT_TOKENS, usage["input_tokens"])
                span.set_attribute(USAGE_OUTPUT_TOKENS, usage["output_tokens"])
                telemetry.token_usage.record(usage["input_tokens"], {**attributes, TOKEN_TYPE: "input"})
                telemetry.token_usage.record(usage["output_tokens"], {**attributes, TOKEN_TYPE: "output"})
            if self.capture:
                span.set_attribute(OUTPUT_MESSAGES, _json([_message_parts(message)]))
        telemetry.operation_duration.record(time.perf_counter() - self.started, attributes)
        span.end()

    def fail(self, exc: BaseException) -> None:
        if isinstance(exc, GraphBubbleUp):  # an interrupt or a Command, not a failure
            self.span.end()
            return
        error_type = _record_error(self.span, exc, self.capture)
        telemetry.operation_duration.record(time.perf_counter() - self.started, self._metric_attributes(error_type))
        self.span.end()


class _ToolCall:
    """Span for one tool run."""

    def __init__(self, parent: Span, name: str, call_id: str | None, args: Any, capture: bool, agent_name: str) -> None:
        self.capture = capture
        self.span = _tracer.start_span(
            f"{OP_EXECUTE_TOOL} {name}",
            context=trace.set_span_in_context(parent),
            kind=SpanKind.INTERNAL,
            attributes={
                OPERATION_NAME: OP_EXECUTE_TOOL,
                TOOL_NAME: name,
                TOOL_CALL_ID: call_id or "",
                TOOL_TYPE: "function",
                # DataRobot counts a tool call for an agent only when both names are on one span.
                AGENT_NAME: agent_name,
            },
        )
        if capture and args is not None:
            self.span.set_attribute(TOOL_CALL_ARGUMENTS, _json(args))

    def finish(self, result: Any) -> None:
        if isinstance(result, ToolMessage):
            if self.capture:
                content = result.content if isinstance(result.content, str) else _json(result.content)
                self.span.set_attribute(TOOL_CALL_RESULT, content)
            if result.status == "error":
                self.span.set_attribute(ERROR_TYPE, "tool_error")
                self.span.set_status(Status(StatusCode.ERROR, "tool_error"))
        self.span.end()

    def fail(self, exc: BaseException) -> None:
        if isinstance(exc, ValidationError):
            # Args the model got wrong: ToolNode answers with an error ToolMessage, which the
            # model sees, so it is a tool error like any other (not the exception's type).
            self.span.set_attribute(ERROR_TYPE, "tool_error")
            self.span.set_status(Status(StatusCode.ERROR, "tool_error"))
            if self.capture:
                self.span.record_exception(exc)
        elif not isinstance(exc, GraphBubbleUp):
            _record_error(self.span, exc, self.capture)
        self.span.end()


def _tool_messages(output: Any) -> list[ToolMessage]:
    """The ToolMessages a ToolNode run returned, or [] if ``output`` holds anything else: a
    graph's or a model node's output carries other messages (the conversation so far)."""
    if isinstance(output, Command):
        output = output.update
    if isinstance(output, dict):
        output = output.get("messages")
    if isinstance(output, ToolMessage):
        return [output]
    if not isinstance(output, (list, tuple)) or not output:
        return []
    found: list[ToolMessage] = []
    for item in output:
        if isinstance(item, Command):
            update = item.update
            item = update.get("messages") if isinstance(update, dict) else update
            if item is None:
                continue
            nested = _tool_messages(item)
            if not nested:
                return []
            found.extend(nested)
        elif isinstance(item, ToolMessage):
            found.append(item)
        else:
            return []
    return found


def _record_error(span: Span, exc: BaseException, capture: bool) -> str:
    error_type = type(exc).__name__
    span.set_attribute(ERROR_TYPE, error_type)
    span.set_status(Status(StatusCode.ERROR, error_type))
    if capture:  # the message and traceback may carry prompt text or tool arguments
        span.record_exception(exc)
    return error_type


class GenAITracingCallbacks(BaseCallbackHandler):
    """Emits ``chat {model}`` and ``execute_tool {tool}`` spans (and the GenAI client metrics)
    for one run, as a LangChain callback handler in the run's config.

    Callbacks reach every chat model and tool run in the graph, whatever its shape: a deep
    agent, its subagents (declarative, compiled, the general-purpose one), model calls made by
    middleware (e.g. summarization), or a custom ``StateGraph``. Runs tagged ``UNTRACED_TAG``
    are skipped (a fake model that only relays text, for example).

    Spans are parented explicitly from ``parent_run_id``: the nearest ancestor run with a
    span (so a subagent's calls nest under the parent's ``execute_tool task``), else ``root``,
    the run's ``invoke_agent`` span. The handler never attaches an OTel context: start and end
    callbacks may run in different tasks. It runs inline (``run_inline``), so the async
    callback manager calls it in the event loop, in order, with no executor thread.

    Tool spans see the args the tool body runs with (after a reviewer's edits; injected args
    left out) and the tool body's own result or exception, before any middleware rewrites it.
    """

    run_inline = True

    def __init__(
        self, root: Span, capture_content: bool = False, llm_gateway: bool = False, agent_name: str = "agent"
    ) -> None:
        super().__init__()
        self.root = root
        self.agent_name = agent_name
        self.capture_content = capture_content
        # Every chat model in the graph is taken to be the agent's (build_model), so one flag fits all.
        self.llm_gateway = llm_gateway
        self._parents: dict[UUID, UUID | None] = {}
        self._calls: dict[UUID, _ModelCall | _ToolCall] = {}
        self._tool_call_ids: set[str] = set()  # tool calls that have a span
        self._closed = False

    def _parent_span(self, parent_run_id: UUID | None) -> Span:
        run_id = parent_run_id
        while run_id is not None:
            if (call := self._calls.get(run_id)) is not None:
                return call.span
            run_id = self._parents.get(run_id)
        return self.root

    def _start(self, run_id: UUID, parent_run_id: UUID | None) -> None:
        self._parents[run_id] = parent_run_id

    def _end(self, run_id: UUID) -> _ModelCall | _ToolCall | None:
        self._parents.pop(run_id, None)
        return self._calls.pop(run_id, None)

    # Every run is a link in the parent chain; only chat model and tool runs get spans.

    @override
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs: Any) -> None:
        self._start(run_id, parent_run_id)

    @override
    def on_chain_end(self, outputs, *, run_id, **kwargs: Any) -> None:
        parent_run_id = self._parents.get(run_id)
        self._end(run_id)
        if not self._closed:
            self._rejected_tool_calls(outputs, parent_run_id)

    def _rejected_tool_calls(self, outputs: Any, parent_run_id: UUID | None) -> None:
        """A span for each error ToolMessage whose tool never ran, so got no tool callback:
        ToolNode answers a call to an unknown tool itself, and middleware may answer a call
        without running the tool. The span is instant and has no arguments."""
        for message in _tool_messages(outputs):
            call_id = message.tool_call_id
            if message.status != "error" or not call_id or call_id in self._tool_call_ids:
                continue
            self._tool_call_ids.add(call_id)
            call = _ToolCall(
                self._parent_span(parent_run_id),
                message.name or "unknown",
                call_id,
                None,
                self.capture_content,
                self.agent_name,
            )
            call.finish(message)

    @override
    def on_chain_error(self, error, *, run_id, **kwargs: Any) -> None:
        self._end(run_id)

    @override
    def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id=None, **kwargs: Any) -> None:
        self._start(run_id, parent_run_id)  # a completion (non-chat) model: not traced

    @override
    def on_retriever_start(self, serialized, query, *, run_id, parent_run_id=None, **kwargs: Any) -> None:
        self._start(run_id, parent_run_id)

    @override
    def on_retriever_end(self, documents, *, run_id, **kwargs: Any) -> None:
        self._end(run_id)

    @override
    def on_retriever_error(self, error, *, run_id, **kwargs: Any) -> None:
        self._end(run_id)

    @override
    def on_chat_model_start(
        self, serialized, messages, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs: Any
    ) -> None:
        self._start(run_id, parent_run_id)
        if self._closed or UNTRACED_TAG in (tags or ()):
            _chat_span.set(None)
            return
        call = self._calls[run_id] = _ModelCall(
            self._parent_span(parent_run_id),
            messages[0] if messages else [],
            kwargs.get("invocation_params") or {},
            metadata or {},
            self.capture_content,
            self.llm_gateway,
        )
        _chat_span.set(call.span)

    @override
    def on_llm_end(self, response, *, run_id, **kwargs: Any) -> None:
        if (call := self._end(run_id)) is not None:
            call.finish(response)

    @override
    def on_llm_error(self, error, *, run_id, **kwargs: Any) -> None:
        if (call := self._end(run_id)) is not None:
            call.fail(error)

    @override
    def on_tool_start(
        self, serialized, input_str, *, run_id, parent_run_id=None, tags=None, inputs=None, **kwargs: Any
    ) -> None:
        self._start(run_id, parent_run_id)
        call_id = kwargs.get("tool_call_id")
        if call_id:
            self._tool_call_ids.add(call_id)  # traced or not, the tool ran
        if self._closed or UNTRACED_TAG in (tags or ()):
            return
        name = (serialized or {}).get("name") or kwargs.get("name") or "unknown"
        args = inputs if inputs is not None else input_str
        self._calls[run_id] = _ToolCall(
            self._parent_span(parent_run_id), name, call_id, args, self.capture_content, self.agent_name
        )

    @override
    def on_tool_end(self, output, *, run_id, **kwargs: Any) -> None:
        if (call := self._end(run_id)) is not None:
            call.finish(output)

    @override
    def on_tool_error(self, error, *, run_id, **kwargs: Any) -> None:
        if (call := self._end(run_id)) is not None:
            call.fail(error)

    def close(self) -> None:
        """End the spans still open, as cancelled, and trace nothing after this.

        A call cut off by a cancelled or abandoned run gets no end callback: ``BaseTool.arun``
        doesn't report ``CancelledError``, and a stream closed mid-call may not either. A
        task still unwinding after the run ended starts no span under the ended root."""
        self._closed = True
        calls, self._calls = self._calls, {}
        self._parents.clear()
        self._tool_call_ids.clear()
        for call in calls.values():
            call.fail(asyncio.CancelledError())
