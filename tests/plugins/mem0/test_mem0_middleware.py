"""Mem0Middleware's hooks, called directly with a fake runtime and the in-memory gateway."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import pytest
from langchain.agents.middleware.types import ModelRequest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from plugins.mem0 import middleware as mw
from plugins.mem0.middleware import Mem0Middleware
from plugins.mem0.recall import HEADER
from plugins.mem0.scheduler import BackgroundScheduler
from tests.fakes.mem0 import FakeMem0Gateway

A, B = "user:aaaa", "user:bbbb"


@dataclass(eq=False)
class Context:
    """A run's context (one per run, as ``RunContext`` is; weakly referenceable like it)."""

    user_scope: str
    thread_id: str


def runtime(scope: str = A, thread: str = "t1") -> SimpleNamespace:
    return SimpleNamespace(context=Context(scope, thread))


def make(
    gateway: FakeMem0Gateway | None = None, **kwargs
) -> tuple[Mem0Middleware, FakeMem0Gateway, BackgroundScheduler]:
    gateway = gateway or FakeMem0Gateway()
    scheduler = BackgroundScheduler(timeout=kwargs.pop("extract_timeout", 10))
    holder = SimpleNamespace(gateway=gateway)
    options = {"agent_id": "app", "top_k": 3, "max_chars": 2000, "recall_timeout": 1.0, **kwargs}
    return Mem0Middleware(holder, scheduler, **options), gateway, scheduler


def turn(text: str = "What is my favorite color?", answer: str | None = None) -> list:
    messages = [HumanMessage("hello", id="h0"), AIMessage("hi", id="a0"), HumanMessage(text, id="h1")]
    if answer is not None:
        messages.append(AIMessage(answer, id="a1"))
    return messages


class Handler:
    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    async def __call__(self, request: ModelRequest) -> str:
        self.requests.append(request)
        return "response"


def request_for(
    messages: list, rt=None, system: SystemMessage | None = None, state: dict | None = None
) -> ModelRequest:
    # No model: the middleware under test never calls it. Plain dicts and namespaces stand in for state and runtime.
    return ModelRequest(
        model=cast(Any, None),
        messages=messages,
        system_message=system,
        state=cast(Any, state or {"messages": messages}),
        runtime=cast(Any, rt or runtime()),
    )


async def recalled(m: Mem0Middleware, messages: list, rt=None) -> dict:
    """The graph state after ``before_agent`` (the turn's recall recorded, if any)."""
    state = {"messages": messages}
    return {**state, **(await m.abefore_agent(state, rt or runtime()) or {})}


async def test_recall_searches_once_per_turn_with_the_caller_and_latest_message():
    m, gateway, _ = make()
    gateway.seed(A, "app", "Favorite color is teal")
    messages = turn()
    state = await recalled(m, messages)
    handler = Handler()
    await m.awrap_model_call(request_for(messages, state=state), handler)
    await m.awrap_model_call(request_for(messages, state=state), handler)  # same turn (after a tool call)
    assert gateway.searches == [
        {"query": "What is my favorite color?", "filters": {"user_id": A, "agent_id": "app"}, "top_k": 3}
    ]
    assert all("Favorite color is teal" in system_text(r) for r in handler.requests)
    assert state["mem0_recall"] == {"user": A, "key": "h1", "block": state["mem0_recall"]["block"]}
    assert await m.abefore_agent(state, runtime()) is None  # recorded: the same turn doesn't search again
    assert len(gateway.searches) == 1


def system_text(request: ModelRequest) -> str:
    """The request's system message text, for requests that must have one."""
    assert request.system_message is not None and isinstance(request.system_message.content, str)
    return request.system_message.content


def test_recall_is_one_node_and_private_state():
    """Recall is a before_agent node (one checkpoint per turn), not before_model (one per model
    call); its state field is private (no input/output schema, no AG-UI state)."""
    m, _, _ = make()
    overridden = {
        name
        for name in ("before_agent", "before_model", "after_model", "after_agent")
        if getattr(type(m), f"a{name}") is not getattr(mw.AgentMiddleware, f"a{name}")
    }
    assert overridden == {"before_agent", "after_agent"}
    assert "PrivateStateAttr" in repr(mw.Mem0State.__annotations__["mem0_recall"]) or "OmitFromSchema" in repr(
        mw.Mem0State.__annotations__["mem0_recall"]
    )


async def test_a_replay_reuses_the_recorded_recall():
    """CTX-2: another replica (a fresh middleware) resuming from the checkpoint uses the recorded
    block, even though mem0 would now return something else, and doesn't search."""
    m, gateway, _ = make()
    gateway.seed(A, "app", "Favorite color is teal")
    messages = turn()
    state = await recalled(m, messages)
    other = FakeMem0Gateway()
    other.seed(A, "app", "Favorite color is crimson")
    replica, _, _ = make(other)
    handler = Handler()
    await replica.awrap_model_call(request_for(messages, state=state), handler)
    assert "teal" in system_text(handler.requests[0]) and "crimson" not in system_text(handler.requests[0])
    assert other.searches == []
    # A new turn's message doesn't match the recorded key: the stale block is not used.
    later = [*messages, AIMessage("Teal.", id="a1"), HumanMessage("And my food?", id="h2")]
    await replica.awrap_model_call(request_for(later, state={**state, "messages": later}), handler)
    assert handler.requests[-1].system_message is None


async def test_wrap_model_call_adds_the_block_to_the_system_message_only():
    m, gateway, _ = make(top_k=2, max_chars=200)
    gateway.seed(A, "app", "Favorite color is teal", "Favorite food is ramen", "Favorite city is Lisbon")
    messages = turn("favorite things?")
    handler = Handler()
    original = request_for(messages, system=SystemMessage("You are helpful."), state=await recalled(m, messages))
    assert await m.awrap_model_call(original, handler) == "response"
    (sent,) = handler.requests
    content = system_text(sent)
    assert content.startswith("You are helpful.\n\n" + HEADER)
    assert content.count("\n- ") == 2 and len(content.split("\n\n", 1)[1]) <= 200
    assert sent.messages == messages and system_text(original) == "You are helpful."


async def test_no_memories_means_an_unchanged_request():
    m, _, _ = make()
    messages = turn()
    handler = Handler()
    original = request_for(messages, state=await recalled(m, messages))
    await m.awrap_model_call(original, handler)
    assert handler.requests == [original]


@pytest.mark.parametrize("failure", ["slow", "error"])
async def test_recall_failure_or_timeout_degrades_to_no_memories(failure, caplog):
    gateway = FakeMem0Gateway()
    gateway.seed(A, "app", "Favorite color is teal")
    if failure == "slow":
        gateway.delay["search"] = 10
    else:
        gateway.fail["search"] = RuntimeError("dr-tok-SECRET-123")
    m, _, _ = make(gateway, recall_timeout=0.05)
    messages = turn()
    handler = Handler()
    started = time.monotonic()
    state = await recalled(m, messages)
    assert time.monotonic() - started < 0.5
    assert "mem0_recall" not in state  # nothing recorded
    original = request_for(messages, state=state)
    await m.awrap_model_call(original, handler)
    await m.awrap_model_call(original, handler)  # the run's later model calls don't search
    assert handler.requests == [original, original] and len(gateway.searches) == 1
    expected = "mem0 recall timed out" if failure == "slow" else "mem0 recall failed (RuntimeError)"
    assert expected in caplog.text and "SECRET" not in caplog.text
    # A retry of the turn (a new run, e.g. after RUN_ERROR) searches again, and gets the
    # memories once mem0 is back.
    gateway.delay.clear()
    gateway.fail.clear()
    retry = await recalled(m, messages)
    await m.awrap_model_call(request_for(messages, state=retry), handler)
    assert len(gateway.searches) == 2 and "Favorite color is teal" in system_text(handler.requests[-1])


async def test_users_never_see_each_others_memories():
    m, gateway, _ = make()
    gateway.seed(A, "app", "Favorite color is teal")
    messages = turn()
    handler = Handler()
    as_b = await recalled(m, messages, runtime(B))
    await m.awrap_model_call(request_for(messages, runtime(B), state=as_b), handler)
    assert gateway.searches[0]["filters"] == {"user_id": B, "agent_id": "app"}
    assert handler.requests[0].system_message is None
    # A's recorded block is not B's: the record carries the user scope.
    as_a = await recalled(m, messages, runtime(A))
    await m.awrap_model_call(request_for(messages, runtime(A), state=as_a), handler)
    assert "teal" in system_text(handler.requests[-1])
    await m.awrap_model_call(request_for(messages, runtime(B), state=as_a), handler)
    assert handler.requests[-1].system_message is None
    assert [s["filters"]["user_id"] for s in gateway.searches] == [B, A]


async def test_no_user_scope_means_no_search():
    m, gateway, _ = make()
    assert await m.abefore_agent({"messages": turn()}, SimpleNamespace(context=None)) is None
    assert gateway.searches == []


async def test_after_agent_schedules_add_without_waiting():
    gateway = FakeMem0Gateway(delay={"add": 5})
    m, _, scheduler = make(gateway)
    messages = turn("my favorite color is teal", answer="Noted!")
    messages[3:3] = [
        AIMessage("", id="ax", tool_calls=[{"name": "t", "args": {}, "id": "c"}]),
        ToolMessage("r", tool_call_id="c", id="tm"),
    ]
    started = time.monotonic()
    assert await m.aafter_agent({"messages": messages}, runtime()) is None
    assert time.monotonic() - started < 0.1
    assert len(scheduler.tasks) == 1
    gateway.delay.clear()
    await asyncio.sleep(0)  # the job starts; its add is recorded before the (cleared) delay
    await scheduler.drain(10)
    assert gateway.adds == [
        {
            "messages": [
                {"role": "user", "content": "my favorite color is teal"},
                {"role": "assistant", "content": "Noted!"},
            ],
            "user_id": A,
            "agent_id": "app",
        }
    ]


async def test_after_agent_extracts_a_turn_once():
    m, gateway, scheduler = make()
    messages = turn("I live in Lisbon", answer="Nice.")
    await m.aafter_agent({"messages": messages}, runtime())
    await m.aafter_agent({"messages": messages}, runtime())
    await scheduler.drain(1)
    assert len(gateway.adds) == 1


async def test_after_agent_skips_a_guardrails_block_and_an_unfinished_turn():
    m, gateway, scheduler = make()
    blocked = [
        HumanMessage(
            "[Message withheld by a guardrail.]",
            id="h",
            response_metadata={"guardrails": {"stage": "prompt", "action": "block"}},
        ),
        AIMessage(
            "I can't help with that.", id="g", response_metadata={"guardrails": {"stage": "prompt", "action": "block"}}
        ),
    ]
    await m.aafter_agent({"messages": blocked}, runtime())
    pending = [
        HumanMessage("send it", id="h2"),
        AIMessage("", id="a2", tool_calls=[{"name": "t", "args": {}, "id": "c"}]),
    ]
    await m.aafter_agent({"messages": pending}, runtime())
    await scheduler.drain(1)
    assert gateway.adds == []


async def test_after_agent_stores_a_guardrails_replacement():
    """A response-stage replace is moderated text (action "replace", not "block"): stored."""
    m, gateway, scheduler = make()
    messages = turn("my color is teal", answer=None)
    messages.append(
        AIMessage(
            "[redacted] teal", id="a1", response_metadata={"guardrails": {"stage": "response", "action": "replace"}}
        )
    )
    await m.aafter_agent({"messages": messages}, runtime())
    await scheduler.drain(1)
    assert gateway.adds[0]["messages"][-1] == {"role": "assistant", "content": "[redacted] teal"}


async def test_hooks_do_nothing_in_a_subgraph(monkeypatch):
    m, gateway, scheduler = make()
    gateway.seed(A, "app", "Favorite color is teal")
    monkeypatch.setattr(mw, "in_subgraph", lambda: True)
    messages = turn(answer="Teal.")
    handler = Handler()
    assert await m.abefore_agent({"messages": messages[:-1]}, runtime()) is None
    recorded = {"messages": messages[:-1], "mem0_recall": {"user": A, "key": "h1", "block": "BLOCK"}}
    original = request_for(messages[:-1], state=recorded)
    await m.awrap_model_call(original, handler)
    await m.aafter_agent({"messages": messages}, runtime())
    await scheduler.drain(1)
    assert gateway.searches == [] and gateway.adds == [] and handler.requests == [original]


async def test_hooks_do_nothing_until_the_gateway_is_set():
    m, _, scheduler = make()
    m.holder.gateway = None
    messages = turn(answer="Teal.")
    handler = Handler()
    assert await m.abefore_agent({"messages": messages[:-1]}, runtime()) is None
    recorded = {"messages": messages[:-1], "mem0_recall": {"user": A, "key": "h1", "block": "BLOCK"}}
    await m.awrap_model_call(request_for(messages[:-1], state=recorded), handler)
    assert handler.requests[0].system_message is None
    assert await m.aafter_agent({"messages": messages}, runtime()) is None
    assert not scheduler.tasks


async def test_extraction_job_outlives_the_run_context(caplog):
    """The job runs in a fresh context after the hook has returned, so nothing in it needs
    LangGraph's runnable context (get_config would raise there)."""
    from langgraph.config import get_config

    class Probe(FakeMem0Gateway):
        async def add(self, messages, *, user_id, agent_id):
            try:
                get_config()
                self.adds.append({"context": "inherited"})
            except RuntimeError:
                self.adds.append({"context": "fresh"})

    m, gateway, scheduler = make(Probe())
    caplog.set_level(logging.WARNING)
    await m.aafter_agent({"messages": turn("I like tea", answer="ok")}, runtime())
    await scheduler.drain(1)
    assert gateway.adds == [{"context": "fresh"}] and "failed" not in caplog.text
