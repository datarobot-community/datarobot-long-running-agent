"""Replay safety (``backend.server.replay_safety``) on a real deepagents graph (``ScriptedModel``, ``InMemorySaver``)
with the MemoryDocStore over the fake Memory Service.

A "kill" is a ``BaseException`` raised from inside the tool: the run dies between the intent
and the outcome, and the checkpoint is left at ``next == ("tools",)``, as after a crash.
Path 1 resumes with no input (``ainvoke(None)``), which re-runs the same tool call; path 2
sends a new user message, which deepagents answers with "did not complete"."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from deepagents import create_deep_agent
from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from backend.extensions import Extensions
from backend.platform.doc_store import MemoryDocStore
from backend.platform.identity import Caller
from backend.server.context import RunContext
from backend.server.replay_safety import (
    NAMESPACE,
    RETRIES,
    ReplaySafetyMiddleware,
    args_hash,
    idempotency_key,
)
from tests.backend.test_loader import ScriptedModel
from tests.conftest import fake_settings

CALLER = Caller("u", "user:u")
CONFIG = {"configurable": {"thread_id": "t"}}


class Killed(BaseException):
    """Stands in for the process dying mid-tool."""


class Effects:
    """What each tool actually did, and whether the next call should die."""

    def __init__(self) -> None:
        self.done: list[tuple[str, str | None]] = []
        self.kill_next = False
        self.fail: list[Exception] = []  # raised by the next calls, one each

    def hit(self, name: str, key: str | None) -> str:
        self.done.append((name, key))
        if self.fail:
            raise self.fail.pop(0)
        if self.kill_next:
            self.kill_next = False
            raise Killed()
        return f"{name} done"


def make_tools(effects: Effects) -> list:
    @tool
    def send_email(to: str, runtime: ToolRuntime) -> str:
        """Send an email."""
        return effects.hit("send_email", runtime.config["metadata"].get("idempotency_key"))

    @tool
    def lookup(q: str, runtime: ToolRuntime) -> str:
        """Look something up."""
        return effects.hit("lookup", runtime.config["metadata"].get("idempotency_key"))

    @tool
    def plain(q: str) -> str:
        """An undeclared tool."""
        return effects.hit("plain", None)

    send_email.metadata = {"replay_safe": False}
    lookup.metadata = {"replay_safe": True}
    return [send_email, lookup, plain]


def call(name: str, call_id: str = "c1", **args: Any) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


def agent(model: ScriptedModel, effects: Effects, middleware: list, checkpointer: InMemorySaver):
    return create_deep_agent(
        model=model,
        tools=make_tools(effects),
        middleware=middleware,
        context_schema=RunContext,
        checkpointer=checkpointer,
    )


def context() -> RunContext:
    return RunContext(caller=CALLER, thread_id="t")


def key(call_id: str, name: str) -> str:
    return idempotency_key(CALLER.scope, "t", call_id, name)


@pytest.fixture
def store(memory) -> MemoryDocStore:
    return MemoryDocStore(memory)


def tool_messages(state: dict) -> list[ToolMessage]:
    return [m for m in state["messages"] if isinstance(m, ToolMessage)]


async def kill_during(model_replies: list[AIMessage], effects: Effects, middleware: list, checkpointer):
    """First run: the model calls a tool and the process dies inside it."""
    effects.kill_next = True
    graph = agent(ScriptedModel(messages=iter(model_replies)), effects, middleware, checkpointer)
    with pytest.raises(Killed):
        await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context())
    assert (await graph.aget_state(CONFIG)).next == ("tools",)


# ── keys ──


def test_key_is_stable_and_specific():
    k = key("c1", "send_email")
    assert k == key("c1", "send_email") and len(k) == 32
    assert (
        len(
            {
                k,
                key("c2", "send_email"),
                key("c1", "lookup"),
                idempotency_key("user:v", "t", "c1", "send_email"),
                idempotency_key(CALLER.scope, "t2", "c1", "send_email"),
            }
        )
        == 5
    )


def test_args_hash_ignores_key_order():
    assert args_hash({"a": 1, "b": 2}) == args_hash({"b": 2, "a": 1})
    assert args_hash({"a": 1}) != args_hash({"a": 2})


# ── where it sits ──


def test_build_parts_adds_it_after_the_plugins_middleware(store):
    from backend import graph

    parts = graph.build_parts(fake_settings(), InMemorySaver(), Extensions(), store)
    assert "ReplaySafetyMiddleware" in [type(m).__name__ for m in parts.middleware]


# ── normal path ──


async def test_key_reaches_the_tool_and_records_cost_two_calls(store, fake):
    effects = Effects()
    graph = agent(
        ScriptedModel(messages=iter([call("send_email", to="a"), AIMessage("sent")])),
        effects,
        [ReplaySafetyMiddleware(store)],
        InMemorySaver(),
    )
    fake.reset_calls()
    await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context())
    assert effects.done == [("send_email", key("c1", "send_email"))]
    assert fake.total() == 2  # intent + outcome, no read
    assert await store.get(NAMESPACE, CALLER.scope, key("c1", "send_email")) == {
        "tool": "send_email",
        "args": args_hash({"to": "a"}),
        "unsafe": True,
    }
    assert await store.get(NAMESPACE, CALLER.scope, key("c1", "send_email") + ":out") == {
        "status": "ok",
        "result": "send_email done",
    }


@pytest.mark.parametrize("name", ["lookup", "plain"])
async def test_only_unsafe_calls_are_recorded(store, fake, name):
    effects = Effects()
    graph = agent(
        ScriptedModel(messages=iter([call(name, q="x"), AIMessage("ok")])),
        effects,
        [ReplaySafetyMiddleware(store)],
        InMemorySaver(),
    )
    fake.reset_calls()
    await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context())
    assert fake.total() == 0
    assert effects.done[0][0] == name


async def test_without_the_middleware_a_tool_gets_no_key(store):
    effects = Effects()
    graph = agent(
        ScriptedModel(messages=iter([call("send_email", to="a"), AIMessage("sent")])), effects, [], InMemorySaver()
    )
    await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context())
    assert effects.done == [("send_email", None)]


# ── path 1: resume with no input re-runs the same call ──


async def test_unsafe_tool_killed_mid_call_asks_before_running_again(store):
    effects, saver = Effects(), InMemorySaver()
    mw = [ReplaySafetyMiddleware(store)]
    await kill_during([call("send_email", to="a"), AIMessage("sent")], effects, mw, saver)

    # A fresh process (new middleware: nothing cached) resumes the run.
    graph = agent(ScriptedModel(messages=iter([AIMessage("sent")])), effects, [ReplaySafetyMiddleware(store)], saver)
    out = await graph.ainvoke(None, CONFIG, context=context())
    [pending] = out["__interrupt__"]
    [action] = pending.value["action_requests"]
    assert action["name"] == "send_email" and action["args"] == {"to": "a"}
    assert key("c1", "send_email") in action["description"]
    assert pending.value["review_configs"] == [
        {"action_name": "send_email", "allowed_decisions": ["approve", "reject"]}
    ]
    assert len(effects.done) == 1  # not re-run yet

    out = await graph.ainvoke(Command(resume={"decisions": [{"type": "approve"}]}), CONFIG, context=context())
    # Re-run once, with the same key.
    assert effects.done == [("send_email", key("c1", "send_email"))] * 2
    assert tool_messages(out)[-1].content == "send_email done"


async def test_declining_the_ask_does_not_run_it(store):
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    graph = agent(ScriptedModel(messages=iter([AIMessage("ok")])), effects, [ReplaySafetyMiddleware(store)], saver)
    await graph.ainvoke(None, CONFIG, context=context())
    out = await graph.ainvoke(
        Command(resume={"decisions": [{"type": "reject", "message": "already sent"}]}), CONFIG, context=context()
    )
    assert len(effects.done) == 1
    message = tool_messages(out)[-1]
    assert message.status == "error" and "declined (already sent)" in message.content


async def test_safe_tool_killed_mid_call_runs_again_without_asking(store):
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("lookup", q="x")], effects, [ReplaySafetyMiddleware(store)], saver)
    graph = agent(ScriptedModel(messages=iter([AIMessage("ok")])), effects, [ReplaySafetyMiddleware(store)], saver)
    out = await graph.ainvoke(None, CONFIG, context=context())
    assert "__interrupt__" not in out
    assert effects.done == [("lookup", key("c1", "lookup"))] * 2
    assert tool_messages(out)[-1].content == "lookup done"


async def test_unsafe_call_that_never_started_runs_without_asking(store, fake):
    """Killed after the model call, before the tool: no intent, so the resume just runs it."""
    effects, saver = Effects(), InMemorySaver()
    graph = create_deep_agent(
        model=ScriptedModel(messages=iter([call("send_email", to="a")])),
        tools=make_tools(effects),
        context_schema=RunContext,
        checkpointer=saver,
    )
    await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context(), interrupt_before=["tools"])
    assert effects.done == []

    graph = agent(ScriptedModel(messages=iter([AIMessage("ok")])), effects, [ReplaySafetyMiddleware(store)], saver)
    fake.reset_calls()
    out = await graph.ainvoke(None, CONFIG, context=context())
    assert "__interrupt__" not in out
    assert effects.done == [("send_email", key("c1", "send_email"))]
    assert fake.total() == 3  # read (no intent), intent, outcome


async def test_completed_call_replayed_returns_the_recorded_result(store):
    """Killed after the outcome was written but before the checkpoint: not run again."""
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    await store.put(NAMESPACE, CALLER.scope, key("c1", "send_email") + ":out", {"status": "ok", "result": "sent #42"})
    graph = agent(ScriptedModel(messages=iter([AIMessage("ok")])), effects, [ReplaySafetyMiddleware(store)], saver)
    out = await graph.ainvoke(None, CONFIG, context=context())
    assert "__interrupt__" not in out and len(effects.done) == 1
    assert tool_messages(out)[-1].content == "sent #42"


async def test_same_key_with_other_arguments_is_a_conflict(store):
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    await store.put(
        NAMESPACE,
        CALLER.scope,
        key("c1", "send_email"),
        {"tool": "send_email", "args": args_hash({"to": "b"}), "unsafe": True},
    )
    graph = agent(ScriptedModel(messages=iter([AIMessage("ok")])), effects, [ReplaySafetyMiddleware(store)], saver)
    out = await graph.ainvoke(None, CONFIG, context=context())
    assert len(effects.done) == 1
    assert "Idempotency conflict" in tool_messages(out)[-1].content


async def test_paused_outcome_runs_again_without_asking(store):
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    await store.put(NAMESPACE, CALLER.scope, key("c1", "send_email") + ":out", {"status": "paused"})
    graph = agent(ScriptedModel(messages=iter([AIMessage("ok")])), effects, [ReplaySafetyMiddleware(store)], saver)
    out = await graph.ainvoke(None, CONFIG, context=context())
    assert "__interrupt__" not in out and len(effects.done) == 2


# ── path 2: a new message after the crash ──


async def test_new_message_after_a_kill_tells_the_model_the_outcome_is_unknown(store):
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    model = ScriptedModel(messages=iter([AIMessage("I'll check with you first.")]))
    graph = agent(model, effects, [ReplaySafetyMiddleware(store)], saver)
    out = await graph.ainvoke({"messages": [HumanMessage("did it go?")]}, CONFIG, context=context())
    assert len(effects.done) == 1
    [seen] = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert "may or may not have taken effect" in seen.content and key("c1", "send_email") in seen.content
    assert "ask the user before calling it again" in seen.content
    # The graph state keeps deepagents' message; only the model request changed.
    assert "did not complete" in tool_messages(out)[-1].content


async def test_new_message_after_a_kill_shows_a_recorded_result(store):
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    await store.put(NAMESPACE, CALLER.scope, key("c1", "send_email") + ":out", {"status": "ok", "result": "sent #42"})
    model = ScriptedModel(messages=iter([AIMessage("done")]))
    graph = agent(model, effects, [ReplaySafetyMiddleware(store)], saver)
    await graph.ainvoke({"messages": [HumanMessage("did it go?")]}, CONFIG, context=context())
    [seen] = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert seen.content.endswith("sent #42")


async def test_new_message_after_a_never_started_call_keeps_deepagents_text(store):
    effects, saver = Effects(), InMemorySaver()
    graph = create_deep_agent(
        model=ScriptedModel(messages=iter([call("send_email", to="a")])),
        tools=make_tools(effects),
        context_schema=RunContext,
        checkpointer=saver,
    )
    await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context(), interrupt_before=["tools"])
    model = ScriptedModel(messages=iter([AIMessage("ok")]))
    graph = agent(model, effects, [ReplaySafetyMiddleware(store)], saver)
    await graph.ainvoke({"messages": [HumanMessage("again")]}, CONFIG, context=context())
    [seen] = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert "did not complete" in seen.content and effects.done == []


# ── store failures ──


async def test_unsafe_tool_is_not_run_when_its_intent_cant_be_recorded(store, fake):
    effects = Effects()
    graph = agent(
        ScriptedModel(messages=iter([call("send_email", to="a"), AIMessage("sorry")])),
        effects,
        [ReplaySafetyMiddleware(store)],
        InMemorySaver(),
    )
    fake.fault("POST", "sessions/", status=503, times=None)
    out = await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context())
    assert effects.done == []
    assert "intent couldn't be recorded" in tool_messages(out)[-1].content


async def test_the_ask_renders_as_a_tool_approval(store):
    """The base ToolApprovalHandler maps the ask to the approval card and back, unchanged."""
    from ag_ui.core import ResumeEntry

    from backend.server.interrupts import ToolApprovalHandler

    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    graph = agent(ScriptedModel(messages=iter([AIMessage("ok")])), effects, [ReplaySafetyMiddleware(store)], saver)
    [pending] = (await graph.ainvoke(None, CONFIG, context=context()))["__interrupt__"]
    handler = ToolApprovalHandler()
    assert handler.matches(pending.value)
    [card] = handler.to_agui(pending)
    assert card.metadata is not None
    assert card.reason == "tool_approval" and card.metadata["action"] == {"name": "send_email", "args": {"to": "a"}}
    resume = handler.to_resume(
        [card], {card.id: ResumeEntry(interrupt_id=card.id, status="resolved", payload={"approved": True})}
    )
    assert resume == {pending.id: {"decisions": [{"type": "approve"}]}}


# ── retries (RES-1) ──


def status_error(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://x")
    return httpx.HTTPStatusError("boom", request=request, response=httpx.Response(code, request=request))


def no_backoff(store: MemoryDocStore) -> ReplaySafetyMiddleware:
    middleware = ReplaySafetyMiddleware(store)
    middleware.retry.initial_delay = 0
    return middleware


@pytest.mark.parametrize("error", [httpx.ConnectError("down"), TimeoutError(), status_error(503), status_error(429)])
async def test_safe_tool_retries_transient_errors(store, error):
    effects = Effects()
    effects.fail = [error, error]
    graph = agent(
        ScriptedModel(messages=iter([call("lookup", q="x"), AIMessage("ok")])),
        effects,
        [no_backoff(store)],
        InMemorySaver(),
    )
    out = await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context())
    assert effects.done == [("lookup", key("c1", "lookup"))] * 3  # same key on every attempt
    assert tool_messages(out)[-1].content == "lookup done"


async def test_safe_tool_gives_up_after_the_retries(store):
    effects = Effects()
    effects.fail = [httpx.ConnectError("down")] * (RETRIES + 2)
    graph = agent(
        ScriptedModel(messages=iter([call("lookup", q="x"), AIMessage("ok")])),
        effects,
        [no_backoff(store)],
        InMemorySaver(),
    )
    with pytest.raises(httpx.ConnectError):
        await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context())
    assert len(effects.done) == RETRIES + 1


@pytest.mark.parametrize("error", [status_error(400), ValueError("bad")])
async def test_safe_tool_does_not_retry_other_errors(store, error):
    effects = Effects()
    effects.fail = [error]
    graph = agent(
        ScriptedModel(messages=iter([call("lookup", q="x"), AIMessage("ok")])),
        effects,
        [no_backoff(store)],
        InMemorySaver(),
    )
    with pytest.raises(type(error)):
        await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context())
    assert len(effects.done) == 1


@pytest.mark.parametrize("name", ["send_email", "plain"])
async def test_unsafe_and_undeclared_tools_are_not_retried(store, name):
    effects = Effects()
    effects.fail = [httpx.ConnectError("down")]
    args = {"to": "a"} if name == "send_email" else {"q": "x"}
    graph = agent(
        ScriptedModel(messages=iter([call(name, **args), AIMessage("ok")])),
        effects,
        [no_backoff(store)],
        InMemorySaver(),
    )
    with pytest.raises(httpx.ConnectError):
        await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context())
    assert len(effects.done) == 1


# ── review fixes (PR #19) ──


async def test_unsafe_tool_is_not_run_when_its_record_cant_be_read(store, fake):
    """On a replay, a failed read fails closed for an unsafe tool instead of asking and then
    running it with no intent recorded."""
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    graph = agent(ScriptedModel(messages=iter([AIMessage("sorry")])), effects, [ReplaySafetyMiddleware(store)], saver)
    fake.fault("GET", "sessions/", status=503, times=None)
    out = await graph.ainvoke(None, CONFIG, context=context())
    assert "__interrupt__" not in out and len(effects.done) == 1
    assert "record couldn't be read" in tool_messages(out)[-1].content


async def test_safe_tool_whose_record_cant_be_read_runs_again(store, fake):
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("lookup", q="x")], effects, [ReplaySafetyMiddleware(store)], saver)
    graph = agent(ScriptedModel(messages=iter([AIMessage("ok")])), effects, [ReplaySafetyMiddleware(store)], saver)
    fake.fault("GET", "sessions/", status=503, times=None)
    out = await graph.ainvoke(None, CONFIG, context=context())
    assert "__interrupt__" not in out
    assert effects.done == [("lookup", key("c1", "lookup"))] * 2
    assert tool_messages(out)[-1].content == "lookup done"


@pytest.mark.parametrize("status", ["ok", "error"])
async def test_finished_call_without_a_kept_result_is_not_run_again(store, status):
    """The outcome was written (the result was too long to keep) but the checkpoint wasn't."""
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    await store.put(NAMESPACE, CALLER.scope, key("c1", "send_email") + ":out", {"status": status})
    graph = agent(ScriptedModel(messages=iter([AIMessage("ok")])), effects, [ReplaySafetyMiddleware(store)], saver)
    out = await graph.ainvoke(None, CONFIG, context=context())
    assert "__interrupt__" not in out and len(effects.done) == 1
    message = tool_messages(out)[-1]
    assert f"already finished ({status})" in message.content and key("c1", "send_email") in message.content


async def test_unsafe_tool_that_raised_still_asks(store):
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    await store.put(
        NAMESPACE, CALLER.scope, key("c1", "send_email") + ":out", {"status": "error", "error": "ConnectError"}
    )
    graph = agent(ScriptedModel(messages=iter([AIMessage("ok")])), effects, [ReplaySafetyMiddleware(store)], saver)
    out = await graph.ainvoke(None, CONFIG, context=context())
    assert out["__interrupt__"] and len(effects.done) == 1


async def test_new_message_after_a_finished_call_without_a_kept_result(store):
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    await store.put(NAMESPACE, CALLER.scope, key("c1", "send_email") + ":out", {"status": "ok"})
    model = ScriptedModel(messages=iter([AIMessage("done")]))
    graph = agent(model, effects, [ReplaySafetyMiddleware(store)], saver)
    await graph.ainvoke({"messages": [HumanMessage("did it go?")]}, CONFIG, context=context())
    [seen] = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert "finished (ok)" in seen.content and "result wasn't kept" in seen.content
