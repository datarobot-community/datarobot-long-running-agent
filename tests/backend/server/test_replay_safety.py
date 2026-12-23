"""Replay safety (``backend.server.replay_safety``) on a real deepagents graph (``ScriptedModel``, ``InMemorySaver``)
with the MemoryDocStore over the fake Memory Service.

A "kill" is a ``BaseException`` raised from inside the tool: the run dies between the intent
and the outcome, and the checkpoint is left at ``next == ("tools",)``, as after a crash.
Path 1 resumes with no input (``ainvoke(None)``), which re-runs the same tool call; path 2
sends a new user message, which deepagents answers with "did not complete"."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from deepagents import create_deep_agent
from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt

from backend.extensions import Extensions
from backend.platform.doc_store import MemoryDocStore, doc_key
from backend.platform.identity import Caller
from backend.server.context import RunContext
from backend.server.replay_safety import (
    CONTENT_NAMESPACE,
    MAX_RESULT_CHARS,
    NAMESPACE,
    RETRIES,
    ReplaySafetyMiddleware,
    args_hash,
    idempotency_key,
)
from core.credentials import CredentialUnavailable
from core.storage import stamp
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
        self.result: str | None = None  # instead of "<name> done"

    def hit(self, name: str, key: str | None) -> str:
        self.done.append((name, key))
        if self.fail:
            raise self.fail.pop(0)
        if self.kill_next:
            self.kill_next = False
            raise Killed()
        return self.result or f"{name} done"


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
    return RunContext(caller=CALLER, thread_id="t", run_id="r1")


def key(call_id: str, name: str) -> str:
    return idempotency_key(CALLER.scope, "t", call_id, name)


@pytest.fixture
def store(memory) -> MemoryDocStore:
    return MemoryDocStore(memory)


INTENT = {"tool": "send_email", "args": args_hash({"to": "a"}), "unsafe": True}


async def finished(store: MemoryDocStore, *, earlier_version: bool) -> None:
    """What a call that returned "sent #42" leaves. An earlier version kept the result in the outcome."""
    k = key("c1", "send_email")
    if earlier_version:
        await store.put(NAMESPACE, CALLER.scope, f"{k}:out", {"status": "ok", "result": "sent #42"})
    else:
        await store.put(CONTENT_NAMESPACE, CALLER.scope, k, {"result": "sent #42"})
        await store.put(NAMESPACE, CALLER.scope, f"{k}:out", {"status": "ok", "kept": True})


async def lose_result(store: MemoryDocStore, fake, how: str, status: str = "ok") -> None:
    """A finished call without a result to replay: not kept (an earlier attempt's still is), deleted or unreadable."""
    k = key("c1", "send_email")
    await store.put(NAMESPACE, CALLER.scope, f"{k}:out", {"status": status, "kept": how != "not kept"})
    if how != "deleted":
        await store.put(CONTENT_NAMESPACE, CALLER.scope, k, {"result": "sent #41"})
    if how == "unreadable":
        wanted = doc_key(CONTENT_NAMESPACE, CALLER.scope, k)
        fake.fault("GET", "sessions/", status=400, match=lambda request, _: wanted in str(request.url))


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


async def test_key_reaches_the_tool_and_records_cost_five_calls(store, fake):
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
    assert fake.total() == 5  # intent, content, outcome, and the outcome on the intent: a read and a write
    intent, content, outcome = fake.live("//da-app/")
    assert intent.metadata["doc_id"] == key("c1", "send_email") and intent.created_at and intent.metadata["updated_at"]
    assert intent.metadata["data"] == {**INTENT, "status": "ok", "kept": True}
    assert outcome.metadata["doc_id"] == key("c1", "send_email") + ":out"
    assert outcome.metadata["data"] == {"status": "ok", "kept": True}
    assert content.metadata["namespace"] == CONTENT_NAMESPACE
    assert content.metadata["data"].pop("created_at")
    assert content.metadata["data"] == {
        **stamp("t", "r1", CALLER.scope),
        "result": "send_email done",
    }


@pytest.mark.parametrize(
    ("args", "result", "kept"),
    [
        ({"to": "a" * 20_000}, "sent", True),  # the arguments are never stored, so they don't count
        ({"to": "a", "note": float("nan")}, "sent", True),  # not JSON
        ({"to": "a"}, "x" * (MAX_RESULT_CHARS + 1), False),
        ({"to": "a"}, "é" * MAX_RESULT_CHARS, False),  # over the document limit once escaped
    ],
    ids=["long-arguments", "nan-argument", "long-result", "long-escaped-result"],
)
async def test_a_result_that_doesnt_fit_is_not_kept(store, args, result, kept):
    effects = Effects()
    effects.result = result
    model = ScriptedModel(messages=iter([call("send_email", **args), AIMessage("sent")]))
    graph = agent(model, effects, [ReplaySafetyMiddleware(store)], InMemorySaver())
    await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context())
    k = key("c1", "send_email")
    content = await store.get(CONTENT_NAMESPACE, CALLER.scope, k)
    assert (content and content["result"]) == (result if kept else None)
    outcome = {"status": "ok", "kept": kept}
    assert await store.get(NAMESPACE, CALLER.scope, f"{k}:out") == outcome
    assert await store.get(NAMESPACE, CALLER.scope, k) == {**INTENT, "args": args_hash(args), **outcome}


@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (ValueError("bad"), {"status": "error", "error": "ValueError"}),
        (CredentialUnavailable("mail"), {"status": "paused"}),
    ],
    ids=["raised", "paused"],
)
async def test_a_call_without_a_result_stores_no_content(store, fake, error, outcome):
    effects = Effects()
    effects.fail = [error]
    model = ScriptedModel(messages=iter([call("send_email", to="a")]))
    graph = agent(model, effects, [ReplaySafetyMiddleware(store)], InMemorySaver())
    fake.reset_calls()
    with pytest.raises(type(error)):
        await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context())
    assert fake.total() == 4
    k = key("c1", "send_email")
    assert await store.get(CONTENT_NAMESPACE, CALLER.scope, k) is None
    assert await store.get(NAMESPACE, CALLER.scope, f"{k}:out") == outcome
    assert await store.get(NAMESPACE, CALLER.scope, k) == {**INTENT, **outcome}


async def test_an_approved_second_run_clears_the_first_ones_error(store):
    effects, saver = Effects(), InMemorySaver()
    effects.fail = [ValueError("bad")]
    model = ScriptedModel(messages=iter([call("send_email", to="a"), AIMessage("sent")]))
    graph = agent(model, effects, [ReplaySafetyMiddleware(store)], saver)
    with pytest.raises(ValueError):
        await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context())
    assert "__interrupt__" in await graph.ainvoke(None, CONFIG, context=context())
    await graph.ainvoke(Command(resume={"decisions": [{"type": "approve"}]}), CONFIG, context=context())
    assert len(effects.done) == 2
    intent = await store.get(NAMESPACE, CALLER.scope, key("c1", "send_email"))
    assert intent == {**INTENT, "status": "ok", "kept": True}


async def test_a_result_is_kept_when_the_context_has_no_run_id(store):
    model = ScriptedModel(messages=iter([call("send_email", to="a"), AIMessage("sent")]))
    graph = agent(model, Effects(), [ReplaySafetyMiddleware(store)], InMemorySaver())
    bare = SimpleNamespace(user_scope=CALLER.scope, thread_id="t")  # all that the middleware needs
    out = await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=bare)
    assert tool_messages(out)[-1].content == "send_email done"
    k = key("c1", "send_email")
    assert await store.get(NAMESPACE, CALLER.scope, f"{k}:out") == {"status": "ok", "kept": True}
    assert (await store.get(CONTENT_NAMESPACE, CALLER.scope, k))["run_id"] == ""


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
    assert fake.total() == 6  # a read (no intent), then the five of a new call


@pytest.mark.parametrize(("earlier_version", "calls"), [(False, 3), (True, 2)])
async def test_completed_call_replayed_returns_the_recorded_result(store, fake, earlier_version, calls):
    """Killed after the outcome was written but before the checkpoint: not run again."""
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    await finished(store, earlier_version=earlier_version)
    graph = agent(ScriptedModel(messages=iter([AIMessage("ok")])), effects, [ReplaySafetyMiddleware(store)], saver)
    fake.reset_calls()
    out = await graph.ainvoke(None, CONFIG, context=context())
    assert "__interrupt__" not in out and len(effects.done) == 1
    assert tool_messages(out)[-1].content == "sent #42"
    assert fake.total() == calls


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


@pytest.mark.parametrize("killed_at", ["tool", "content", "outcome"])
async def test_a_call_killed_in_the_run_after_its_pause_is_not_run_again(store, fake, killed_at):
    effects, saver = Effects(), InMemorySaver()
    effects.fail = [CredentialUnavailable("mail")]
    model = ScriptedModel(messages=iter([call("send_email", to="a")]))
    graph = agent(model, effects, [ReplaySafetyMiddleware(store)], saver)
    with pytest.raises(CredentialUnavailable):
        await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context())

    if killed_at == "tool":
        effects.kill_next = True
    else:  # the tool is done, the write after it is not
        written = CONTENT_NAMESPACE.encode() if killed_at == "content" else b":out"
        fake.fault(
            "POST",
            "sessions/",
            exc=lambda *_, **__: Killed(),
            match=lambda request, _: len(effects.done) == 2 and written in request.content,
        )
    graph = agent(ScriptedModel(messages=iter([])), effects, [ReplaySafetyMiddleware(store)], saver)
    with pytest.raises(Killed):
        await graph.ainvoke(None, CONFIG, context=context())
    assert len(effects.done) == 2

    graph = agent(ScriptedModel(messages=iter([AIMessage("sent")])), effects, [ReplaySafetyMiddleware(store)], saver)
    out = await graph.ainvoke(None, CONFIG, context=context())
    assert "__interrupt__" not in out and len(effects.done) == 2
    assert "may already have run" in tool_messages(out)[-1].content


@pytest.mark.parametrize("ends", ["killed", "raises"])
async def test_an_approved_second_run_that_stops_is_not_run_a_third_time(store, ends):
    """The stored approval must not answer for another run."""
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)

    def fresh(*replies: AIMessage):
        return agent(ScriptedModel(messages=iter(replies)), effects, [ReplaySafetyMiddleware(store)], saver)

    assert "__interrupt__" in await fresh().ainvoke(None, CONFIG, context=context())
    if ends == "killed":
        effects.kill_next = True
    else:
        effects.fail = [ValueError("bad")]
    with pytest.raises(Killed if ends == "killed" else ValueError):
        await fresh().ainvoke(Command(resume={"decisions": [{"type": "approve"}]}), CONFIG, context=context())
    out = await fresh(AIMessage("ok")).ainvoke(None, CONFIG, context=context())
    assert "__interrupt__" not in out and len(effects.done) == 2
    assert "may already have run" in tool_messages(out)[-1].content


@pytest.mark.parametrize("resend", [False, True])
async def test_the_answer_to_a_tools_own_question_never_runs_it_twice(store, resend):
    """The tool asks for an approval itself, in the shape of the replay's own question."""
    paid, kill = [], [True]

    @tool
    def pay(to: str) -> str:
        """Pay."""
        interrupt({"action_requests": [{"name": "pay", "args": {"to": to}}]})
        paid.append(to)
        if kill:
            kill.pop()
            raise Killed()
        return "paid"

    pay.metadata = {"replay_safe": False}
    saver, approve = InMemorySaver(), Command(resume={"decisions": [{"type": "approve"}]})

    def fresh(*replies: AIMessage):
        return create_deep_agent(
            model=ScriptedModel(messages=iter(replies)),
            tools=[pay],
            middleware=[ReplaySafetyMiddleware(store)],
            context_schema=RunContext,
            checkpointer=saver,
        )

    await fresh(call("pay", to="a")).ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context())
    with pytest.raises(Killed):
        await fresh().ainvoke(approve, CONFIG, context=context())
    out = await fresh(AIMessage("ok")).ainvoke(approve if resend else None, CONFIG, context=context())
    assert "__interrupt__" not in out and paid == ["a"]
    assert "may already have run" in tool_messages(out)[-1].content


async def test_a_paused_call_is_not_run_when_that_cant_be_recorded(store, fake):
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    await store.put(NAMESPACE, CALLER.scope, key("c1", "send_email") + ":out", {"status": "paused"})
    graph = agent(ScriptedModel(messages=iter([AIMessage("sorry")])), effects, [ReplaySafetyMiddleware(store)], saver)
    fake.fault("PATCH", "sessions/{id}/", status=400)
    out = await graph.ainvoke(None, CONFIG, context=context())
    assert len(effects.done) == 1
    assert "that it runs again couldn't be recorded" in tool_messages(out)[-1].content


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


@pytest.mark.parametrize("earlier_version", [False, True])
async def test_new_message_after_a_kill_shows_a_recorded_result(store, earlier_version):
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    await finished(store, earlier_version=earlier_version)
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


@pytest.mark.parametrize(
    ("failed", "outcome", "logged"),
    [
        ("content", {"status": "ok", "kept": False}, "couldn't keep the result of send_email"),
        ("outcome", None, "couldn't record the outcome for send_email"),
        ("copy", {"status": "ok", "kept": True}, "couldn't copy the stored outcome of send_email onto its intent"),
    ],
)
async def test_a_failed_write_after_the_call_is_logged_and_leaves_its_answer(
    store, fake, caplog, failed, outcome, logged
):
    model = ScriptedModel(messages=iter([call("send_email", to="a"), AIMessage("sent")]))
    graph = agent(model, Effects(), [ReplaySafetyMiddleware(store)], InMemorySaver())
    method, path = ("PATCH", "sessions/{id}/") if failed == "copy" else ("POST", "sessions/")
    needle = {"content": f'"{CONTENT_NAMESPACE}"', "outcome": ':out"', "copy": f'"{NAMESPACE}"'}[failed]
    fake.fault(method, path, status=400, match=lambda request, _: needle.encode() in request.content)
    out = await graph.ainvoke({"messages": [HumanMessage("go")]}, CONFIG, context=context())
    assert tool_messages(out)[-1].content == "send_email done"
    assert [r.getMessage() for r in caplog.records if "Replay" in r.getMessage()] == [f"Replay safety: {logged}"]
    assert await store.get(NAMESPACE, CALLER.scope, key("c1", "send_email") + ":out") == outcome
    intent = await store.get(NAMESPACE, CALLER.scope, key("c1", "send_email"))
    assert intent == {**INTENT, **(outcome if failed == "content" else {"status": "intent"})}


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


# ── retries ──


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


@pytest.mark.parametrize(
    ("status", "how"), [("ok", "not kept"), ("error", "not kept"), ("ok", "deleted"), ("ok", "unreadable")]
)
async def test_finished_call_without_a_kept_result_is_not_run_again(store, fake, status, how):
    """The outcome was written but the checkpoint wasn't."""
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    await lose_result(store, fake, how, status)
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


@pytest.mark.parametrize("how", ["not kept", "deleted", "unreadable"])
async def test_new_message_after_a_finished_call_without_a_kept_result(store, fake, how):
    effects, saver = Effects(), InMemorySaver()
    await kill_during([call("send_email", to="a")], effects, [ReplaySafetyMiddleware(store)], saver)
    await lose_result(store, fake, how)
    model = ScriptedModel(messages=iter([AIMessage("done")]))
    graph = agent(model, effects, [ReplaySafetyMiddleware(store)], saver)
    await graph.ainvoke({"messages": [HumanMessage("did it go?")]}, CONFIG, context=context())
    [seen] = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert "finished (ok)" in seen.content and "result wasn't kept" in seen.content
