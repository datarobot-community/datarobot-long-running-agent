"""The mem0 plugin end to end: AgentRunner.run with the fake Gateway and Memory Service and the
in-memory mem0 gateway (tests/fakes/mem0.py)."""

from __future__ import annotations

import asyncio
import json
import logging

import pytest

from backend.platform.identity import Caller, scope_for
from backend.platform.threads import thread_key
from plugins.mem0 import Mem0Plugin
from tests.backend.test_plugin_host import PLUGIN_ENV
from tests.fakes.gateway import FakeGateway, ok, tool_call
from tests.fakes.mem0 import FakeMem0Gateway
from tests.fakes.memory import SPACE_ID
from tests.fakes.runner_rig import CALLER, Rig, install, run

APP = SPACE_ID  # the default MEM0_AGENT_ID is the app's memory space
FACT = "Favorite color is teal"
SECRET = "dr-tok-SECRET-123"  # gitleaks:allow
ALICE = Caller("alice@example.com", scope_for("alice@example.com"))
BOB = Caller("bob@example.com", scope_for("bob@example.com"))


@pytest.fixture
async def rig(fake, monkeypatch):
    for name in PLUGIN_ENV:
        monkeypatch.delenv(name, raising=False)
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    rig = Rig(gateway, fake, {"agent_profile": "bare"})
    yield rig
    await rig.aclose()


class Started:
    def __init__(self, rig: Rig, gateway: FakeMem0Gateway, **overrides) -> None:
        self.mem0 = gateway
        self.plugin = Mem0Plugin(gateway=gateway)
        section = {"recall_timeout": 1.0, "extract_timeout": 10.0, **overrides.pop("mem0", {})}
        self.services = rig.services((self.plugin,), mem0=section, **overrides)

    async def drain(self) -> None:
        await self.plugin.scheduler.drain(10)


@pytest.fixture
async def started(rig):
    stack = []

    async def make(gateway: FakeMem0Gateway | None = None, **overrides) -> Started:
        s = Started(rig, gateway or FakeMem0Gateway(), **overrides)
        lifespan = s.services.extensions.lifespan()
        await lifespan.__aenter__()
        stack.append(lifespan)
        return s

    yield make
    for lifespan in reversed(stack):
        await lifespan.__aexit__(None, None, None)


def system_text(request: dict) -> str:
    parts = []
    for m in request["messages"]:
        if m["role"] == "system":
            content = m["content"]
            parts.append(content if isinstance(content, str) else " ".join(p.get("text", "") for p in content))
    return "\n".join(parts)


async def graph_state(services, thread: str, caller: Caller = CALLER) -> dict:
    config = {"configurable": {"thread_id": thread_key(caller.scope, thread)}}
    return (await services.runner.adapter.graph.aget_state(config)).values


async def test_recall_reaches_the_model_and_the_checkpoint_but_not_messages_or_history(rig, started):
    mem0 = FakeMem0Gateway()
    mem0.seed(CALLER.scope, APP, FACT)
    s = await started(mem0)
    rig.gateway.script(ok("Teal, I believe."))
    result = await run(s.services, "t1", "What is my favorite color?")
    assert result.finished and not result.failed
    assert mem0.searches == [
        {"query": "What is my favorite color?", "filters": {"user_id": CALLER.scope, "agent_id": APP}, "top_k": 5}
    ]
    assert FACT in system_text(rig.gateway.requests[0])
    assert [m for m in rig.gateway.requests[0]["messages"] if m["role"] == "user" and FACT in str(m["content"])] == []
    snapshots = [e for e in result.events if e.type.value in ("MESSAGES_SNAPSHOT", "STATE_SNAPSHOT")]
    assert snapshots and all(FACT not in e.model_dump_json() for e in snapshots)  # private state
    recorded = (await graph_state(s.services, "t1"))["mem0_recall"]  # in the checkpoint
    assert recorded["user"] == CALLER.scope and FACT in recorded["block"] and len(recorded["block"]) <= 2000
    history = await s.services.threads.history(CALLER.scope, "t1")
    assert FACT not in json.dumps(history, default=str)
    recalls = [e.value for e in result.events if e.type.value == "CUSTOM" and e.name == "memory_recall"]
    assert recalls == [{"messageId": recorded["key"], "memories": [FACT]}]  # the live stream shows them
    await s.drain()


async def test_a_threshold_keeps_unrelated_memories_out(rig, started):
    mem0 = FakeMem0Gateway()
    mem0.seed(CALLER.scope, APP, "Interested in black holes")
    s = await started(mem0, mem0={"threshold": 0.5})
    rig.gateway.script(ok("Cloning."))
    result = await run(s.services, "t1", "Clone torvalds/linux")
    assert result.finished and "black holes" not in system_text(rig.gateway.requests[0])
    assert not [e for e in result.events if e.type.value == "CUSTOM" and e.name == "memory_recall"]
    await s.drain()


async def test_a_resumed_turn_on_another_replica_reuses_the_recorded_recall(rig, started):
    """The turn parks at an approval; mem0's answer changes; another replica (fresh
    plugin, no process state) resumes it. The model sees the recall the turn started with, and
    the second replica doesn't search."""
    first_mem0 = FakeMem0Gateway()
    first_mem0.seed(CALLER.scope, APP, FACT)
    a = await started(first_mem0, agent_profile="default")
    rig.gateway.script(tool_call("send_message", {"to": "ada@example.com", "body": "hi"}))
    (interrupt,) = (await run(a.services, "t1", "Tell Ada my favorite color")).interrupts()
    assert FACT in system_text(rig.gateway.requests[-1])

    second_mem0 = FakeMem0Gateway()
    second_mem0.seed(CALLER.scope, APP, "Favorite color is crimson")
    b = await started(second_mem0, agent_profile="default")
    rig.gateway.script(ok("Sent."))
    resumed = await run(
        b.services, "t1", resume=[{"interruptId": interrupt.id, "status": "resolved", "payload": {"approved": True}}]
    )
    assert resumed.finished and not resumed.failed
    system = system_text(rig.gateway.requests[-1])
    assert FACT in system and "crimson" not in system
    assert second_mem0.searches == [] and len(first_mem0.searches) == 1
    await a.drain()
    await b.drain()


async def test_the_turn_is_extracted_after_the_run(rig, started):
    s = await started()
    rig.gateway.script(ok("Noted, teal."))
    result = await run(s.services, "t1", "My favorite color is teal")
    assert result.finished
    await s.drain()
    assert s.mem0.adds == [
        {
            "messages": [
                {"role": "user", "content": "My favorite color is teal"},
                {"role": "assistant", "content": "Noted, teal."},
            ],
            "user_id": CALLER.scope,
            "agent_id": APP,
        }
    ]


async def test_slow_extraction_does_not_delay_the_run(rig, started):
    s = await started(FakeMem0Gateway(delay={"add": 5}))
    rig.gateway.script(ok("Noted."))
    result = await run(s.services, "t1", "I live in Lisbon")
    assert result.finished and "RUN_ERROR" not in result.types()
    assert result.elapsed < 2
    assert len(s.plugin.scheduler.tasks) == 1  # still running in the background
    s.mem0.delay.clear()
    for task in list(s.plugin.scheduler.tasks):
        task.cancel()


@pytest.mark.parametrize("failure", [RuntimeError("boom"), "http503"], ids=["exception", "5xx"])
async def test_failing_extraction_is_logged_not_raised(rig, started, caplog, failure):
    import httpx

    if failure == "http503":
        request = httpx.Request("POST", "http://x/v3/memories/add/")
        failure = httpx.HTTPStatusError("unavailable", request=request, response=httpx.Response(503, request=request))
    s = await started(FakeMem0Gateway(fail={"add": failure}))
    rig.gateway.script(ok("Noted."))
    caplog.set_level(logging.WARNING)
    result = await run(s.services, "t1", "I live in Lisbon")
    assert result.finished and "RUN_ERROR" not in result.types()
    await s.drain()
    assert "mem0.add failed" in caplog.text


async def test_failing_recall_degrades_to_no_memories(rig, started, caplog):
    s = await started(FakeMem0Gateway(fail={"search": RuntimeError("down")}))
    s.mem0.seed(CALLER.scope, APP, FACT)
    rig.gateway.script(ok("I don't know."))
    result = await run(s.services, "t1", "What is my favorite color?")
    assert result.finished and not result.failed
    assert FACT not in system_text(rig.gateway.requests[0])
    assert "mem0 recall failed (RuntimeError)" in caplog.text
    await s.drain()


async def test_slow_recall_is_bounded_by_the_deadline(rig, started):
    s = await started(FakeMem0Gateway(delay={"search": 10}), mem0={"recall_timeout": 0.1})
    rig.gateway.script(ok("Hi."))
    result = await run(s.services, "t1", "Hello")
    assert result.finished and not result.failed and result.elapsed < 2
    await s.drain()


async def test_users_never_recall_each_others_memories(rig, started):
    s = await started()
    rig.gateway.script(ok("Noted, teal."))
    await run(s.services, "ta", "My favorite color is teal", caller=ALICE)
    await s.drain()
    assert s.mem0.adds[0]["user_id"] == ALICE.scope

    rig.gateway.script(ok("I don't know."))
    await run(s.services, "tb", "What is my favorite color?", caller=BOB)
    assert s.mem0.searches[-1]["filters"] == {"user_id": BOB.scope, "agent_id": APP}
    assert "teal" not in system_text(rig.gateway.requests[-1])
    assert all(search["filters"]["user_id"] != ALICE.scope for search in s.mem0.searches[1:])

    rig.gateway.script(ok("Teal."))
    await run(s.services, "ta2", "What is my favorite color?", caller=ALICE)
    assert "teal" in system_text(rig.gateway.requests[-1])
    await s.drain()


async def test_a_turn_paused_for_approval_is_extracted_once_after_it_resumes(rig, started):
    s = await started(agent_profile="default")
    rig.gateway.script(tool_call("send_message", {"to": "ada@example.com", "body": "teal"}))
    first = await run(s.services, "t1", "Tell Ada my favorite color is teal")
    (interrupt,) = first.interrupts()
    await asyncio.sleep(0)
    assert s.mem0.adds == [] and not s.plugin.scheduler.tasks  # nothing while interrupted
    searches_before = len(s.mem0.searches)

    rig.gateway.script(ok("Sent to Ada."))
    resumed = await run(
        s.services, "t1", resume=[{"interruptId": interrupt.id, "status": "resolved", "payload": {"approved": True}}]
    )
    assert resumed.finished and not resumed.failed
    await s.drain()
    assert len(s.mem0.adds) == 1
    assert s.mem0.adds[0]["messages"] == [
        {"role": "user", "content": "Tell Ada my favorite color is teal"},
        {"role": "assistant", "content": "Sent to Ada."},
    ]
    # One search for the paused run; the resume reuses the recall recorded in the checkpoint.
    assert searches_before == 1 and len(s.mem0.searches) == 1


async def test_no_token_in_logs_or_events(rig, started, caplog):
    caplog.set_level(logging.DEBUG)
    s = await started(
        FakeMem0Gateway(fail={"search": RuntimeError(SECRET), "add": RuntimeError(SECRET)}), datarobot_api_token=SECRET
    )
    rig.gateway.script(ok("Noted."))
    result = await run(s.services, "t1", "My favorite color is teal")
    assert result.finished
    await s.drain()
    assert "mem0 recall failed" in caplog.text and "mem0.add failed" in caplog.text
    assert SECRET not in caplog.text
    assert all(SECRET not in e.model_dump_json() for e in result.events)


async def test_extraction_span_is_in_the_runs_trace(rig, started, spans):
    s = await started()
    rig.gateway.script(ok("Noted."))
    await run(s.services, "t1", "I live in Lisbon")
    await s.drain()
    (add,) = [span for span in spans.get_finished_spans() if span.name == "mem0.add"]
    (search,) = [span for span in spans.get_finished_spans() if span.name == "mem0.search"]
    assert add.parent is not None and add.context.trace_id == search.context.trace_id
    assert "mem0.recall_ms" in search.attributes and search.attributes["mem0.outcome"] == "ok"


async def test_memory_service_cost_is_one_checkpoint_per_completed_run(rig, started, fake):
    """The before_agent node (recall, recorded in state) and the after_agent node each add one
    checkpoint (2 appends) per completed run, whatever the number of model calls. mem0's own
    calls go to the mem0 gateway."""

    async def cost(services) -> int:
        fake.reset_calls()
        rig.gateway.script(tool_call("get_current_time", {"timezone": "Europe/Lisbon"}, "c1"), ok("It is noon."))
        result = await run(services, f"t-{len(rig.built)}", "What time is it in Lisbon?")
        assert result.finished and not result.failed
        return fake.total()

    plain = await cost(rig.services(agent_profile="default"))
    s = await started(agent_profile="default")
    with_mem0 = await cost(s.services)
    await s.drain()
    assert len(s.mem0.searches) == 1 and len(s.mem0.adds) == 1  # two model calls, one search
    assert with_mem0 - plain == 4, (plain, with_mem0)
