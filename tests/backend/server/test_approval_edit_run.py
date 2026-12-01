"""Approval with edited arguments, end to end through ``AgentRunner.run`` (fake Gateway + Memory
Service): an AG-UI answer ``{approved: true, args}`` becomes LangChain's ``edit`` decision, the
tool body runs only with the edited args, every middleware outside HITL (tracing, plugins) sees
the edited args too, and the tool result the browser gets says what ran. A policy without
``edit`` rejects an edit; it never runs the original call."""

from __future__ import annotations

import json
from typing import Any

import pytest
from ag_ui.core import EventType
from deepagents import FilesystemPermission
from langchain.agents.middleware import AgentMiddleware
from langchain_core.tools import tool

import backend.graph
from backend.extensions import hookimpl
from backend.loader import Profile
from tests.fakes.gateway import FakeGateway, ok, tool_call
from tests.fakes.runner_rig import Rig, install, run

EDITABLE = {"allowed_decisions": ["approve", "edit", "reject"]}
SCHEMA = {
    "type": "object",
    "properties": {"target": {"type": "string"}, "note": {"type": "string"}},
    "required": ["target"],
    "additionalProperties": False,
}
ORIGINAL = {"target": "prod", "note": "ship it"}
EDITED = {"target": "staging", "note": "try first"}
NOTICE = "a human reviewer replaced this tool call"
EXECUTED = f"Executed instead: deploy with arguments {json.dumps(EDITED)}"

ran: list[tuple[str, str]] = []


@tool
def deploy(target: str, note: str = "") -> str:
    """Deploy the target."""
    ran.append((target, note))
    return f"deployed {target}"


class Recorder(AgentMiddleware):
    """A plugin middleware that checks a call before it runs (like jdbc's read-only check)."""

    name = "Recorder"

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[dict[str, Any]] = []

    async def awrap_tool_call(self, request, handler):
        if request.tool_call["name"] == "deploy":
            self.seen.append(dict(request.tool_call["args"]))
        return await handler(request)


class RecorderPlugin:
    name = "recorder"

    def __init__(self, recorder: Recorder) -> None:
        self.recorder = recorder

    @hookimpl
    def agent_middleware(self):
        return [self.recorder]


@pytest.fixture
async def rig(fake, monkeypatch):
    ran.clear()
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    backend.graph.get_profile.cache_clear()
    rig = Rig(gateway, fake, {"agent_profile": "edit-test"})

    def use(profile: Profile) -> None:
        monkeypatch.setitem(backend.graph.PROFILES, "edit-test", lambda: profile)

    rig.use = use
    yield rig
    await rig.aclose()
    backend.graph.get_profile.cache_clear()


async def go(services, thread, text=None, *, payload=None, interrupts=()):
    resume = None
    if payload is not None:
        resume = [{"interruptId": i.id, "status": "resolved", "payload": payload} for i in interrupts]
    result = await run(services, thread, text, resume=resume)
    assert result.finished, (result.types(), result.error)
    return result


def tool_results(result) -> list[str]:
    """The tool results the browser keeps: the ToolMessages in the run's last MESSAGES_SNAPSHOT
    (the streamed TOOL_CALL_RESULT carries the raw tool output, before HITL's notice)."""
    snaps = [e for e in result.events if e.type == EventType.MESSAGES_SNAPSHOT]
    return [m.content for m in snaps[-1].messages if m.role == "tool"] if snaps else []


def streamed_tool_args(result, call_id: str) -> list[dict[str, Any]]:
    return [
        json.loads(e.delta) for e in result.events if e.type == EventType.TOOL_CALL_ARGS and e.tool_call_id == call_id
    ]


def deploy_profile(entry: Any, **extra: Any) -> Profile:
    return Profile("Main.", tools=[deploy], interrupt_on={"deploy": entry}, **extra)


async def test_edit_runs_tool_with_edited_args_only(rig, spans):
    recorder = Recorder()
    rig.use(deploy_profile({**EDITABLE, "args_schema": SCHEMA}))
    s = rig.services(plugins=(RecorderPlugin(recorder),), otel_capture_message_content=True)
    rig.gateway.script(tool_call("deploy", ORIGINAL, "c_dep"))
    first = await go(s, "t1", "deploy prod")
    (interrupt,) = first.interrupts()
    assert interrupt.reason == "tool_approval"
    assert interrupt.metadata["action"] == {"name": "deploy", "args": ORIGINAL}
    assert interrupt.metadata["allowed_decisions"] == EDITABLE["allowed_decisions"]
    assert interrupt.metadata["args_schema"] == SCHEMA  # from INTERRUPT_ON, via the factory
    assert ran == []

    rig.gateway.script(ok("Deployed staging."))
    second = await go(s, "t1", payload={"approved": True, "args": EDITED}, interrupts=first.interrupts())
    assert second.interrupts() == []
    assert ran == [("staging", "try first")]  # the original args never ran
    # Outer middleware (a plugin's pre-run check) saw only the edited args.
    assert recorder.seen == [EDITED]
    # So did the tracing span: the audit trail matches what ran.
    (span,) = [x for x in spans.get_finished_spans() if x.name.startswith("execute_tool deploy")]
    assert json.loads(span.attributes["gen_ai.tool.call.arguments"]) == EDITED
    # The tool result the browser (and the model) gets states what ran, and the resumed run
    # streams the call with the args that ran. (The AIMessage, and so the history's original
    # call, keeps the model's args: a known gap, the ToolMessage notice is the record.)
    (result,) = tool_results(second)
    assert NOTICE in result and EXECUTED in result and "deployed staging" in result
    assert streamed_tool_args(second, "c_dep") == [EDITED]
    # The model's next request carries the same notice in the ToolMessage.
    tool_messages = [m for m in rig.gateway.requests[-1]["messages"] if m.get("role") == "tool"]
    assert EXECUTED in tool_messages[-1]["content"]


async def test_tracing_span_has_no_args_when_capture_off(rig, spans):
    rig.use(deploy_profile(EDITABLE))
    s = rig.services()
    rig.gateway.script(tool_call("deploy", ORIGINAL, "c_dep"))
    first = await go(s, "t1", "deploy prod")
    rig.gateway.script(ok("Done."))
    await go(s, "t1", payload={"approved": True, "args": EDITED}, interrupts=first.interrupts())
    assert ran == [("staging", "try first")]
    text = "".join(json.dumps(dict(x.attributes or {})) for x in spans.get_finished_spans())
    assert "staging" not in text and "try first" not in text and "gen_ai.tool.call.arguments" not in text


async def test_edit_on_approve_reject_tool_does_not_run(rig):
    rig.use(deploy_profile({"allowed_decisions": ["approve", "reject"]}))
    s = rig.services()
    rig.gateway.script(tool_call("deploy", ORIGINAL, "c_dep"))
    first = await go(s, "t1", "deploy prod")
    (interrupt,) = first.interrupts()
    assert "args_schema" not in interrupt.metadata

    rig.gateway.script(ok("Not deployed."))
    second = await go(s, "t1", payload={"approved": True, "args": EDITED}, interrupts=first.interrupts())
    assert ran == []  # neither the edited nor the original call ran
    (result,) = tool_results(second)
    assert "User rejected the tool call for `deploy`" in result and "Edits aren't allowed" in result


async def test_plain_approve_still_runs_original(rig):
    rig.use(deploy_profile(EDITABLE))
    s = rig.services()
    rig.gateway.script(tool_call("deploy", ORIGINAL, "c_dep"))
    first = await go(s, "t1", "deploy prod")
    rig.gateway.script(ok("Done."))
    second = await go(s, "t1", payload={"approved": True}, interrupts=first.interrupts())
    assert ran == [("prod", "ship it")]
    (result,) = tool_results(second)
    assert NOTICE not in result


async def test_true_gate_edit_runs_only_edited_args(rig):
    """A ``True`` gate allows every decision, so it is editable now (it used to approve the
    original call whatever the reviewer edited)."""
    rig.use(deploy_profile(True))
    s = rig.services()
    rig.gateway.script(tool_call("deploy", ORIGINAL, "c_dep"))
    first = await go(s, "t1", "deploy prod")
    (interrupt,) = first.interrupts()
    assert "edit" in interrupt.metadata["allowed_decisions"]
    rig.gateway.script(ok("Done."))
    await go(s, "t1", payload={"approved": True, "args": EDITED}, interrupts=first.interrupts())
    assert ran == [("staging", "try first")]


async def test_edit_in_subagent_runs_edited_args(rig, spans):
    """The edit survives the ``task`` tool's interrupt propagation and the subagent's own HITL;
    the resume goes through AgentAdapter, so the open interrupt comes from the checkpoint."""
    helper = {"name": "helper", "description": "Deploys things.", "system_prompt": "You deploy.", "tools": ["deploy"]}
    rig.use(deploy_profile(EDITABLE, subagents=[helper], subagent_only_tools=frozenset({"deploy"})))
    s = rig.services(otel_capture_message_content=True)
    rig.gateway.script(
        tool_call("task", {"description": "Deploy prod", "subagent_type": "helper"}, "c_task"),
        tool_call("deploy", ORIGINAL, "c_dep"),
    )
    first = await go(s, "t1", "deploy prod")
    (interrupt,) = first.interrupts()
    assert interrupt.metadata["action"] == {"name": "deploy", "args": ORIGINAL}
    assert "edit" in interrupt.metadata["allowed_decisions"]
    assert ran == []

    rig.gateway.script(ok("Deployed staging."), ok("Done."))
    second = await go(s, "t1", payload={"approved": True, "args": EDITED}, interrupts=first.interrupts())
    assert second.interrupts() == []
    assert ran == [("staging", "try first")]
    # The subagent's tracing span (base middleware reaches subagents) recorded the edited args.
    (span,) = [x for x in spans.get_finished_spans() if x.name.startswith("execute_tool deploy")]
    assert json.loads(span.attributes["gen_ai.tool.call.arguments"]) == EDITED


class FsProfile(Profile):
    @property
    def permissions(self):
        return [
            FilesystemPermission(operations=["write"], paths=["/secrets/**"], mode="deny"),
            FilesystemPermission(operations=["write"], paths=["/drafts/**"], mode="interrupt"),
        ]


async def test_fs_interrupt_edit_to_denied_path_is_refused(rig):
    """deepagents' FS-permission gates allow ``edit``; an edit to a denied path re-enters the
    tool, whose own deny check refuses it."""
    rig.use(FsProfile("Main."))
    s = rig.services()
    rig.gateway.script(tool_call("write_file", {"file_path": "/drafts/a.md", "content": "hi"}, "c_w"))
    first = await go(s, "t1", "write a draft")
    (interrupt,) = first.interrupts()
    assert interrupt.metadata["action"]["name"] == "write_file"
    assert "edit" in interrupt.metadata["allowed_decisions"]

    rig.gateway.script(ok("Done."))
    edited = {"file_path": "/secrets/token.txt", "content": "hi"}
    second = await go(s, "t1", payload={"approved": True, "args": edited}, interrupts=first.interrupts())
    (result,) = tool_results(second)
    assert "Error: permission denied for write on /secrets/token.txt" in result
    snapshots = [e.snapshot for e in second.events if e.type == EventType.STATE_SNAPSHOT]
    assert not any("/secrets/token.txt" in ((snap or {}).get("files") or {}) for snap in snapshots)


async def test_approve_unchanged_on_edit_only_gate_runs_original(rig):
    """A gate without ``approve``: the panel's plain approval (no args) becomes an edit with the
    call's own args, which HITL accepts, instead of an ``approve`` it would raise on."""
    rig.use(deploy_profile({"allowed_decisions": ["edit", "reject"]}))
    s = rig.services()
    rig.gateway.script(tool_call("deploy", ORIGINAL, "c_dep"))
    first = await go(s, "t1", "deploy prod")
    rig.gateway.script(ok("Done."))
    second = await go(s, "t1", payload={"approved": True}, interrupts=first.interrupts())
    assert second.interrupts() == []
    assert ran == [("prod", "ship it")]


async def test_refused_edit_on_gate_without_reject_keeps_approval_pending(rig):
    """A gate without ``reject``: an edit the server refuses can't become a rejection, so the
    answer is refused before resuming. Nothing runs, the approval stays open, and a valid
    answer then resumes it."""
    rig.use(
        deploy_profile(
            {
                "allowed_decisions": ["approve", "edit"],
                "args_schema": {
                    **SCHEMA,
                    "properties": {**SCHEMA["properties"], "target": {"type": "string", "enum": ["prod", "staging"]}},
                },
            }
        )
    )
    s = rig.services()
    rig.gateway.script(tool_call("deploy", ORIGINAL, "c_dep"))
    first = await go(s, "t1", "deploy prod")
    (interrupt,) = first.interrupts()

    bad = [
        {"interruptId": interrupt.id, "status": "resolved", "payload": {"approved": True, "args": {"target": "dev"}}}
    ]
    refused = await run(s, "t1", resume=bad)
    assert refused.failed and not refused.finished
    errors = [e.message for e in refused.events if e.type == EventType.RUN_ERROR]
    assert errors and "`deploy` can't be declined" in errors[-1] and "dev" not in errors[-1]
    assert ran == []

    rig.gateway.script(ok("Done."))
    second = await go(s, "t1", payload={"approved": True, "args": EDITED}, interrupts=[interrupt])
    assert second.interrupts() == []
    assert ran == [("staging", "try first")]
