"""A2A <-> AG-UI translation (pure): text chunks, interrupts, errors, and the resume contract."""

from __future__ import annotations

import pytest
from a2a.server.tasks.task_manager import append_artifact_to_task
from a2a.types import Message, Role, Task, TaskArtifactUpdateEvent, TaskState, TaskStatusUpdateEvent
from a2a.utils.errors import InvalidParamsError
from ag_ui.core import (
    Interrupt,
    RunErrorEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
)

from plugins.a2a.translate import (
    INTERRUPTS_KEY,
    TaskTranslator,
    data_part,
    interrupts_of,
    resume_data,
    resume_entries,
    resume_entry,
    resume_input,
    run_input,
    task_from_record,
    text_part,
)

APPROVAL = Interrupt(
    id="lg1:0",
    reason="tool_approval",
    message="Approve send_message?",
    response_schema={"type": "object", "properties": {"approved": {"type": "boolean"}}},
    metadata={"action": {"name": "send_message", "args": {"to": "ada@example.com"}}},
)
PENDING = [APPROVAL.model_dump(mode="json", by_alias=True, exclude_none=True)]


def msg(*parts, task_id: str = "", context_id: str = "") -> Message:
    return Message(message_id="m1", role=Role.ROLE_USER, parts=list(parts), task_id=task_id, context_id=context_id)


def text_run(*deltas: str, sub: str | None = None):
    yield RunStartedEvent(thread_id="t", run_id="r")
    yield TextMessageStartEvent(message_id="a1", subagent_run_id=sub)
    for d in deltas:
        yield TextMessageContentEvent(message_id="a1", delta=d, subagent_run_id=sub)
    yield TextMessageEndEvent(message_id="a1", subagent_run_id=sub)


def reply_text(task: Task) -> str:
    """The reply artifact's text: chunks arrive as one part each."""
    return "".join(p.text for p in task.artifacts[0].parts)


def rebuild(events) -> Task:
    task = Task(id="task", context_id="ctx")
    for e in events:
        if isinstance(e, TaskArtifactUpdateEvent):
            append_artifact_to_task(task, e)
    return task


def test_text_turn_streams_chunks_and_completes():
    tr = TaskTranslator("task", "ctx")
    out = [
        o for e in [*text_run("Hel", "lo", " there"), RunFinishedEvent(thread_id="t", run_id="r")] for o in tr.feed(e)
    ]
    chunks = [o for o in out if isinstance(o, TaskArtifactUpdateEvent)]
    assert [c.append for c in chunks] == [False, True, True]
    assert [c.last_chunk for c in chunks] == [False, False, True]
    assert reply_text(rebuild(out)) == "Hello there"
    assert isinstance(out[-1], TaskStatusUpdateEvent)
    assert out[-1].status.state == TaskState.TASK_STATE_COMPLETED
    task = tr.task()
    assert task.status.state == TaskState.TASK_STATE_COMPLETED and task.artifacts[0].parts[0].text == "Hello there"


def test_subagent_text_is_not_the_reply():
    tr = TaskTranslator("task", "ctx")
    out = [
        o
        for e in [*text_run("inner", sub="s1"), *text_run("outer"), RunFinishedEvent(thread_id="t", run_id="r")]
        for o in tr.feed(e)
    ]
    assert reply_text(rebuild(out)) == "outer"


def test_two_text_messages_are_separated():
    tr = TaskTranslator("task", "ctx")
    for e in [*text_run("Checking."), *text_run("Done."), RunFinishedEvent(thread_id="t", run_id="r")]:
        tr.feed(e)
    assert tr.task().artifacts[0].parts[0].text == "Checking.\n\nDone."


def test_interrupt_is_input_required_with_data_part():
    tr = TaskTranslator("task", "ctx")
    finished = RunFinishedEvent(thread_id="t", run_id="r", outcome={"type": "interrupt", "interrupts": [APPROVAL]})
    (status,) = tr.feed(finished)
    assert isinstance(status, TaskStatusUpdateEvent)
    assert status.status.state == TaskState.TASK_STATE_INPUT_REQUIRED
    (interrupt,) = interrupts_of(status.status.message)
    assert interrupt == {
        "id": "lg1:0",
        "reason": "tool_approval",
        "message": "Approve send_message?",
        "responseSchema": APPROVAL.response_schema,
        "metadata": APPROVAL.metadata,
    }
    assert status.status.message.parts[0].text == "Approve send_message?"
    assert tr.state == "input-required" and tr.interrupts == PENDING


def test_run_error_and_exception_fail():
    tr = TaskTranslator("task", "ctx")
    (status,) = tr.feed(RunErrorEvent(message="Model timed out"))
    assert isinstance(status, TaskStatusUpdateEvent)
    assert (
        status.status.state == TaskState.TASK_STATE_FAILED and status.status.message.parts[0].text == "Model timed out"
    )
    tr = TaskTranslator("task", "ctx")
    tr.feed(TextMessageContentEvent(message_id="a", delta="partial"))
    out = tr.fail(RuntimeError("boom"))
    assert isinstance(out[0], TaskArtifactUpdateEvent) and isinstance(out[-1], TaskStatusUpdateEvent)
    assert out[0].last_chunk and out[-1].status.message.parts[0].text == "RuntimeError: boom"


def test_run_input_uses_a_fresh_message_id():
    first = run_input(msg(text_part("hi")), thread_id="ctx", run_id="r1")
    again = run_input(msg(text_part("hi")), thread_id="ctx", run_id="r2")
    assert first.messages[0].content == "hi" and first.messages[0].id != "m1"
    assert first.messages[0].id != again.messages[0].id
    with pytest.raises(InvalidParamsError):
        run_input(msg(data_part({"x": 1})), thread_id="ctx", run_id="r")


def test_resume_data_part():
    entries = [resume_entry("lg1:0", "resolved", {"approved": True})]
    data = resume_input(msg(data_part(resume_data(entries))), thread_id="ctx", run_id="r", pending=PENDING)
    assert data.resume is not None
    (entry,) = data.resume
    assert (entry.interrupt_id, entry.status, entry.payload) == ("lg1:0", "resolved", {"approved": True})


@pytest.mark.parametrize(("word", "approved"), [("approve", True), (" Reject ", False), ("APPROVED", True)])
def test_resume_text_shortcut(word, approved):
    assert resume_entries(msg(text_part(word)), PENDING) == [resume_entry("lg1:0", "resolved", {"approved": approved})]


@pytest.mark.parametrize(
    ("parts", "pending", "match"),
    [
        ([data_part(resume_data([resume_entry("nope", "resolved", {})]))], PENDING, "Unknown interrupt"),
        ([data_part(resume_data([]))], PENDING, "missing"),
        ([data_part(resume_data([resume_entry("lg1:0", "maybe")]))], PENDING, "status"),
        ([text_part("approve")], [{"id": "c1", "reason": "credential_required"}], "tool approvals only"),
        ([text_part("sure, go ahead")], PENDING, "awaiting input"),
        ([data_part({"resume": "yes"})], PENDING, "list"),
    ],
)
def test_resume_errors(parts, pending, match):
    with pytest.raises(InvalidParamsError, match=match):
        resume_entries(msg(*parts), pending)


def test_task_from_record_round_trips():
    task = task_from_record({"task_id": "t1", "context_id": "c1", "state": "input-required", "interrupts": PENDING})
    assert task.status.state == TaskState.TASK_STATE_INPUT_REQUIRED and interrupts_of(task.status.message) == PENDING
    done = task_from_record({"task_id": "t1", "context_id": "c1", "state": "completed", "reply": "ok"})
    assert done.artifacts[0].parts[0].text == "ok"
    failed = task_from_record({"task_id": "t1", "context_id": "c1", "state": "failed", "error": "bad"})
    assert failed.status.message.parts[0].text == "bad"
    assert INTERRUPTS_KEY == "interrupts"
