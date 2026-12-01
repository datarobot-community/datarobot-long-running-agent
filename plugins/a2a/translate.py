"""A2A <-> AG-UI translation: inbound messages to ``RunAgentInput``, AG-UI run events to A2A
task events, and the human-in-the-loop wire contract both halves share.

Mechanics: imports a2a-sdk, ag-ui and protobuf only, nothing from ``backend.*``.

The HITL contract (the plugin README has examples in both wire dialects):

* A run that ends with ``RUN_FINISHED(outcome=interrupt)`` ends its task in ``input-required``.
  The status message has a text part (the interrupt messages) and a DataPart
  ``{"interrupts": [{id, reason, message, responseSchema, metadata}]}``: the pending AG-UI
  interrupts as the AG-UI wire format spells them.
* The answer is a message on the same ``taskId`` with a DataPart
  ``{"resume": [{"interruptId", "status": "resolved"|"cancelled", "payload"}]}`` (one entry per
  pending interrupt), or, when every pending interrupt is a ``tool_approval``, the text
  ``approve`` or ``reject``. It becomes ``RunAgentInput.resume[]``.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping
from typing import Any

from ag_ui.core import BaseEvent, EventType, RunAgentInput, TextMessageContentEvent
from google.protobuf import json_format, struct_pb2

from a2a.types import (
    Artifact,
    Message,
    Part,
    Role,
    Task,
    TaskArtifactUpdateEvent,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
)
from a2a.utils.errors import InvalidParamsError

INTERRUPTS_KEY = "interrupts"
RESUME_KEY = "resume"
REPLY_ARTIFACT = "reply"
APPROVAL_REASON = "tool_approval"
SHORTCUTS = {"approve": True, "approved": True, "reject": False, "rejected": False}

# By A2A state name (the v0.3 spelling), for records, logs and the client.
STATE_NAMES = {
    TaskState.TASK_STATE_SUBMITTED: "submitted",
    TaskState.TASK_STATE_WORKING: "working",
    TaskState.TASK_STATE_INPUT_REQUIRED: "input-required",
    TaskState.TASK_STATE_COMPLETED: "completed",
    TaskState.TASK_STATE_FAILED: "failed",
    TaskState.TASK_STATE_CANCELED: "canceled",
    TaskState.TASK_STATE_REJECTED: "rejected",
    TaskState.TASK_STATE_AUTH_REQUIRED: "auth-required",
}
STATES = {name: state for state, name in STATE_NAMES.items()}


# ── parts ──
def text_part(text: str) -> Part:
    return Part(text=text)


def data_part(data: Mapping[str, Any]) -> Part:
    return Part(data=json_format.ParseDict(dict(data), struct_pb2.Value()))  # ty: ignore[missing-attribute]  # protobuf generates Value at runtime


def part_data(part: Part) -> Any:
    """A DataPart's JSON value (protobuf ``Value``: numbers come back as floats)."""
    return json_format.MessageToDict(part.data) if part.HasField("data") else None


def text_of(message: Message | None) -> str:
    if message is None:
        return ""
    return "\n".join(p.text for p in message.parts if p.WhichOneof("content") == "text")


def data_parts(message: Message | None) -> list[Any]:
    if message is None:
        return []
    return [part_data(p) for p in message.parts if p.WhichOneof("content") == "data"]


def agent_message(parts: Iterable[Part], *, task_id: str, context_id: str) -> Message:
    return Message(
        message_id=str(uuid.uuid4()), role=Role.ROLE_AGENT, parts=list(parts), task_id=task_id, context_id=context_id
    )


# ── the shared HITL wire shapes ──
def resume_entry(interrupt_id: str, status: str, payload: Any = None) -> dict[str, Any]:
    entry: dict[str, Any] = {"interruptId": interrupt_id, "status": status}
    if payload is not None:
        entry["payload"] = payload
    return entry


def resume_data(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """The DataPart value answering an ``input-required`` task (client and server use this)."""
    return {RESUME_KEY: entries}


def interrupt_dicts(interrupts: Iterable[Any]) -> list[dict[str, Any]]:
    """AG-UI ``Interrupt``s (or their dicts) as the AG-UI wire format spells them."""
    return [
        i if isinstance(i, dict) else i.model_dump(mode="json", by_alias=True, exclude_none=True) for i in interrupts
    ]


def interrupts_of(message: Message | None) -> list[dict[str, Any]]:
    """The pending interrupts an ``input-required`` status message lists (empty if none)."""
    for data in data_parts(message):
        if isinstance(data, dict) and isinstance(data.get(INTERRUPTS_KEY), list):
            return [i for i in data[INTERRUPTS_KEY] if isinstance(i, dict) and i.get("id")]
    return []


# ── inbound: A2A message -> RunAgentInput ──
def _base_input(thread_id: str, run_id: str, **extra: Any) -> RunAgentInput:
    body = {
        "threadId": thread_id,
        "runId": run_id,
        "messages": [],
        "tools": [],
        "context": [],
        "state": {},
        "forwardedProps": {},
        **extra,
    }
    return RunAgentInput.model_validate(body)


def run_input(message: Message, *, thread_id: str, run_id: str) -> RunAgentInput:
    """A new turn: the message's text as one user message.

    The AG-UI message id is fresh, never the A2A ``messageId``: ag-ui-langgraph time-travels
    (regenerates) when the last user message id is already in the checkpoint, so a client
    retrying with the same ``messageId`` would fork the thread.
    """
    text = text_of(message).strip()
    if not text:
        raise InvalidParamsError(message="The message has no text part")
    user = {"id": str(uuid.uuid4()), "role": "user", "content": text}
    return _base_input(thread_id, run_id, messages=[user])


def resume_entries(message: Message, pending: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The resume entries a follow-up message carries for the ``pending`` AG-UI interrupts.

    Every pending interrupt must be answered, and only those: an unknown id, a missing answer,
    or the ``approve``/``reject`` shortcut while a non-approval interrupt is pending raises
    ``InvalidParamsError``.
    """
    ids = {i["id"] for i in pending}
    for data in data_parts(message):
        if isinstance(data, dict) and RESUME_KEY in data:
            raw = data[RESUME_KEY]
            if not isinstance(raw, list) or not all(isinstance(e, dict) for e in raw):
                raise InvalidParamsError(message=f"'{RESUME_KEY}' must be a list of resume entries")
            entries = []
            for e in raw:
                iid, status = e.get("interruptId"), e.get("status", "resolved")
                if iid not in ids:
                    raise InvalidParamsError(message=f"Unknown interrupt id {iid!r}; pending: {sorted(ids)}")
                if status not in ("resolved", "cancelled"):
                    raise InvalidParamsError(message=f"Resume status must be 'resolved' or 'cancelled', got {status!r}")
                entries.append(resume_entry(iid, status, e.get("payload")))
            missing = ids - {e["interruptId"] for e in entries}
            if missing:
                raise InvalidParamsError(message=f"Every pending interrupt needs an answer; missing {sorted(missing)}")
            return entries
    word = text_of(message).strip().lower()
    if word in SHORTCUTS:
        if any(i.get("reason") != APPROVAL_REASON for i in pending):
            raise InvalidParamsError(
                message=f"'{word}' answers tool approvals only; answer with a '{RESUME_KEY}' DataPart"
            )
        return [resume_entry(i["id"], "resolved", {"approved": SHORTCUTS[word]}) for i in pending]
    raise InvalidParamsError(
        message=f"The task is awaiting input: send a '{RESUME_KEY}' DataPart (or 'approve'/'reject' for approvals)"
    )


def is_shortcut(message: Message) -> bool:
    """Whether ``message`` answers with the ``approve``/``reject`` text shortcut (no resume DataPart).
    The shortcut names no interrupt, so the server binds it to the pause the client was shown."""
    if any(isinstance(d, dict) and RESUME_KEY in d for d in data_parts(message)):
        return False
    return text_of(message).strip().lower() in SHORTCUTS


def resume_input(message: Message, *, thread_id: str, run_id: str, pending: list[dict[str, Any]]) -> RunAgentInput:
    return _base_input(thread_id, run_id, resume=resume_entries(message, pending))


# ── outbound: AG-UI events -> A2A task events ──
Event = TaskStatusUpdateEvent | TaskArtifactUpdateEvent


class TaskTranslator:
    """Folds one run's AG-UI events into A2A events for task ``task_id``, and the final ``Task``.

    Only the main agent's text (events without ``subagent_run_id``) becomes the reply artifact.
    Chunks are sent one behind, so the first carries ``append=False``, the rest ``append=True``,
    and the last ``last_chunk=True`` (SDK clients drop an append to an artifact they never saw).
    """

    def __init__(self, task_id: str, context_id: str) -> None:
        self.task_id = task_id
        self.context_id = context_id
        self.status = TaskStatus(state=TaskState.TASK_STATE_WORKING)
        self.reply: list[str] = []
        self.interrupts: list[dict[str, Any]] = []
        self.error: str | None = None
        self._held: str | None = None
        self._sent_chunks = 0
        self._new_message = False

    @property
    def state(self) -> str:
        return STATE_NAMES[self.status.state]

    def submitted(self) -> Task:
        """The task as a stream announces it, before any update."""
        return Task(id=self.task_id, context_id=self.context_id, status=TaskStatus(state=TaskState.TASK_STATE_WORKING))

    def _chunk(self, text: str, *, last: bool) -> TaskArtifactUpdateEvent:
        first = self._sent_chunks == 0
        self._sent_chunks += 1
        return TaskArtifactUpdateEvent(
            task_id=self.task_id,
            context_id=self.context_id,
            artifact=Artifact(artifact_id=REPLY_ARTIFACT, name=REPLY_ARTIFACT, parts=[text_part(text)]),
            append=not first,
            last_chunk=last,
        )

    def _flush(self) -> list[Event]:
        if self._held is None:
            return []
        held, self._held = self._held, None
        return [self._chunk(held, last=True)]

    def _set(self, state: TaskState, message: Message | None = None) -> TaskStatusUpdateEvent:
        self.status = TaskStatus(state=state, message=message) if message is not None else TaskStatus(state=state)
        return TaskStatusUpdateEvent(task_id=self.task_id, context_id=self.context_id, status=self.status)

    def feed(self, event: BaseEvent) -> list[Event]:
        out: list[Event] = []
        if getattr(event, "subagent_run_id", None):
            return out
        if event.type == EventType.TEXT_MESSAGE_START:
            self._new_message = bool(self.reply)
        elif isinstance(event, TextMessageContentEvent) and event.delta:
            delta = ("\n\n" if self._new_message else "") + event.delta
            self._new_message = False
            self.reply.append(delta)
            if self._held is not None:
                out.append(self._chunk(self._held, last=False))
            self._held = delta
        elif event.type == EventType.RUN_FINISHED:
            out += self._flush()
            outcome = getattr(event, "outcome", None)
            interrupts = list(getattr(outcome, "interrupts", None) or [])
            if getattr(outcome, "type", None) == "interrupt" and interrupts:
                out.append(self.input_required(interrupt_dicts(interrupts)))
            else:
                out.append(self._set(TaskState.TASK_STATE_COMPLETED))
        elif event.type == EventType.RUN_ERROR:
            out += self._flush()
            out.append(self.failed(getattr(event, "message", None) or "The run failed"))
        return out

    def input_required(self, interrupts: list[dict[str, Any]]) -> TaskStatusUpdateEvent:
        self.interrupts = interrupts
        text = "\n".join(i.get("message") or f"Input required ({i.get('reason')})" for i in interrupts)
        parts = [text_part(text), data_part({INTERRUPTS_KEY: interrupts})]
        message = agent_message(parts, task_id=self.task_id, context_id=self.context_id)
        return self._set(TaskState.TASK_STATE_INPUT_REQUIRED, message)

    def failed(self, error: str) -> TaskStatusUpdateEvent:
        self.error = error
        message = agent_message([text_part(error)], task_id=self.task_id, context_id=self.context_id)
        return self._set(TaskState.TASK_STATE_FAILED, message)

    def fail(self, exc: BaseException) -> list[Event]:
        """The run raised: ``failed`` with the exception's type and message."""
        return [*self._flush(), self.failed(f"{type(exc).__name__}: {exc}")]

    def cancel(self) -> list[Event]:
        out = self._flush()
        message = agent_message([text_part("The task was canceled")], task_id=self.task_id, context_id=self.context_id)
        out.append(self._set(TaskState.TASK_STATE_CANCELED, message))
        return out

    def ended(self) -> bool:
        return self.status.state != TaskState.TASK_STATE_WORKING

    def task(self) -> Task:
        artifacts = []
        if self.reply:
            text = "".join(self.reply)
            artifacts = [Artifact(artifact_id=REPLY_ARTIFACT, name=REPLY_ARTIFACT, parts=[text_part(text)])]
        return Task(id=self.task_id, context_id=self.context_id, status=self.status, artifacts=artifacts)


def task_from_record(record: Mapping[str, Any]) -> Task:
    """A stored task record (``tasks.TaskRecords``) as an A2A ``Task``."""
    tr = TaskTranslator(record["task_id"], record["context_id"])
    if record.get("reply"):
        tr.reply = [record["reply"]]
    state = STATES.get(record.get("state", ""), TaskState.TASK_STATE_WORKING)
    if state == TaskState.TASK_STATE_INPUT_REQUIRED:
        tr.input_required(list(record.get("interrupts") or []))
    elif state in (TaskState.TASK_STATE_FAILED, TaskState.TASK_STATE_CANCELED, TaskState.TASK_STATE_REJECTED):
        message = agent_message(
            [text_part(record.get("error") or STATE_NAMES[state])], task_id=tr.task_id, context_id=tr.context_id
        )
        tr._set(state, message)
    else:
        tr._set(state)
    return tr.task()
