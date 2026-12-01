"""A remote A2A agent as a deepagents subagent, and the interrupt handler for its questions.

Mechanics: LangGraph, ag-ui and the credential seam only; nothing else from ``backend.*``.

The subagent is a ``CompiledSubAgent`` whose runnable is a two-node ``StateGraph``, not a bare
runnable: ag-ui-langgraph attributes a subagent (SUBAGENT_* events, the history mirror) by the
graph namespace under the ``task`` tool call, so a real graph is what gets attributed. It is
compiled without a checkpointer, so it inherits the parent's and its interrupts resume.

* ``call`` sends the delegated task (the ``task`` tool's description) to the remote agent, in a
  new remote context per delegation, like any deepagents subagent (no memory across calls), or
  sends the answers to the remote task that asked. A reply ends the subagent; a failure (remote
  ``failed``/``rejected``/``canceled``/``auth-required``, network error, timeout) ends it with
  an error message for the main agent, never an exception that fails the run.
* ``ask`` raises one LangGraph interrupt per pending remote interrupt, in order, and maps each
  answer back to a resume entry for the remote task; then ``call`` again.

The local interrupt forwards the remote one (``A2AInterruptHandler``): under its own reason only
when that is ``tool_approval`` (a decision, passed back as is: the approval renderer and
``ToolApprovalHandler`` work unchanged, an edit included: its args go to the remote, which
applies its own policy, so an edit the remote doesn't allow is rejected there); any other reason as ``a2a_input_required``, with the
original reason in ``metadata.a2a``. A local renderer for another reason acts on this instance:
``credential_required``'s acquires the credential here, for this app's user, and answers
``{acquired: true}``, while the remote ignores that and resolves through its own chain again, so
the prompt would loop. As ``a2a_input_required`` the user sees the remote's message; a text
answer reaches the remote as a decline, and its agent reports that the tool couldn't run.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NotRequired

import httpx
from ag_ui.core import Interrupt as AGUIInterrupt
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from core.credentials import CredentialNeeded
from core.xaa import SubjectTokenExpired, XAAError, rejected

from .client import RemoteAgent, auth_headers
from .registry import RegistryError
from .translate import APPROVAL_REASON, resume_entry, text_part

if TYPE_CHECKING:
    from deepagents import CompiledSubAgent

logger = logging.getLogger(__name__)
# backend.platform.tracing.UNTRACED_TAG (mechanics don't import backend): the relay is a fake
# model streaming the remote's text, so it gets no chat span.
UNTRACED_TAG = "genai:untraced"

REASON = "a2a_input_required"
CREDENTIAL_REASON = "credential_required"
TEXT_SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}


class State(MessagesState):
    a2a: NotRequired[dict[str, Any]]


def error_text(exc: BaseException) -> str:
    """What the model is told about a failed call: the type and a category, never the raw text,
    which may echo a token, an assertion or an IdP's error body. Status and host for an HTTP error;
    the message only for errors this code writes (an expired caller token, the registry's)."""
    kind = type(exc).__name__
    if isinstance(exc, httpx.HTTPStatusError):
        return f"{kind}: HTTP {exc.response.status_code} from {exc.request.url.host}{exc.request.url.path}"
    if isinstance(exc, httpx.TimeoutException | TimeoutError):
        return f"{kind}: the request timed out"
    if isinstance(exc, httpx.TransportError | OSError):
        return f"{kind}: network error"
    if isinstance(exc, SubjectTokenExpired | RegistryError | LookupError):
        return f"{kind}: {exc}"
    return f"{kind}: the call failed"


def _delegated_text(state: State) -> str:
    for message in state["messages"]:
        if isinstance(message, HumanMessage):
            return message.text
    return ""


async def relay(text: str, tags: Sequence[str] = ()) -> AIMessage:
    """``text`` as a streamed model message, so the run's event stream carries it (attributed to
    the subagent: the UI's subagent block and the history mirror) like any subagent's reply.
    ``tags`` go on the fake model's run (the glue passes the tracing skip tag: no model ran)."""
    model = GenericFakeChatModel(messages=iter([AIMessage(content=text)]))
    return await model.ainvoke([], config={"tags": list(tags)})


def answer_entry(remote: dict[str, Any], value: Any) -> dict[str, Any]:
    """A local interrupt answer as the resume entry the remote server expects.

    ``ToolApprovalHandler`` resumes with ``{"decisions": [{"type": ...}]}``; the remote wants
    ``{"approved": bool, "reason"?, "args"?}``. An ``edit`` decision is an approval with the
    edited args (not the tool name: the remote pins its own call's), which the remote's
    ``ToolApprovalHandler`` applies only if its policy allows ``edit``. A cancelled approval is
    a rejection. Nothing here is logged: edited args may hold what a reviewer pasted."""
    iid, approval = remote.get("id", ""), remote.get("reason") == APPROVAL_REASON
    if isinstance(value, dict) and isinstance(value.get("decisions"), list) and value["decisions"]:
        decision = value["decisions"][0]
        edited = decision.get("edited_action") if decision.get("type") == "edit" else None
        if isinstance(edited, dict) and isinstance(edited.get("args"), dict):
            return resume_entry(iid, "resolved", {"approved": True, "args": edited["args"]})
        payload: dict[str, Any] = {"approved": decision.get("type") == "approve"}
        if decision.get("message"):
            payload["reason"] = decision["message"]
        return resume_entry(iid, "resolved", payload)
    if isinstance(value, dict) and value.get("cancelled"):
        return resume_entry(iid, "resolved", {"approved": False}) if approval else resume_entry(iid, "cancelled")
    return resume_entry(iid, "resolved", value)


def remote_subagent(
    remote: RemoteAgent, *, app_token: str | None = None, relay_tags: Sequence[str] = (UNTRACED_TAG,)
) -> CompiledSubAgent:
    """The ``CompiledSubAgent`` spec (``name``, ``description``, ``runnable``) for ``remote``.
    ``relay_tags`` tag the fake model runs that relay the remote's text (default: untraced)."""
    name = remote.name

    async def call(state: State, runtime: Runtime) -> dict[str, Any]:
        a2a = dict(state.get("a2a") or {})
        answers = a2a.pop("answers", None)
        try:
            if remote.spec.auth == "xaa":
                headers = await remote.xaa_headers(runtime.context)
            else:
                headers = await auth_headers(runtime.context, remote.spec.auth, app_token)
            if answers:
                if any(not e["interruptId"] and e["status"] == "cancelled" for e in answers):
                    # A declined plain question: there is no id to answer it with, and an empty
                    # text would read as an answer. Cancel the remote task instead.
                    try:
                        await remote.cancel(a2a["task_id"], headers=headers)
                    except Exception as exc:  # noqa: BLE001 - best effort; the user declined either way
                        logger.warning("A2A agent %s: cancel failed: %s", name, type(exc).__name__)
                    text = f"The user declined to answer {name}'s question, so its task was canceled."
                    return {"a2a": {**a2a, "state": "canceled"}, "messages": [await relay(text, relay_tags)]}
                if any(not e["interruptId"] for e in answers):  # a plain question (no DataPart): answer in text
                    payload = answers[0].get("payload")
                    text = payload.get("text", "") if isinstance(payload, dict) else str(payload or "")
                    result = await remote.send(
                        [text_part(text)], context_id=a2a["context_id"], task_id=a2a["task_id"], headers=headers
                    )
                else:
                    result = await remote.answer(
                        answers, task_id=a2a["task_id"], context_id=a2a["context_id"], headers=headers
                    )
            else:
                a2a["context_id"] = str(uuid.uuid4())  # one remote context per delegation
                result = await remote.ask(_delegated_text(state), context_id=a2a["context_id"], headers=headers)
        except CredentialNeeded:
            raise  # CredentialMiddleware asks the user (credential_required)
        except Exception as exc:  # noqa: BLE001 - the main agent gets an error result and can recover
            # An XAAError's text is ours (the step and Okta's reason, no token), so it goes to the log.
            logger.warning(
                "A2A agent %s: call failed: %s", name, exc if isinstance(exc, XAAError) else type(exc).__name__
            )
            text = f"Remote agent {name} is unavailable: {error_text(exc)}"
            if rejected(exc) and remote.forget_xaa(runtime.context):
                text += " Its access token was rejected and dropped: delegate again to use a new one."
            return {"a2a": {**a2a, "state": "failed"}, "messages": [await relay(text, relay_tags)]}
        interrupts = result.interrupts
        if result.state == "input-required" and not interrupts:
            interrupts = [
                {
                    "id": "",
                    "reason": REASON,
                    "message": result.text or f"{name} needs more input",
                    "responseSchema": TEXT_SCHEMA,
                }
            ]
        a2a.update(
            task_id=result.task_id or a2a.get("task_id"),
            context_id=result.context_id or a2a.get("context_id"),
            state=result.state,
            interrupts=interrupts,
        )
        if result.state == "input-required":
            return {"a2a": a2a}
        if result.state == "completed":
            text = result.text or f"{name} finished without a reply."
        elif result.state == "auth-required":
            text = f"Remote agent {name} needs authentication: {result.text or 'no details'}"
        else:
            text = f"Remote agent {name} {result.state}: {result.text or 'no details'}"
        return {"a2a": a2a, "messages": [await relay(text, relay_tags)]}

    def ask(state: State) -> dict[str, Any]:
        a2a = state["a2a"]
        answers = []
        for remote_interrupt in a2a.get("interrupts") or []:
            value = interrupt(
                {
                    "a2a": {
                        "agent": name,
                        "task_id": a2a.get("task_id"),
                        "interrupt_id": remote_interrupt.get("id", ""),
                    },
                    "reason": remote_interrupt.get("reason") or REASON,
                    "message": remote_interrupt.get("message"),
                    "response_schema": remote_interrupt.get("responseSchema"),
                    "metadata": remote_interrupt.get("metadata") or {},
                }
            )
            answers.append(answer_entry(remote_interrupt, value))
        return {"a2a": {**a2a, "answers": answers}}

    def after_call(state: State) -> str:
        return "ask" if (state.get("a2a") or {}).get("state") == "input-required" else END

    # LangGraph's StateT bound (TypedDictLikeV1 | ...) doesn't match a TypedDict class in ty yet.
    graph = StateGraph(State, output_schema=MessagesState)  # ty: ignore[invalid-argument-type]
    graph.add_node("call", call)
    graph.add_node("ask", ask)
    graph.add_edge(START, "call")
    graph.add_conditional_edges("call", after_call, ["ask", END])
    graph.add_edge("ask", "call")
    return {"name": name, "description": remote.description, "runnable": graph.compile(name=name)}


class A2AInterruptHandler:
    """Maps a remote agent's forwarded question to one AG-UI interrupt and its answer back."""

    reason = REASON

    def matches(self, value: Any) -> bool:
        return isinstance(value, dict) and isinstance(value.get("a2a"), dict) and "interrupt_id" in value["a2a"]

    @staticmethod
    def forwarded_reason(reason: str) -> str:
        return reason if reason == APPROVAL_REASON else REASON

    def to_agui(self, lg_interrupt: Any) -> list[AGUIInterrupt]:
        value = lg_interrupt.value
        original = value.get("reason") or REASON
        reason = self.forwarded_reason(original)
        a2a = dict(value["a2a"])
        message = value.get("message") or f"{a2a.get('agent')} needs input"
        if reason != original:
            a2a["original_reason"] = original
        if original == CREDENTIAL_REASON:
            message += (
                f" ({a2a.get('agent')} needs this credential on its own side; it can't be connected from "
                "here. Any answer declines it.)"
            )
        return [
            AGUIInterrupt(
                id=lg_interrupt.id,
                reason=reason,
                message=message,
                response_schema=value.get("response_schema") or (TEXT_SCHEMA if reason == REASON else None),
                metadata={
                    **(value.get("metadata") or {}),
                    "langgraph": {"interrupt_id": lg_interrupt.id, "index": 0},
                    "a2a": a2a,
                },
            )
        ]

    def to_resume(self, interrupts: list[AGUIInterrupt], answers: dict[str, Any]) -> dict[str, Any]:
        resume: dict[str, Any] = {}
        for i in interrupts:
            entry = answers.get(i.id)
            if entry is not None:
                resume[(i.metadata or {})["langgraph"]["interrupt_id"]] = (
                    entry.payload if entry.status == "resolved" else {"cancelled": True}
                )
        return resume
