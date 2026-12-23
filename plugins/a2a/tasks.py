"""A2A task records and their state machine, kept in the app's document store.

Mechanics: the store is ``core.storage.DocStore`` (``backend.platform.doc_store.MemoryDocStore``
satisfies it); nothing here imports ``backend.*``.

One document per task, ``a2a/<caller scope>/task:<taskId>``: the task's context (the public
thread id), state, pending interrupts, reply (truncated) and error. Because the scope is the
caller's, another caller's task is simply not there: isolation is structural. A second document
per context, ``ctx:<contextId>``, points at the task that is awaiting input, so a new message on
that context can be turned away instead of starting a second task on the same interrupt. It
expires with the task records, and is only trusted while that task's record is still
``input-required``.

Records are written only on A2A requests: at submit, when a resume claims the task, at the final
state, and once per pause when the client is first known to have seen it. The AG-UI path never
touches them.

Every pause (``input-required``) is a new *generation* of the task. ``awaiting`` names the one
generation a resume may still claim, so a resume validated against an earlier pause (a client
retry, or a request that raced the run it would resume) can't claim a later one. ``shown`` is the
latest generation the client is known to have been shown, and ``answered`` the (hashed) A2A
``messageId``s that resumed the task, so a retried message never answers a newer pause.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable
from typing import Any

from core.storage import DocStore, content

logger = logging.getLogger(__name__)

NAMESPACE = "a2a"
TERMINAL = frozenset({"completed", "failed", "canceled", "rejected"})
# working -> anything; input-required -> working (a resume claims it) or canceled.
TRANSITIONS: dict[str, frozenset[str]] = {
    "submitted": frozenset({"working", "canceled", "failed"}),
    "working": frozenset({"input-required", *TERMINAL}),
    "input-required": frozenset({"working", "canceled"}),
}
MAX_ID_CHARS = 128  # client-chosen ids end up in doc ids (MemoryDocStore caps them at 200)
# MemoryDocStore caps a document at 15,000 characters of ASCII-escaped JSON (a non-ASCII character
# costs up to 12). Budgets are in those encoded characters, leaving room for ids and stamps.
REPLY_JSON = 7_000
INTERRUPTS_JSON = 4_000
ERROR_JSON = 1_000
DEFAULT_TTL = 30 * 24 * 3600
ANSWERED_KEPT = 16  # message ids remembered per task (a retry comes soon after its original)


class InvalidTransition(ValueError):
    pass


class ClaimLost(ValueError):
    """The pause the resume was validated against can no longer be claimed: another request
    resumed it first, or the task has moved on (a later pause, a cancel, an end)."""


class NotAwaiting(ValueError):
    """The record isn't in the state a conditional write expects (internal: aborts that write)."""


def message_key(message_id: str) -> str:
    """A fixed-size key for a client-chosen ``messageId``."""
    return hashlib.sha256(message_id.encode()).hexdigest()[:32]


def answered(record: dict[str, Any], message_id: str) -> bool:
    """Whether the message with ``message_id`` already resumed this task."""
    return bool(message_id) and message_key(message_id) in (record.get("answered") or [])


def transition(old: str, new: str) -> str:
    if new not in TRANSITIONS.get(old, frozenset()):
        raise InvalidTransition(f"A task can't go from {old} to {new}")
    return new


def encoded_len(value: Any) -> int:
    return len(json.dumps(value))


def fit_text(text: str, budget: int) -> str:
    """The longest prefix of ``text`` whose JSON encoding is at most ``budget`` characters."""
    if encoded_len(text) <= budget:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if encoded_len(text[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


def fit_interrupts(interrupts: list[dict[str, Any]], budget: int) -> tuple[list[dict[str, Any]], bool]:
    """``interrupts`` cut to fit ``budget`` encoded characters, dropping detail in steps (metadata
    such as tool args, then the response schema, then the message text, then the reason);
    returns them and whether anything was dropped."""
    if encoded_len(interrupts) <= budget:
        return interrupts, False
    steps: list[Callable[[dict[str, Any]], dict[str, Any]]] = [
        lambda i: {k: v for k, v in i.items() if k != "metadata"},
        lambda i: {k: v for k, v in i.items() if k not in ("metadata", "responseSchema")},
        lambda i: {"id": i.get("id"), "reason": i.get("reason"), "message": fit_text(str(i.get("message") or ""), 200)},
        lambda i: {"id": i.get("id"), "reason": i.get("reason")},
    ]
    for step in steps:
        cut = [step(i) for i in interrupts]
        if encoded_len(cut) <= budget:
            return cut, True
    return [{"id": i.get("id")} for i in interrupts], True


def valid_id(value: str) -> bool:
    return bool(value) and len(value) <= MAX_ID_CHARS and "\x1f" not in value


class TaskRecords:
    def __init__(self, store: DocStore, *, ttl: float = DEFAULT_TTL, clock: Callable[[], float] = time.time) -> None:
        self.store = store
        self.ttl = ttl
        self.clock = clock

    async def get(self, scope: str, task_id: str) -> dict[str, Any] | None:
        """The caller's task, or None (unknown, another caller's, or expired)."""
        if not valid_id(task_id):
            return None
        record = await self.store.get(NAMESPACE, scope, f"task:{task_id}")
        if record is not None and record.get("expires_at", float("inf")) < self.clock():
            await self.store.delete(NAMESPACE, scope, f"task:{task_id}")
            return None
        return record

    async def create(self, scope: str, task_id: str, context_id: str, state: str = "working") -> dict[str, Any]:
        data = {"task_id": task_id, "context_id": context_id, "state": state, **self._stamp()}
        record = content(context_id, task_id, scope, **data)  # its reply, interrupts and error are content
        await self.store.put(NAMESPACE, scope, f"task:{task_id}", record)
        return record

    async def finish(
        self,
        scope: str,
        task_id: str,
        state: str,
        *,
        interrupts: list[dict[str, Any]] | None = None,
        reply: str | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        """Record the task's new state. Reply, error and interrupts are cut to fit the document
        limit (the thread keeps the full interrupts; a resume re-reads them and checks ids only).
        If the write still fails, a minimal record is written so the state change is never lost."""
        trimmed, cut = fit_interrupts(interrupts or [], INTERRUPTS_JSON)
        changes: dict[str, Any] = {
            "state": state,
            "interrupts": trimmed or None,
            "interrupts_truncated": cut or None,
            "error": fit_text(error, ERROR_JSON) if error else None,
            **self._stamp(),
        }
        if reply:
            changes["reply"] = fit_text(reply, REPLY_JSON)
            changes["reply_truncated"] = len(changes["reply"]) < len(reply) or None
        pause = state == "input-required"
        if not pause:
            changes["awaiting"] = None  # nothing left to claim

        def generation(doc: dict[str, Any]) -> dict[str, Any]:
            if pause:  # a new pause: only a resume validated against it may claim it
                doc["generation"] = int(doc.get("generation") or 0) + 1
                doc["awaiting"] = doc["generation"]
            return doc

        doc_id = f"task:{task_id}"
        try:
            return await self.store.patch(NAMESPACE, scope, doc_id, changes, finalize=generation)
        except Exception as exc:  # noqa: BLE001 - e.g. the document limit; retry with the essentials
            logger.warning("A2A task %s: full record not saved (%s); saving a minimal one", task_id, type(exc).__name__)
        minimal = {
            **changes,
            "interrupts": [{"id": i.get("id")} for i in interrupts or []] or None,
            "interrupts_truncated": bool(interrupts) or None,
            "error": fit_text(error, 200) if error else None,
            "reply": None,
            "reply_truncated": bool(reply) or None,
        }
        return await self.store.patch(NAMESPACE, scope, doc_id, minimal, finalize=generation)

    async def claim(
        self, scope: str, task_id: str, run_id: str, generation: int | None, *, message_id: str = ""
    ) -> dict[str, Any]:
        """Move an ``input-required`` task to ``working`` for one resume of pause ``generation``
        (the one the resume was validated against), recording ``message_id`` as answered. A
        ``None`` generation (the record awaits nothing) always loses.

        Raises ``ClaimLost`` unless that pause is still the one awaiting an answer: another
        resume got there first (two follow-ups, or two replicas), or the task moved on, e.g. a
        resume that raced the run it would resume, which has since paused again. Under the
        store's compare-and-set the loser's retry sees the winner's write, with nothing awaiting."""

        def check(doc: dict[str, Any]) -> dict[str, Any]:
            if doc.get("awaiting") is None or doc.get("awaiting") != generation:
                raise ClaimLost(task_id)
            doc["awaiting"] = None
            if message_id:
                doc["answered"] = [*(doc.get("answered") or []), message_key(message_id)][-ANSWERED_KEPT:]
            return doc

        changes = {"state": "working", "run_id": run_id, **self._stamp()}
        return await self.store.patch(NAMESPACE, scope, f"task:{task_id}", changes, finalize=check)

    async def unclaim(self, scope: str, task_id: str, generation: int | None, *, message_id: str) -> None:
        """Undo ``claim`` for a resume whose run never started (refused as busy): the task awaits
        pause ``generation`` again, and ``message_id`` may answer it. A no-op once the task moved on."""

        def check(doc: dict[str, Any]) -> dict[str, Any]:
            if doc.get("state") != "working" or doc.get("awaiting") is not None:
                raise NotAwaiting(task_id)
            doc.update(state="input-required", awaiting=generation)
            doc["answered"] = [k for k in doc.get("answered") or [] if k != message_key(message_id)]
            return doc

        try:
            await self.store.patch(NAMESPACE, scope, f"task:{task_id}", self._stamp(), finalize=check)
        except NotAwaiting:
            pass

    async def mark_shown(self, scope: str, task_id: str, generation: int) -> bool:
        """Record that the client has been shown pause ``generation`` (its response was delivered,
        or the client fetched the task). A no-op, returning False, once the task has moved on."""

        def check(doc: dict[str, Any]) -> dict[str, Any]:
            if doc.get("awaiting") != generation:
                raise NotAwaiting(task_id)
            return doc

        try:
            await self.store.patch(NAMESPACE, scope, f"task:{task_id}", {"shown": generation}, finalize=check)
        except NotAwaiting:
            return False
        return True

    async def awaiting(self, scope: str, context_id: str) -> str | None:
        """The task on ``context_id`` that was last marked awaiting input, if any. Only a hint:
        the caller checks that task's own record (it may have expired, or never recorded its end)."""
        if not valid_id(context_id):
            return None
        doc = await self.store.get(NAMESPACE, scope, f"ctx:{context_id}")
        if doc is not None and doc.get("expires_at", float("inf")) < self.clock():
            await self.clear_context(scope, context_id)
            return None
        task_id: str | None = doc["task_id"] if doc and doc.get("state") == "input-required" else None
        return task_id

    async def mark_context(self, scope: str, context_id: str, task_id: str, state: str) -> None:
        doc = {"task_id": task_id, "state": state, **self._stamp()}
        await self.store.put(NAMESPACE, scope, f"ctx:{context_id}", doc)

    async def clear_context(self, scope: str, context_id: str) -> None:
        await self.store.delete(NAMESPACE, scope, f"ctx:{context_id}")

    def _stamp(self) -> dict[str, Any]:
        now = self.clock()
        return {"updated_at": now, "expires_at": now + self.ttl}
