"""``CredentialMiddleware``: turns ``CredentialNeeded`` into the ``credential_required``
interrupt, and ``CredentialRejected`` into one invalidate-and-retry (and, when the retried
credential is rejected too and its resolver drops the grant, into ``credential_required``).

The contract (``docs/guides/credentials.md``): the interrupt carries what the
browser needs to acquire the credential (``acquire.method``, provider, tool, message), the
answer is only ``{"acquired": bool}``, and no secret ever goes through the interrupt, the
resume payload or the checkpoint. On resume, the credential is resolved again through the chain.

At most one ``credential_required`` per tool call. LangGraph re-runs the interrupted tool call
from the top on resume and matches ``interrupt()`` by its index within the call (all of a
call's interrupts share one id). So:

- The payload carries the spec's identity (``credential``) and the answer echoes it. An answer
  counts only for the spec it names.
- At the start of every pass, a stored ``credential_required`` answer at index 0 is taken
  before anything else runs, so an ``interrupt()`` in the tool body or an inner middleware
  gets its own index (1 and up), not the credential answer. This reads LangGraph's task
  scratchpad (a private API; pinned by tests). Without it (a resume that is not keyed by
  interrupt id), the answer is taken at the first ``CredentialNeeded`` instead.
- After an answer the handler is not run again from the top: the answered spec is resolved
  first, and still missing is an error. A different missing spec (a tool declared A and
  resolves B in its body) can't be asked for in this call: the result names B and the model's
  retry, a fresh tool call, asks for it. A credential the user just connected that is rejected
  is an error; its grant is kept.

Tools resolve credentials through ``runtime.context.credential(spec)``. A tool that declares
its spec with ``requires_credential`` has it resolved *before* it runs, so the run pauses before
any side effect. Only the interrupted call re-runs: parallel calls that already finished keep
their results.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any, override

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langgraph._internal._constants import CONFIG_KEY_SCRATCHPAD
from langgraph.config import get_config
from langgraph.types import interrupt

from core.credentials import (
    METADATA_KEY,
    CredentialError,
    CredentialNeeded,
    CredentialRejected,
    CredentialSpec,
    CredentialUnavailable,
    answer_acquired,
    answer_matches,
    interrupt_payload,
    names_credential,
)

from .chain import track_used

logger = logging.getLogger(__name__)


def credential_spec(tool: BaseTool | None) -> CredentialSpec | None:
    spec: CredentialSpec | None = ((tool.metadata or {}) if tool is not None else {}).get(METADATA_KEY)
    return spec


def _error(call: dict[str, Any], text: str) -> ToolMessage:
    return ToolMessage(content=text, tool_call_id=call.get("id") or "", name=call.get("name"), status="error")


def _not_asked(call: dict[str, Any], spec: CredentialSpec) -> ToolMessage:
    return _error(
        call,
        f"This tool needs the {spec.name} credential too, and the user has not been asked to connect it in "
        f"this call. The tool did not finish; anything it did before needing {spec.name} may already have "
        "happened. Call the tool again to ask them.",
    )


def _declined(call: dict[str, Any], spec: CredentialSpec) -> ToolMessage:
    return _error(call, f"The user did not connect {spec.name}. Don't retry this tool unless they ask.")


def _replayed_answer() -> Any:
    """Take index 0's stored answer when it is a ``credential_required`` answer, else None.

    ``interrupt()`` returns a stored answer without raising, so this only advances the task's
    interrupt counter past it. Any failure to read the (private) scratchpad means None.
    """
    try:
        resume = get_config()["configurable"][CONFIG_KEY_SCRATCHPAD].resume
    except Exception:
        return None
    if not resume or not names_credential(resume[0]):
        return None
    return interrupt(None)


class CredentialMiddleware(AgentMiddleware):
    """Base middleware (in ``graph.build_parts``, after ``ApprovalEditMiddleware``). Stateless; tools without a
    declared spec that don't raise a credential error pass straight through."""

    name = "Credentials"

    @override
    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        # Credentials resolve asynchronously; the sync path only passes calls through.
        return handler(request)

    @override
    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        call = request.tool_call
        spec = credential_spec(request.tool)
        context = getattr(request.runtime, "context", None) if request.runtime is not None else None
        if spec is not None and context is None:
            return _error(call, "This tool needs a credential, but the run has no credential context.")
        # The answer to this call's credential_required (taken at index 0), if any.
        answer = _replayed_answer() if context is not None else None
        answered: CredentialSpec | None = None  # resolved before the handler once known
        rejections = 0
        while True:
            # Only the credential errors: GraphInterrupt (HITL, nested subagents) must bubble.
            try:
                with track_used() as used:
                    # After an answer, the answered spec is resolved before the handler runs:
                    # still missing is an error here, not a second run of the tool body.
                    if answered is not None:
                        assert context is not None  # an answer is only read with a context
                        await context.credential(answered)
                    if spec is not None and spec != answered:
                        assert context is not None  # a spec without one returned above
                        await context.credential(spec)
                    return await handler(request)
            except CredentialNeeded as exc:
                if context is None:
                    return _error(call, f"{exc} and it can't be requested here, so this tool can't run. Tell the user.")
                asked_now = answer is None
                if asked_now:
                    answer = interrupt(interrupt_payload(exc, call))
                if not answer_matches(answer, exc.spec):
                    # An answer about another credential (replayed at index 0): this one was
                    # never asked for. A cancel (no identity, not acquired) is a decline.
                    if names_credential(answer) or answer_acquired(answer):
                        return _not_asked(call, exc.spec)
                    return _declined(call, exc.spec)
                if not answer_acquired(answer):
                    return _declined(call, exc.spec)
                if asked_now and answered is None:
                    answered = exc.spec
                    continue
                return _error(
                    call,
                    f"The {exc.spec.name} credential is still not available after the user said they connected "
                    "it. Tell the user; don't retry unless they ask.",
                )
            except CredentialError as exc:
                return _error(call, f"{exc}. Tell the user; they can try again shortly.")
            except CredentialUnavailable as exc:
                return _error(call, f"{exc} and it can't be requested here, so this tool can't run. Tell the user.")
            except CredentialRejected as exc:
                if answer_acquired(answer) and answer_matches(answer, exc.spec):
                    # The user just connected it: refreshing or dropping that grant won't help.
                    return _error(
                        call,
                        f"The user connected {exc.spec.name}, but the service rejected it. "
                        "Tell the user; don't retry unless they ask.",
                    )
                if rejections >= 2 or context is None:
                    return _error(call, f"{exc}. Tell the user; don't retry unless they ask.")
                rejections += 1
                # Only the credential this call was handed: a parallel call may have replaced it.
                rejected = exc.credential or used.get(exc.spec)
                if rejections == 1:
                    logger.info(
                        "Credential for %s rejected by %s; invalidating and retrying once",
                        exc.spec.name,
                        call.get("name"),
                    )
                    await context.invalidate(exc.spec, rejected)
                # The retried credential was rejected too: retry only if its resolver dropped the
                # grant (PlatformOAuth's authorization), so resolving again asks the user.
                elif not await context.invalidate(exc.spec, rejected, repeated=True):
                    return _error(call, f"{exc}. Tell the user; don't retry unless they ask.")
                else:
                    logger.info(
                        "Credential for %s rejected again; its grant was dropped, asking the user", exc.spec.name
                    )
