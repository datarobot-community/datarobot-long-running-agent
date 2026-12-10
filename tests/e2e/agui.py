"""AG-UI client helpers for checks against a running server: ``tests/e2e/test_agent.py`` and
the plugin smoke scripts (``tests/plugins/<name>/smoke.py``).

A profile's own check can call ``approval_turn`` and ``delegate_turn`` with its prompts,
tools and accepted pauses; the defaults are the default profile's.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable

import httpx

# The runs streamed in the current test, for the span check in conftest (otel.check_runs).
RUNS: list[dict] = []


def stream_run(client: httpx.Client, body: dict, headers: dict[str, str] | None = None) -> list[dict]:
    events = []
    started = time.monotonic()
    first_byte = None
    headers = {"Accept": "text/event-stream", **(headers or {})}
    with client.stream("POST", "/generate/stream", json=body, headers=headers) as response:
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        assert content_type.startswith("text/event-stream"), content_type
        for line in response.iter_lines():
            if first_byte is None:
                first_byte = time.monotonic() - started
            if not line.startswith("data:"):
                continue
            event = json.loads(line[5:])
            events.append(event)
            kind = event["type"]
            if kind == "TEXT_MESSAGE_CONTENT":
                print(event["delta"], end="", flush=True)
            elif kind in ("TOOL_CALL_START", "TOOL_CALL_RESULT", "RUN_ERROR"):
                detail = event.get("toolCallName") or event.get("content") or event.get("message")
                print(f"\n  [{kind}] {str(detail)[:200]}")
    print(f"\n  ({len(events)} events, first byte {first_byte:.2f}s, total {time.monotonic() - started:.2f}s)")
    prompts = [m["content"] for m in body["messages"] if m["role"] == "user" and isinstance(m["content"], str)]
    RUNS.append(
        {
            "thread": body["threadId"],
            "prompt": prompts[-1] if prompts else None,
            "text": any(e["type"] == "TEXT_MESSAGE_CONTENT" for e in events),
        }
    )
    return events


def run_input(thread_id: str, messages: list[dict], **extra) -> dict:
    return {
        "threadId": thread_id,
        "runId": str(uuid.uuid4()),
        "messages": messages,
        "tools": [],
        "context": [],
        "state": {},
        "forwardedProps": {},
        **extra,
    }


def user(content: str) -> list[dict]:
    """A run's ``messages``: one new user message (the server holds the rest of the thread)."""
    return [{"id": str(uuid.uuid4()), "role": "user", "content": content}]


APPROVAL_PROMPT = "Send ada@example.com a message saying the build is green."
APPROVAL_NUDGE = "Yes, send it."
APPROVAL_RESULT = "Message sent"


def finished(events: list[dict]) -> dict:
    """The run's RUN_FINISHED event; fails with the RUN_ERROR message when the run errored."""
    done = [e for e in events if e["type"] == "RUN_FINISHED"]
    errors = [e.get("message") for e in events if e["type"] == "RUN_ERROR"]
    assert done and not errors, f"run did not finish: {errors or 'no RUN_FINISHED'}"
    return done[-1]


def last_interrupts(events: list[dict]) -> list[dict]:
    return (finished(events).get("outcome") or {}).get("interrupts") or []


def approval_turn(
    client: httpx.Client,
    thread_id: str,
    prompt: str = APPROVAL_PROMPT,
    nudge: str = APPROVAL_NUDGE,
    *,
    max_nudges: int | None = None,
    expect_tool: str | None = None,
    result_check: str = APPROVAL_RESULT,
    pause: bool = False,
    before_approve: Callable[[list[dict]], None] | None = None,
) -> list[dict]:
    """Ask for an approval-gated tool call, approve it, and check its result.

    The model may ask first; it is nudged until it proposes the call (``max_nudges`` times, or
    without limit when None). With ``expect_tool``, exactly one ``tool_approval`` interrupt for
    that tool must arrive. ``before_approve(interrupts)`` runs after those checks and before
    anything is resumed; if it raises, nothing is approved (the interrupt stays pending).
    ``pause`` waits for Enter before approving, so the server can be restarted in between.
    Returns the interrupts that were approved (``metadata.action`` holds the exact call)."""
    print("\n== approval")
    interrupts = last_interrupts(stream_run(client, run_input(thread_id, user(prompt))))
    nudges = 0
    while not interrupts:
        assert max_nudges is None or nudges < max_nudges, (
            f"The model did not propose {expect_tool or 'a gated tool call'} after {nudges} nudge(s)"
        )
        nudges += 1
        interrupts = last_interrupts(stream_run(client, run_input(thread_id, user(nudge))))
    for interrupt in interrupts:
        print("interrupt:", interrupt["id"], interrupt.get("message"), (interrupt.get("metadata") or {}).get("action"))
    if expect_tool is not None:
        assert len(interrupts) == 1, f"expected one approval for {expect_tool}, got {len(interrupts)}"
        (interrupt,) = interrupts
        assert interrupt.get("reason") == "tool_approval", interrupt.get("reason")
        action = (interrupt.get("metadata") or {}).get("action") or {}
        assert action.get("name") == expect_tool, f"expected {expect_tool}, got {action.get('name')}"
    if before_approve is not None:
        before_approve(interrupts)

    if pause:
        input("\nRestart the server now, then press Enter to approve... ")

    print("\n== approve (the server resumes from its stored checkpoint)")
    resume = [{"interruptId": i["id"], "status": "resolved", "payload": {"approved": True}} for i in interrupts]
    events = stream_run(client, run_input(thread_id, [], resume=resume))
    finished(events)
    results = [e.get("content", "") for e in events if e["type"] == "TOOL_CALL_RESULT"]
    assert any(result_check in r for r in results), f"approved tool call did not run: {results}"
    return interrupts


DELEGATE_PROMPTS = (
    "Use the task tool with the general-purpose subagent to find out the current time in Tokyo, "
    "then tell me what it reported.",
    'Call the `task` tool now with subagent_type "general-purpose" and the description "Call '
    'get_current_time for Asia/Tokyo and report the result". Do not call get_current_time yourself.',
)


def paused_on(interrupt: dict) -> tuple[str, str]:
    """(reason, tool) of an interrupt: the tool from a tool approval's action or from the
    pausing middleware's raw payload. Nothing else of the payload is read."""
    metadata = interrupt.get("metadata") or {}
    raw = (metadata.get("langgraph") or {}).get("raw") or {}
    tool = (metadata.get("action") or {}).get("name") or (raw.get("tool") if isinstance(raw, dict) else None)
    return str(interrupt.get("reason")), str(tool)


def delegate_turn(
    client: httpx.Client,
    thread_id: str,
    *,
    prompts: tuple[str, ...] = DELEGATE_PROMPTS,
    subagent: str = "general-purpose",
    accept_pause: frozenset[str] | set[str] = frozenset(),
) -> list[dict]:
    """A delegated turn: the subagent's events must arrive attributed.

    A real model may not delegate when asked, so each of ``prompts`` is tried in order until
    one starts a subagent. ``accept_pause``: interrupts that may end the delegated run instead
    of the subagent finishing, as ``reason`` (any tool) or ``reason:tool`` (e.g.
    ``credential_required:clone_repo``); any other interrupt fails. A paused run still needs
    SUBAGENT_STARTED and an attributed tool call. Returns the run's events."""
    for attempt, prompt in enumerate(prompts, 1):
        print(f"\n== delegate (attempt {attempt})")
        events = stream_run(client, run_input(thread_id, user(prompt)))
        started = [e for e in events if e["type"] == "SUBAGENT_STARTED"]
        if started:
            break
    else:
        raise AssertionError(
            f"The model did not delegate to a subagent (no SUBAGENT_STARTED) after {len(prompts)} prompts"
        )
    run_id = started[0]["subagentRunId"]
    task_calls = {e["toolCallId"] for e in events if e["type"] == "TOOL_CALL_START" and e["toolCallName"] == "task"}
    done = [e for e in events if e["type"] == "SUBAGENT_FINISHED" and e["subagentRunId"] == run_id]
    sub_tools = [
        e["toolCallName"] for e in events if e["type"] == "TOOL_CALL_START" and e.get("subagentRunId") == run_id
    ]
    print(f"  subagent {started[0]['name']} ({run_id}): tools {sub_tools}, finished {bool(done)}")
    assert started[0]["name"] == subagent, started[0]
    assert started[0].get("parentToolCallId") in task_calls, (started[0], task_calls)
    interrupts = last_interrupts(events) if accept_pause else []
    if interrupts:
        paused = [paused_on(i) for i in interrupts]
        refused = [p for p in paused if p[0] not in accept_pause and ":".join(p) not in accept_pause]
        assert not refused, f"unexpected interrupt(s): {refused}"
        print("  paused:", ", ".join(f"{reason} ({tool})" for reason, tool in paused))
    else:
        assert done and (done[0].get("outcome") or {}).get("type", "success") == "success", done
    assert sub_tools, "the subagent made no attributed tool call"
    assert not any(
        e.get("subagentRunId") for e in events if e["type"] == "TOOL_CALL_START" and e["toolCallName"] == "task"
    )
    return events
