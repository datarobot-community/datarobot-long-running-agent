"""``tests/e2e/agui.py`` offline: the turn helpers' prompts, nudges, resume payloads and checks.
The server is an ``httpx.MockTransport`` replaying canned AG-UI streams; no model, no app."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from tests.e2e import agui

APPROVAL = agui.APPROVAL_PROMPT
NUDGE = agui.APPROVAL_NUDGE
DELEGATE_1, DELEGATE_2 = agui.DELEGATE_PROMPTS


def sse(*events: dict) -> bytes:
    return b"".join(f"data: {json.dumps(e)}\n\n".encode() for e in events)


def finished(interrupts: list[dict] | None = None) -> dict:
    return {
        "type": "RUN_FINISHED",
        **({"outcome": {"type": "interrupt", "interrupts": interrupts}} if interrupts else {}),
    }


def approval(tool: str = "send_message", reason: str = "tool_approval", index: int = 0) -> dict:
    return {
        "id": f"lg1:{index}",
        "reason": reason,
        "message": f"Approve {tool}?",
        "metadata": {"langgraph": {"interrupt_id": "lg1", "index": index}, "action": {"name": tool, "args": {"x": 1}}},
    }


def credential_pause(tool: str = "clone_repo") -> dict:
    return {
        "id": "lg2",
        "reason": "credential_required",
        "message": "Connect",
        "metadata": {"langgraph": {"raw": {"reason": "credential_required", "tool": tool, "credential": {"k": "v"}}}},
    }


def delegated(subagent: str = "general-purpose", *, pause: dict | None = None, finish: bool = True) -> bytes:
    events = [
        {"type": "TOOL_CALL_START", "toolCallId": "c_task", "toolCallName": "task"},
        {"type": "SUBAGENT_STARTED", "subagentRunId": "r1", "name": subagent, "parentToolCallId": "c_task"},
        {"type": "TOOL_CALL_START", "toolCallId": "s1", "toolCallName": "get_current_time", "subagentRunId": "r1"},
    ]
    if finish:
        events.append({"type": "SUBAGENT_FINISHED", "subagentRunId": "r1", "outcome": {"type": "success"}})
    return sse(*events, finished([pause] if pause else None))


class Server:
    """Records each ``/generate/stream`` body; ``reply(body)`` picks the stream."""

    def __init__(self, reply: Callable[[dict], bytes]) -> None:
        self.reply = reply
        self.bodies: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/generate/stream":
            body = json.loads(request.content)
            self.bodies.append(body)
            return httpx.Response(200, content=self.reply(body), headers={"content-type": "text/event-stream"})
        if path.endswith("/messages"):
            return httpx.Response(200, json={"messages": [{"role": "user", "content": "hi"}], "interrupt": None})
        if path == "/api/threads" and request.method == "GET":
            return httpx.Response(200, json={"threads": []})
        return httpx.Response(200, json={})

    def sent(self) -> list[tuple]:
        """What each run carried: (message content,) or ("resume", payloads)."""
        out = []
        for body in self.bodies:
            if body.get("resume"):
                out.append(("resume", [r["payload"] for r in body["resume"]]))
            else:
                (message,) = body["messages"]
                out.append((message["content"],))
        return out


def default_reply(
    body: dict,
    *,
    tool: str = "send_message",
    result: str = "Message sent to ada@example.com.",
    subagent: str = "general-purpose",
) -> bytes:
    if body.get("resume"):
        return sse({"type": "TOOL_CALL_RESULT", "content": result}, finished())
    content = body["messages"][0]["content"]
    if content in (NUDGE, "nudge"):
        return sse(finished([approval(tool)]))
    if content in (DELEGATE_2, "second"):
        return delegated(subagent)
    return sse({"type": "TEXT_MESSAGE_CONTENT", "delta": "ok"}, finished())  # asks first / doesn't delegate


def serve(reply: Callable[[dict], bytes]) -> tuple[httpx.Client, Server]:
    server = Server(reply)
    return httpx.Client(base_url="http://e2e.test", transport=httpx.MockTransport(server)), server


def test_approval_nudges_until_proposed_then_approves():
    asked = []

    def reply(body):
        if not body.get("resume") and body["messages"][0]["content"] == NUDGE:
            asked.append(1)
            if len(asked) < 4:
                return sse(finished())
        return default_reply(body)

    client, server = serve(reply)
    agui.approval_turn(client, "t")
    assert server.sent() == [(APPROVAL,), *[(NUDGE,)] * 4, ("resume", [{"approved": True}])]


def test_approval_options_replace_prompts_and_check_the_tool():
    client, server = serve(lambda body: default_reply(body, tool="file_it", result="Filed X-1"))
    agui.approval_turn(
        client, "t", "please file", "nudge", max_nudges=1, expect_tool="file_it", result_check="Filed X-"
    )
    assert server.sent() == [("please file",), ("nudge",), ("resume", [{"approved": True}])]


def test_max_nudges_exhausted_fails_clearly():
    client, _ = serve(lambda body: sse(finished()))
    with pytest.raises(AssertionError, match="did not propose file_it after 1 nudge"):
        agui.approval_turn(client, "t", max_nudges=1, expect_tool="file_it")


def test_run_error_fails_with_its_message():
    client, _ = serve(lambda body: sse({"type": "RUN_ERROR", "message": "Model not found"}))
    with pytest.raises(AssertionError, match="Model not found"):
        agui.approval_turn(client, "t")


@pytest.mark.parametrize(
    "interrupts",
    [
        [approval("other_tool")],
        [approval("file_it", index=0), approval("file_it", index=1)],  # two proposed writes: never approve both
        [approval("file_it", reason="credential_required")],
    ],
)
def test_expected_tool_refuses_anything_else(interrupts):
    client, server = serve(lambda body: sse(finished(interrupts)))
    with pytest.raises(AssertionError):
        agui.approval_turn(client, "t", expect_tool="file_it")
    assert not any(body.get("resume") for body in server.bodies)  # nothing approved


def test_before_approve_sees_the_checked_interrupts_and_can_veto():
    client, server = serve(default_reply)
    seen = []
    agui.approval_turn(client, "t", "nudge", "nudge", expect_tool="send_message", before_approve=seen.append)
    assert [[i["metadata"]["action"]["name"] for i in s] for s in seen] == [["send_message"]]

    server.bodies.clear()

    def refuse(interrupts):
        raise AssertionError("not approving")

    with pytest.raises(AssertionError, match="not approving"):
        agui.approval_turn(client, "t", "nudge", "nudge", before_approve=refuse)
    assert server.bodies and not any(body.get("resume") for body in server.bodies)  # nothing approved


def test_approved_call_must_return_the_expected_result():
    client, _ = serve(lambda body: default_reply(body, result="Error: nope"))
    with pytest.raises(AssertionError, match="approved tool call did not run"):
        agui.approval_turn(client, "t")


def test_delegate_retries_with_the_next_prompt():
    client, server = serve(default_reply)
    agui.delegate_turn(client, "t")
    assert server.sent() == [(DELEGATE_1,), (DELEGATE_2,)]


def test_delegate_accepts_only_the_named_pause():
    client, _ = serve(lambda body: delegated("explorer", pause=credential_pause(), finish=False))
    events = agui.delegate_turn(
        client, "t", prompts=("go",), subagent="explorer", accept_pause={"credential_required:clone_repo"}
    )
    assert any(e["type"] == "SUBAGENT_STARTED" for e in events)
    agui.delegate_turn(client, "t", prompts=("go",), subagent="explorer", accept_pause={"credential_required"})
    for accept in ({"credential_required:other"}, {"tool_approval"}, set()):
        with pytest.raises(AssertionError):
            agui.delegate_turn(client, "t", prompts=("go",), subagent="explorer", accept_pause=accept)


def test_delegate_wrong_subagent_fails():
    client, _ = serve(lambda body: delegated())
    with pytest.raises(AssertionError):
        agui.delegate_turn(client, "t", prompts=("go",), subagent="explorer")


def test_paused_output_names_reason_and_tool_not_the_payload(capsys):
    client, _ = serve(lambda body: delegated("explorer", pause=credential_pause(), finish=False))
    agui.delegate_turn(client, "t", prompts=("go",), subagent="explorer", accept_pause={"credential_required"})
    out = capsys.readouterr().out
    assert "paused: credential_required (clone_repo)" in out and '"k"' not in out
