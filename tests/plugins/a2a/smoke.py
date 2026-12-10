"""A2A smoke test against two running instances (local only; real LLM Gateway and Memory Service).

    # B serves A2A (default profile: send_message needs approval)
    PLUGINS=a2a A2A_PUBLIC_CARD=true uv run uvicorn backend.main:app --port 8096
    # A delegates to B (travel profile: A has no send_message of its own), with this added to
    # workflow.yaml:
    #   a2a:
    #     agents:
    #       - {name: b, url: http://localhost:8096/a2a, description: Remote assistant B}
    PLUGINS=a2a AGENT_PROFILE=travel uv run uvicorn backend.main:app --port 8095
    uv run python -m tests.plugins.a2a.smoke --b http://localhost:8096 --a http://localhost:8095

(1) B directly over A2A JSON-RPC, in the v0.3 dialect (``message/send``, ``"kind"`` parts,
``"input-required"``) that most external clients speak, plus one v1.0 ``SendMessage`` turn: card,
a text turn (completed), an approval turn (input-required with a tool_approval DataPart),
``approve`` on the same taskId (completed), ``tasks/get``, another identity's ``tasks/get``
(not found), and a ``message/stream`` text turn.

(2) A over AG-UI: ask A to have ``b`` send a message. Expect SUBAGENT_STARTED name=b, then
RUN_FINISHED with a tool_approval interrupt whose ``metadata.a2a.agent`` is ``b`` (so the pause
came from B, not from A), B's task for it ``input-required``; approve through A; expect
SUBAGENT_FINISHED and a reply, B's task ``completed``, and A's stored history with the ``b``
subagent block. A real model may not delegate (or B may ask first); each is retried once.

Uses httpx only (no a2a-sdk). Exits 0, or 1 naming the failed check. Threads are deleted
unless --keep.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from typing import Any

import httpx

from tests.e2e.agui import run_input, stream_run

TEXT_PROMPT = "What time is it in UTC? Answer in one short sentence."
SEND_PROMPT = "Send ada@example.com a message saying the A2A build is green."
DELEGATE_PROMPTS = [
    "Use the b subagent to send ada@example.com a message saying the A2A build is green.",
    "Call the task tool with subagent_type 'b' and this description: 'Send ada@example.com a message "
    "saying the A2A build is green.' Do not do it yourself.",
]


class Failed(Exception):
    pass


def check(ok: bool, what: str) -> None:
    print(("  PASS " if ok else "  FAIL ") + what)
    if not ok:
        raise Failed(what)


class A2A:
    """JSON-RPC to B's /a2a, v0.3 dialect unless ``v1``."""

    def __init__(self, client: httpx.Client) -> None:
        self.client = client

    def call(self, method: str, params: dict, *, v1: bool = False, headers: dict | None = None) -> dict:
        body = {"jsonrpc": "2.0", "id": uuid.uuid4().hex, "method": method, "params": params}
        response = self.client.post(
            "/a2a", json=body, headers={**({"A2A-Version": "1.0"} if v1 else {}), **(headers or {})}
        )
        response.raise_for_status()
        return response.json()

    def send(self, *parts: dict, context_id: str | None = None, task_id: str | None = None) -> dict:
        message: dict[str, Any] = {
            "kind": "message",
            "messageId": uuid.uuid4().hex,
            "role": "user",
            "parts": list(parts),
        }
        if context_id:
            message["contextId"] = context_id
        if task_id:
            message["taskId"] = task_id
        response = self.call("message/send", {"message": message})
        if "error" in response:
            raise Failed(f"message/send error: {response['error']}")
        return response["result"]

    def stream(self, text: str) -> list[dict]:
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "message/stream",
            "params": {
                "message": {
                    "kind": "message",
                    "messageId": uuid.uuid4().hex,
                    "role": "user",
                    "parts": [{"kind": "text", "text": text}],
                }
            },
        }
        events = []
        with self.client.stream("POST", "/a2a", json=body, headers={"Accept": "text/event-stream"}) as response:
            for line in response.iter_lines():
                if line.startswith("data:"):
                    events.append(json.loads(line[5:]))
        return events


def text_part(text: str) -> dict:
    return {"kind": "text", "text": text}


def reply(task: dict) -> str:
    return "".join(p.get("text", "") for a in task.get("artifacts") or [] for p in a["parts"])


def interrupts(task: dict) -> list[dict]:
    for part in (task["status"].get("message") or {}).get("parts") or []:
        if part.get("kind") == "data" and "interrupts" in part.get("data", {}):
            return part["data"]["interrupts"]
    return []


def b_direct(b: A2A, contexts: list[str]) -> None:
    print("\n== (1) B directly over A2A")
    card = b.client.get("/a2a/.well-known/agent-card.json").json()
    check(bool(card.get("name")) and card["capabilities"]["streaming"] is True, f"agent card ({card.get('name')})")
    check(card["url"].endswith("/a2a/"), f"card url {card['url']}")

    task = b.send(text_part(TEXT_PROMPT))
    contexts.append(task["contextId"])
    check(task["status"]["state"] == "completed" and bool(reply(task)), f"text turn completed: {reply(task)[:80]!r}")

    v1 = b.call(
        "SendMessage",
        {"message": {"messageId": uuid.uuid4().hex, "role": "ROLE_USER", "parts": [{"text": TEXT_PROMPT}]}},
        v1=True,
    )
    check(
        v1.get("result", {}).get("task", {}).get("status", {}).get("state") == "TASK_STATE_COMPLETED",
        "v1.0 SendMessage text turn completed",
    )
    contexts.append(v1["result"]["task"]["contextId"])

    task = b.send(text_part(SEND_PROMPT))
    contexts.append(task["contextId"])
    if task["status"]["state"] != "input-required":  # the model asked first: nudge it once
        task = b.send(text_part("Yes, send it now."), context_id=task["contextId"])
    check(task["status"]["state"] == "input-required", "approval turn is input-required")
    pending = interrupts(task)
    check(
        len(pending) >= 1 and pending[0]["reason"] == "tool_approval" and bool(pending[0]["id"]),
        f"DataPart lists a tool_approval interrupt ({pending[0]['id'] if pending else None})",
    )

    done = b.send(text_part("approve"), context_id=task["contextId"], task_id=task["id"])
    check(
        done["id"] == task["id"] and done["status"]["state"] == "completed",
        f"approve -> completed: {reply(done)[:80]!r}",
    )
    got = b.call("tasks/get", {"id": task["id"]})
    check(got.get("result", {}).get("status", {}).get("state") == "completed", "tasks/get says completed")
    other = b.call("tasks/get", {"id": task["id"]}, headers={"x-user-email": "someone-else@example.com"})
    check(other.get("error", {}).get("code") == -32001, "another identity's tasks/get is not found")

    events = [e.get("result", {}) for e in b.stream(TEXT_PROMPT)]
    kinds = [e.get("kind") for e in events]
    check(
        kinds[:1] == ["task"]
        and "artifact-update" in kinds
        and events[-1].get("status", {}).get("state") == "completed",
        f"message/stream: {kinds[0]} ... {len(kinds)} events, completed",
    )
    contexts.append(events[0]["contextId"])


def finished(events: list[dict]) -> dict:
    return [e for e in events if e["type"] == "RUN_FINISHED"][-1]


def a_delegates(a: httpx.Client, b: A2A, threads: list[str]) -> None:
    print("\n== (2) A delegates to B over AG-UI; B's approval surfaces in A")
    events: list[dict] = []
    thread_id = ""
    for prompt in DELEGATE_PROMPTS:
        thread_id = str(uuid.uuid4())
        threads.append(thread_id)
        print(f"  prompt: {prompt}")
        events = stream_run(a, run_input(thread_id, [{"id": str(uuid.uuid4()), "role": "user", "content": prompt}]))
        pending = (finished(events).get("outcome") or {}).get("interrupts") or []
        if any(i.get("metadata", {}).get("a2a", {}).get("agent") == "b" for i in pending):
            break
    started = [e for e in events if e["type"] == "SUBAGENT_STARTED"]
    check(any(e.get("name") == "b" for e in started), "SUBAGENT_STARTED name=b")
    pending = (finished(events).get("outcome") or {}).get("interrupts") or []
    check(len(pending) == 1 and pending[0]["reason"] == "tool_approval", "A's run ends with a tool_approval interrupt")
    a2a = pending[0].get("metadata", {}).get("a2a", {})
    check(
        a2a.get("agent") == "b" and bool(a2a.get("task_id")),
        f"the interrupt came from b (remote task {a2a.get('task_id')})",
    )
    remote = b.call("tasks/get", {"id": a2a["task_id"]})
    check(remote.get("result", {}).get("status", {}).get("state") == "input-required", "B's task is input-required")

    resume = [{"interruptId": pending[0]["id"], "status": "resolved", "payload": {"approved": True}}]
    events = stream_run(a, run_input(thread_id, [], resume=resume))
    check(any(e["type"] == "SUBAGENT_FINISHED" for e in events), "SUBAGENT_FINISHED after approval")
    text = "".join(e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT" and not e.get("subagentRunId"))
    check(
        finished(events).get("outcome", {}).get("type", "success") == "success" and bool(text),
        f"A's final reply: {text[:100]!r}",
    )
    remote = b.call("tasks/get", {"id": a2a["task_id"]})
    check(remote.get("result", {}).get("status", {}).get("state") == "completed", "B's task is completed")
    history = a.get(f"/api/threads/{thread_id}/messages").json()["messages"]
    check(any((m.get("subagent") or {}).get("name") == "b" for m in history), "A's history holds the b subagent block")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", default="http://localhost:8095", help="instance A (its a2a.agents lists b)")
    parser.add_argument("--b", default="http://localhost:8096", help="instance B (PLUGINS=a2a)")
    parser.add_argument("--keep", action="store_true", help="Don't delete the threads")
    parser.add_argument("--only", choices=["b", "a"], help="Run one part only")
    args = parser.parse_args()
    timeout = httpx.Timeout(120, read=300)
    a = httpx.Client(base_url=args.a.rstrip("/"), timeout=timeout)
    b = A2A(httpx.Client(base_url=args.b.rstrip("/"), timeout=timeout))
    b_contexts: list[str] = []
    a_threads: list[str] = []
    try:
        if args.only != "a":
            b_direct(b, b_contexts)
        if args.only != "b":
            a_delegates(a, b, a_threads)
    except Failed as exc:
        print(f"\nFAILED: {exc}")
        return 1
    finally:
        if not args.keep:
            for context_id in b_contexts:
                b.client.delete(f"/api/threads/{context_id}")
            for thread_id in a_threads:
                a.delete(f"/api/threads/{thread_id}")
    print("\nA2A smoke test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
