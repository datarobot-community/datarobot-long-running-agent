"""End-to-end check of the guardrails plugin against a running server.

    PLUGINS=guardrails uv run uvicorn backend.main:app --port 8765
    uv run python -m tests.plugins.guardrails.smoke http://localhost:8765

Sends a prompt over the prompt guard's token limit (``--numbers``, default 2500 space-separated
numbers: about 6,500 cl100k tokens in about 11 KB) and checks
that the run finishes (RUN_FINISHED, no RUN_ERROR) with the guard's block message as an
ordinary assistant message, that the stored thread history ends with it, and that the stored
user message is the placeholder, not the prompt. The block message
is read from ``--config`` (default: the shipped moderation_config.yaml), so pass the same file
the server uses. ``--normal`` also sends a short prompt and checks the reply is not the block
message (that turn calls the LLM Gateway).
"""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path

import httpx
import yaml

from tests.e2e.agui import run_input, stream_run

BLOCKED_PROMPT = "[Message withheld by a guardrail.]"  # plugins.guardrails.moderation
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "plugins" / "guardrails" / "moderation_config.yaml"


def prompt_block_message(config: Path) -> str:
    raw = yaml.safe_load(config.read_text())
    guards = raw.get("guards") or [g for t in raw.get("targets") or [] for g in t.get("guards") or []]
    for guard in guards:
        intervention = guard.get("intervention") or {}
        if guard.get("stage") == "prompt" and intervention.get("action") == "block":
            return intervention["message"]
    raise SystemExit(f"{config} has no blocking prompt guard")


def assistant_text(events: list[dict]) -> str | None:
    snapshots = [e for e in events if e["type"] == "MESSAGES_SNAPSHOT"]
    replies = (
        [m for m in snapshots[-1]["messages"] if m["role"] == "assistant" and not m.get("subagentRunId")]
        if snapshots
        else []
    )
    return replies[-1].get("content") if replies else None


def check_finished(events: list[dict]) -> None:
    types = [e["type"] for e in events]
    assert "RUN_ERROR" not in types, [e for e in events if e["type"] == "RUN_ERROR"]
    assert types and types[-1] == "RUN_FINISHED", types[-5:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("--token")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--numbers", type=int, default=2500, help="How many numbers the long prompt holds")
    parser.add_argument("--normal", action="store_true", help="Also check a short prompt passes (calls the LLM)")
    parser.add_argument("--keep", action="store_true", help="Don't delete the threads at the end")
    args = parser.parse_args()

    block = prompt_block_message(args.config)
    headers = {"Authorization": f"Bearer {args.token}"} if args.token else {}
    client = httpx.Client(base_url=args.base_url.rstrip("/"), headers=headers, timeout=httpx.Timeout(120, read=300))

    thread_id = str(uuid.uuid4())
    client.post("/api/threads", json={"thread_id": thread_id}).raise_for_status()
    prompt = " ".join(str(i) for i in range(args.numbers))
    print(f"== a {len(prompt)}-character prompt (expect: {block!r})")
    events = stream_run(client, run_input(thread_id, [{"id": str(uuid.uuid4()), "role": "user", "content": prompt}]))
    check_finished(events)
    assert assistant_text(events) == block, assistant_text(events)
    history = client.get(f"/api/threads/{thread_id}/messages").json()["messages"]
    assert history[-1]["role"] == "assistant" and history[-1]["content"] == block, history[-1]
    users = [m["content"] for m in history if m["role"] == "user"]
    assert users == [BLOCKED_PROMPT], [u[:80] for u in users]
    print("  blocked: the reply and the stored history carry the guard's message; the prompt is withheld")

    if args.normal:
        normal = str(uuid.uuid4())
        client.post("/api/threads", json={"thread_id": normal}).raise_for_status()
        print("\n== a short prompt (expect a normal reply)")
        events = stream_run(
            client, run_input(normal, [{"id": str(uuid.uuid4()), "role": "user", "content": "Say hi in three words."}])
        )
        check_finished(events)
        reply = assistant_text(events)
        assert reply and reply != block, reply
        print(f"  passed: {reply[:80]!r}")
        if not args.keep:
            client.delete(f"/api/threads/{normal}")

    if not args.keep:
        client.delete(f"/api/threads/{thread_id}")
    print("\nOK")


if __name__ == "__main__":
    main()
