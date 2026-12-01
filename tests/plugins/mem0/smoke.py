"""Live smoke test of the mem0 plugin against the real Memory Service (local run, no deploy).

Start the server with the plugin on and a throwaway space key, then point this at it with the
same key (it reads DATAROBOT_ENDPOINT / DATAROBOT_API_TOKEN, as the server does):

    KEY=my-agent-mem0-smoke-$(date +%s)
    PLUGINS=mem0 MEM0_SPACE_KEY=$KEY uv run uvicorn backend.main:app --port 8080
    uv run python -m tests.plugins.mem0.smoke http://localhost:8080 --space-key $KEY

Flow: user A states a fact in thread 1 -> poll mem0 directly (A's filters) until the
extraction lands -> user A asks in a new thread and the answer mentions it -> user B: a direct
search with B's filters returns nothing (the isolation check), and B's answer does not mention
it (secondary; it depends on the model) -> measure search latency -> delete the space (in a
finally block, unless --keep). Exits 0 when every check passes.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import statistics
import sys
import time
import uuid

import httpx
from datarobot.application_utils.persistence import DRMemoryServiceClient, DRMemorySpace

from backend.platform.identity import scope_for
from plugins.mem0 import client as mem0_client
from tests.e2e.agui import run_input, stream_run

FACT = "My favorite color is teal."
QUESTION = "What's my favorite color? Answer in one short sentence."
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: object = "") -> None:
    results.append((name, ok, str(detail)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


def ask(http: httpx.Client, user: str, text: str) -> str:
    events = stream_run(
        http,
        run_input(str(uuid.uuid4()), [{"id": uuid.uuid4().hex, "role": "user", "content": text}]),
        headers={"x-datarobot-user-id": user},
    )
    assert not [e for e in events if e["type"] == "RUN_ERROR"], "run failed"
    return "".join(e.get("delta", "") for e in events if e["type"] == "TEXT_MESSAGE_CONTENT")


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("--space-key", required=True, help="the server's MEM0_SPACE_KEY")
    parser.add_argument(
        "--agent-id",
        default=os.getenv("MEM0_AGENT_ID") or os.getenv("MEMORY_SPACE_ID", ""),
        help="the server's MEM0_AGENT_ID (default: MEMORY_SPACE_ID)",
    )
    parser.add_argument("--wait", type=float, default=90, help="seconds to wait for extraction")
    parser.add_argument("--keep", action="store_true", help="don't delete the space")
    args = parser.parse_args()

    endpoint, token = os.environ["DATAROBOT_ENDPOINT"].rstrip("/"), os.environ["DATAROBOT_API_TOKEN"]
    run_tag = uuid.uuid4().hex[:8]
    alice, bob = f"mem0-smoke-a-{run_tag}", f"mem0-smoke-b-{run_tag}"
    http = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=httpx.Timeout(120, read=300))
    dr = DRMemoryServiceClient(endpoint=endpoint, api_token=token)
    space = await DRMemorySpace.post(dr, deduplication_key=args.space_key)  # adopts the server's space
    print(f"space {space.id} (key {args.space_key}), extraction model {space.llm_model_name}, agent_id {args.agent_id}")
    gateway = None
    try:
        check("space has an extraction model", bool(space.llm_model_name), space.llm_model_name)
        mem0 = await mem0_client.build_client(
            endpoint,
            token,
            space.id,
            search_transport=httpx.AsyncHTTPTransport(),
            other_transport=httpx.AsyncHTTPTransport(),
        )
        gateway = mem0_client.Mem0Gateway(mem0)

        async def search(user: str) -> list[dict]:
            return await gateway.search("favorite color", user_id=scope_for(user), agent_id=args.agent_id, top_k=5)

        print("\n== user A states a fact")
        stated = time.monotonic()
        ask(http, alice, FACT)
        polls, hits = 0, []
        while time.monotonic() - stated < args.wait:
            polls += 1
            hits = await search(alice)
            if any("teal" in h.get("memory", "").lower() for h in hits):
                break
            await asyncio.sleep(2)
        latency = time.monotonic() - stated
        check(
            "extraction lands for A",
            bool(hits),
            f"{latency:.1f}s after the turn started, {polls} poll(s): {[h.get('memory') for h in hits]}",
        )

        print("\n== user A, new thread")
        answer = ask(http, alice, QUESTION)
        check("A recalls the fact in a new thread", "teal" in answer.lower(), answer.strip()[:200])

        print("\n== user B")
        b_hits = await search(bob)
        check("B's search filters return none of A's memories", b_hits == [], b_hits)
        answer = ask(http, bob, QUESTION)
        check("B's answer does not mention it (secondary)", "teal" not in answer.lower(), answer.strip()[:200])

        timings = []
        for _ in range(20):
            started = time.monotonic()
            await search(alice)
            timings.append((time.monotonic() - started) * 1000)
        timings.sort()
        p95 = timings[int(len(timings) * 0.95) - 1]
        print(
            f"\nsearch latency over {len(timings)}: p50 {statistics.median(timings):.0f} ms, p95 {p95:.0f} ms, max {timings[-1]:.0f} ms"
        )
    finally:
        if gateway is not None:
            await gateway.aclose()
        if args.keep:
            print(f"kept space {space.id}")
        else:
            await space.delete()
            print(f"deleted space {space.id}")
        await dr.aclose()
    failed = [name for name, ok, _ in results if not ok]
    print("\nALL PASS" if not failed else f"\nFAILED: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
