"""End-to-end check of the JDBC plugin against a running app with a local DuckDB source.

With this in ``workflow.yaml``, from the repo root (the seed path is relative)::

    jdbc:
      sources:
        - {name: demo, display_name: Demo, backend: duckdb, url: ":memory:",
           seed: plugins/jdbc/demo.sql, credentials: {kind: none}, write: {approval: impact},
           max_rows: 500, description: Demo orders and customers}

run::

    PLUGINS=jdbc uv run uvicorn backend.main:app --port 8765
    uv run python -m tests.plugins.jdbc.smoke http://localhost:8765

Needs LLM Gateway access (DATAROBOT_ENDPOINT / DATAROBOT_API_TOKEN), like tests/e2e/test_agent.py.
Checks: (1) a ``sql_query`` result carries seeded rows; (2) a 120-row query returns a
``/results/<id>.csv`` path; (3) an ``sql_execute`` UPDATE pauses with a ``tool_approval``
interrupt showing "Estimated rows affected"; (4) after approving, a re-query shows the change (a status unique to the run);
(5) a second write is denied and the data is unchanged. A real model may not call the tool
when asked: each turn is retried once with a blunter prompt.

``tests/e2e/agui.py`` has no helper for answering ``tool_approval``; ``resume`` here answers each
AG-UI interrupt (id ``<langgraph id>:<index>``) with ``{"approved": true|false}``.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid

import httpx

from tests.e2e.agui import run_input, stream_run

SOURCE = "demo"


def message(text: str) -> list[dict]:
    return [{"id": str(uuid.uuid4()), "role": "user", "content": text}]


def results(events: list[dict]) -> list[str]:
    """Tool results streamed in this run, plus the tool messages of its last snapshot (a rejected
    write never runs the tool, so it has no TOOL_CALL_RESULT, as with core HITL rejections)."""
    found = [str(e.get("content")) for e in events if e["type"] == "TOOL_CALL_RESULT"]
    snapshots = [e for e in events if e["type"] == "MESSAGES_SNAPSHOT"]
    if snapshots:
        found += [str(m.get("content")) for m in snapshots[-1]["messages"] if m.get("role") == "tool"]
    return found


def interrupts(events: list[dict]) -> list[dict]:
    finished = [e for e in events if e["type"] == "RUN_FINISHED"]
    return ((finished[-1].get("outcome") or {}).get("interrupts") or []) if finished else []


def check(condition: bool, what: str) -> None:
    print(f"  {'ok ' if condition else 'FAIL'} {what}")
    if not condition:
        raise AssertionError(what)


def turn(client: httpx.Client, thread: str, prompts: tuple[str, str], done) -> list[dict]:
    """Run the first prompt; if ``done(events)`` is false, the blunter second one."""
    for prompt in prompts:
        events = stream_run(client, run_input(thread, message(prompt)))
        check("RUN_ERROR" not in [e["type"] for e in events], "no RUN_ERROR")
        if done(events):
            return events
        print("  (not what was asked; retrying with a blunter prompt)")
    raise AssertionError(f"the model never did it: {prompts[1]}")


def query(client: httpx.Client, thread: str, sql: str, ask: str) -> list[dict]:
    blunt = f"Call the `sql_query` tool now with source={SOURCE!r} and sql={sql!r}. Do not answer without calling it."
    return turn(client, thread, (ask, blunt), lambda ev: any('"columns"' in r for r in results(ev)))


def resume(client: httpx.Client, thread: str, found: list[dict], approved: bool) -> list[dict]:
    answers = [{"interruptId": i["id"], "status": "resolved", "payload": {"approved": approved}} for i in found]
    events = stream_run(client, run_input(thread, [], resume=answers))
    check("RUN_ERROR" not in [e["type"] for e in events], "no RUN_ERROR on resume")
    return events


def write(client: httpx.Client, thread: str, order_id: int, status: str) -> list[dict]:
    sql = "UPDATE orders SET status = ? WHERE id = ?"
    ask = f"In the {SOURCE} source, set the status of order {order_id} to {status!r} (use sql_execute with binds)."
    blunt = (
        f"Call the `sql_execute` tool now with source={SOURCE!r}, sql={sql!r} and bind=[{status!r}, {order_id}]. "
        "Do not answer without calling it."
    )
    events = turn(
        client, thread, (ask, blunt), lambda ev: any(i.get("reason") == "tool_approval" for i in interrupts(ev))
    )
    found = interrupts(events)
    for i in found:
        print(f"  interrupt {i['id']}: {i.get('message')!r}")
    return found


def status_of(client: httpx.Client, thread: str, order_id: int) -> str:
    sql = f"SELECT status FROM orders WHERE id = {order_id}"
    events = query(client, thread, sql, f"Run `{sql}` on the {SOURCE} source with sql_query and tell me the status.")
    for r in reversed(results(events)):
        if '"columns"' in r:
            return json.loads(r)["rows"][0][0]
    raise AssertionError("no query result")


def run(base_url: str) -> None:
    client = httpx.Client(base_url=base_url.rstrip("/"), timeout=httpx.Timeout(120, read=300))
    thread = str(uuid.uuid4())
    held = f"held-{thread[:6]}"  # unique per run: the server's :memory: database outlives a run

    print("1. sql_query")
    events = query(
        client,
        thread,
        "SELECT id, name, region FROM customers ORDER BY id",
        f"List the customers in the {SOURCE} SQL source (id, name, region).",
    )
    check(any("Acme" in r for r in results(events)), "the result has seeded rows (Acme)")

    print("2. a large result goes to /results/")
    events = query(
        client,
        thread,
        "SELECT * FROM orders ORDER BY id",
        f"Fetch every row of the orders table in {SOURCE} with one sql_query call (SELECT * FROM orders ORDER BY id).",
    )
    check(
        any("/results/" in r and '"file_rows": 120' in r for r in results(events)),
        "120 rows saved to /results/<id>.csv",
    )

    print("3. sql_execute pauses for impact approval")
    before = status_of(client, thread, 1)
    found = write(client, thread, 1, held)
    check(
        len(found) == 1 and "Estimated rows affected: 1" in found[0]["message"],
        "tool_approval with 'Estimated rows affected: 1'",
    )

    print("4. approve: the change is visible")
    events = resume(client, thread, found, True)
    check(any(r.startswith("Executed on Demo") for r in results(events)), "sql_execute ran")
    check(status_of(client, thread, 1) == held, f"order 1 is {held} (was {before})")

    print("5. deny: nothing changes")
    before = status_of(client, thread, 2)
    found = write(client, thread, 2, held)
    events = resume(client, thread, found, False)
    check(any("rejected this write" in r for r in results(events)), "the rejection is the tool's result")
    check(status_of(client, thread, 2) == before, f"order 2 is still {before}")
    client.delete(f"/api/threads/{thread}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    args = parser.parse_args()
    try:
        run(args.base_url)
    except AssertionError as exc:
        print(f"FAILED: {exc}")
        sys.exit(1)
    print("JDBC smoke test passed")


if __name__ == "__main__":
    main()
