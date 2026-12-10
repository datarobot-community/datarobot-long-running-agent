"""End-to-end check of the Global MCP plugin against a running app and the stub MCP server.

    MOCK_SESSION_SECRET_KEY=$SECRET uv run uvicorn tests.plugins.mcp.mock_server:app --port 8767 2>&1 | tee stub.log
    PLUGINS=mcp SESSION_SECRET_KEY=$SECRET LOG_LEVEL=DEBUG uv run uvicorn backend.main:app --port 8765 2>&1 | tee app.log
    uv run python -m tests.plugins.mcp.smoke http://localhost:8765 --mock http://localhost:8767 \\
        --grep app.log stub.log

with the stub and the probe provider in ``workflow.yaml`` (plugins/mcp/README.md, "Local check").

Checks: discovery (a ``tools/list`` with the app token's fingerprint); a ``catalog_query_datastore``
turn whose result has the stub's rows and whose MCP requests carried the app token as Bearer, an
auth context signed for the caller's ``x-datarobot-user-id``, and the opted-in probe token; a
``ds-nocred`` turn that finishes (no RUN_ERROR) with a credential error result. ``--grep`` then
looks for every secret (the DR token, each issued auth context, the probe token,
SESSION_SECRET_KEY) in the given files, this script's output and the threads' history.

``--live`` points at real Global MCP (a server named ``global`` with no url) and only runs the query turns:
``--datastore <id>`` (a connection the caller has a credential for) and/or ``--nocred-datastore
<id>`` (one they have none for). A real model may not
call the tool: each turn is retried once with a blunter prompt.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import os
import sys
import time
import uuid
from pathlib import Path

import httpx

from tests.e2e.agui import run_input, stream_run

QUERY = "catalog_query_datastore"


def fingerprint(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()[:12]


def tool_results(events: list[dict]) -> list[str]:
    return [str(e.get("content")) for e in events if e["type"] == "TOOL_CALL_RESULT"]


def ask(client: httpx.Client, thread: str, datastore: str, headers: dict[str, str], expect: str) -> list[dict]:
    prompts = (
        f"Show me the rows of SELECT * FROM ORDERS in DataRobot datastore {datastore}.",
        f"Call the `{QUERY}` tool now with datastore_id={datastore!r} and sql='SELECT * FROM ORDERS'. "
        "Do not answer without calling it.",
    )
    for prompt in prompts:
        events = stream_run(
            client, run_input(thread, [{"id": str(uuid.uuid4()), "role": "user", "content": prompt}]), headers
        )
        if any(expect.lower() in r.lower() for r in tool_results(events)):
            return events
        print("  (no matching tool result; retrying with a blunter prompt)")
    raise AssertionError(f"the model never called {QUERY} on {datastore}")


def check(condition: bool, what: str) -> None:
    print(f"  {'ok ' if condition else 'FAIL'} {what}")
    if not condition:
        raise AssertionError(what)


def run(args: argparse.Namespace, out: io.StringIO) -> None:
    client = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=httpx.Timeout(120, read=300))
    mock = httpx.Client(base_url=args.mock.rstrip("/"), timeout=10) if args.mock else None
    dr_token = os.environ.get("DATAROBOT_API_TOKEN", "")
    user = f"smoke-{uuid.uuid4().hex[:8]}"
    probe = f"probe-tok-{uuid.uuid4().hex}"
    headers = {"x-datarobot-user-id": user, "x-datarobot-user-email": f"{user}@example.com"}
    if not args.live:
        headers["x-datarobot-probe-access-token"] = probe

    print("1. discovery")
    if mock:
        listed = [r for r in mock.get("/admin/requests").json() if r["method"] == "tools/list"]
        check(any(r["bearer_sha256"] == fingerprint(dr_token) for r in listed), "tools/list sent with the app token")
        mock.delete("/admin/requests")

    print("2. catalog_query_datastore")
    thread_ok = str(uuid.uuid4()) if args.datastore else None
    if thread_ok:
        started = time.monotonic()
        events = ask(client, thread_ok, args.datastore, headers, expect="ACME" if not args.live else "")
        print(f"  turn took {time.monotonic() - started:.2f}s")
        check("RUN_ERROR" not in [e["type"] for e in events], "no RUN_ERROR")
    else:
        print("  skipped (no --datastore)")
    if mock:
        recorded = mock.get("/admin/requests").json()
        calls = [r for r in recorded if r["tool"] == QUERY]
        check(bool(calls), "the stub got the tools/call")
        print(f"  MCP requests per tool call: {[r['method'] for r in recorded][: len(recorded) // max(len(calls), 1)]}")
        check(
            all(r["bearer_sha256"] == fingerprint(dr_token) for r in recorded),
            "every request: Bearer = DATAROBOT_API_TOKEN",
        )
        check(
            all(isinstance(r["context"], dict) and r["context"]["user"]["id"] == user for r in recorded),
            "every request: auth context signed for the caller (verified with the shared secret)",
        )
        check(
            all(r["forwarded"] == ["x-datarobot-probe-access-token"] for r in calls), "opted-in probe token forwarded"
        )
        mock.delete("/admin/requests")

    print("3. missing credential")
    if args.nocred_datastore:
        thread_nc = str(uuid.uuid4())
        events = ask(client, thread_nc, args.nocred_datastore, headers, expect="credential")
        check(
            events[-1]["type"] == "RUN_FINISHED" and "RUN_ERROR" not in [e["type"] for e in events], "the run finished"
        )
        print(f"  tool result: {[r for r in tool_results(events) if 'credential' in r.lower()][0][:300]}")
    else:
        print("  skipped (no --nocred-datastore)")
        thread_nc = None

    if args.grep is not None:
        print("4. secrets")
        secrets = {"DATAROBOT_API_TOKEN": dr_token, "probe token": probe}
        if secret := os.environ.get("SESSION_SECRET_KEY"):
            secrets["SESSION_SECRET_KEY"] = secret
        if mock:
            for i, token in enumerate(mock.get("/admin/tokens").json()):
                secrets[f"auth context #{i}"] = token
        haystack = {str(p): Path(p).read_text(errors="replace") for p in args.grep}
        for thread in filter(None, (thread_ok, thread_nc)):
            haystack[f"thread {thread}"] = client.get(f"/api/threads/{thread}/messages", headers=headers).text
        haystack["smoke output"] = out.getvalue()
        for name, value in secrets.items():
            hits = [where for where, text in haystack.items() if value and value in text]
            check(not hits, f"{name} appears nowhere ({len(haystack)} sources)" + (f": {hits}" if hits else ""))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("--mock", help="the stub MCP server's base URL")
    parser.add_argument("--live", action="store_true", help="real Global MCP: no stub assertions")
    parser.add_argument("--datastore", default=None, help="default (stub): ds-1")
    parser.add_argument("--nocred-datastore", default=None)
    parser.add_argument("--grep", nargs="*", default=None, help="log files to search for secrets")
    args = parser.parse_args()
    if not args.live:
        args.datastore = args.datastore or "ds-1"
        args.nocred_datastore = args.nocred_datastore or "ds-nocred"
        if not args.mock:
            parser.error("--mock is required without --live")
    out = io.StringIO()
    stdout = sys.__stdout__
    assert stdout is not None

    class Tee(io.TextIOBase):
        def write(self, s: str) -> int:
            out.write(s)
            return stdout.write(s)

    try:
        with contextlib.redirect_stdout(Tee()):
            run(args, out)
    except AssertionError as exc:
        print(f"FAILED: {exc}")
        sys.exit(1)
    print("MCP smoke test passed")


if __name__ == "__main__":
    main()
