"""End-to-end check of the OAuth plugin against a running app and the mock providers service.

    uv run uvicorn tests.plugins.oauth.mock_server:app --port 8766
    OAUTH_ENDPOINT=http://localhost:8766/api/v2 OAUTH_EXAMPLE_TOOLS=true \\
        GITHUB_API_URL=http://localhost:8766 uv run uvicorn backend.main:app --port 8765 2>&1 | tee app.log
    uv run python -m tests.plugins.oauth.smoke http://localhost:8765 --mock http://localhost:8766 [--app-log app.log]

with ``PLUGINS=oauth`` and ``oauth: {providers: [{name: github, id: mock-github}]}`` in the
profile's ``workflow.yaml``.

Flow: disconnect -> ask for repos (credential_required, acquire oauth) -> consent at the mock
(the popup's part, done with redirects) -> connected with an account -> resume with
``{acquired: true, credential: <echoed>}`` -> the tool result has the mock repos -> the mock
revokes (410) -> ask again (credential_required, disconnected) -> decline (error result) ->
reconnect, revoke with 404, ask again (credential_required) -> cancel -> cancelled,
cross-user and replayed callbacks are rejected (400).

With ``--app-log`` it also checks which path the revokes took (the platform reported the
authorization gone). It prints no token; grep the logs for the mock's ``/admin/tokens``.
A real model may not call the tool: each turn is retried once with a blunter prompt.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Callable
from pathlib import Path

import httpx

from tests.e2e.agui import run_input, stream_run

PROMPTS = (
    "List my five most recently updated GitHub repositories.",
    "Call the `list_github_repos` tool now. Do not answer without calling it.",
)
GONE_LINE = "gone at the platform"


def outcome_interrupts(events: list[dict]) -> list[dict]:
    finished = [e for e in events if e["type"] == "RUN_FINISHED"][-1]
    return (finished.get("outcome") or {}).get("interrupts") or []


def tool_results(events: list[dict]) -> list[str]:
    """Tool message contents from the run's final MESSAGES_SNAPSHOT."""
    snapshots = [e for e in events if e["type"] == "MESSAGES_SNAPSHOT"]
    return [str(m.get("content")) for m in snapshots[-1]["messages"] if m.get("role") == "tool"] if snapshots else []


def ask(client: httpx.Client, thread_id: str, *, expect_interrupt: bool) -> list[dict]:
    for prompt in PROMPTS:
        events = stream_run(
            client, run_input(thread_id, [{"id": str(uuid.uuid4()), "role": "user", "content": prompt}])
        )
        if outcome_interrupts(events) if expect_interrupt else any("octocat/" in r for r in tool_results(events)):
            return events
        print("  (the model did not call the tool; retrying with a blunter prompt)")
    raise AssertionError("the model never called list_github_repos")


def resume(
    client: httpx.Client,
    thread_id: str,
    interrupts: list[dict],
    payload: Callable[[dict], dict] | None,
    status="resolved",
) -> list[dict]:
    answers = [
        {"interruptId": i["id"], "status": status, **({"payload": payload(i)} if payload else {})} for i in interrupts
    ]
    return stream_run(client, run_input(thread_id, [], resume=answers))


def check_credential_required(interrupts: list[dict], provider: str) -> dict:
    assert [i["reason"] for i in interrupts] == ["credential_required"], interrupts
    raw = interrupts[0]["metadata"]["langgraph"]["raw"]
    assert raw["acquire"] == {"method": "oauth", "provider": provider}, raw["acquire"]
    assert interrupts[0].get("toolCallId") and raw["tool_call_id"] == interrupts[0]["toolCallId"]
    assert set(raw["credential"]) == {"kind", "provider", "target", "scopes", "fields"}, raw["credential"]
    assert raw["credential"]["kind"] == "token" and raw["credential"]["provider"] == provider
    print("interrupt:", interrupts[0]["id"], interrupts[0].get("message"), {k: raw[k] for k in ("provider", "tool")})
    return raw


def echoed(acquired: bool):
    return lambda i: {"acquired": acquired, "credential": i["metadata"]["langgraph"]["raw"]["credential"]}


def consent(
    client: httpx.Client, mock: httpx.Client, provider: str, allow: bool = True
) -> tuple[httpx.Response, httpx.URL]:
    """What the popup does: authorize -> consent page -> decision -> redirect to the app's callback."""
    redirect_url = httpx.URL(client.post(f"/api/oauth/{provider}/authorize").json()["redirect_url"])
    query = dict(redirect_url.params)
    page = mock.get(redirect_url.path, params=query)
    assert page.status_code == 200 and "Mock GitHub" in page.text, page.text
    decision = mock.get("/authorize/decision", params={**query, "allow": "1" if allow else "0"})
    assert decision.status_code == 302, decision.text
    callback = httpx.URL(decision.headers["location"])
    return client.get(callback.path, params=dict(callback.params)), callback


def status(client: httpx.Client, provider: str) -> dict:
    return {p["name"]: p for p in client.get("/api/oauth/providers").json()["providers"]}[provider]


def gone_lines(log: Path | None) -> int:
    return log.read_text(errors="replace").count(GONE_LINE) if log else 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("--mock", default="http://localhost:8766")
    parser.add_argument("--provider", default="github")
    parser.add_argument("--app-log", type=Path, help="the app's log, to check which revoke path ran")
    args = parser.parse_args()

    client = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=httpx.Timeout(120, read=300))
    mock = httpx.Client(base_url=args.mock.rstrip("/"), follow_redirects=False)
    provider = args.provider

    client.delete(f"/api/oauth/{provider}")
    print("providers:", client.get("/api/oauth/providers").json())
    assert not status(client, provider)["connected"]
    thread_id = str(uuid.uuid4())

    print("\n== ask before connecting (expect credential_required)")
    interrupts = outcome_interrupts(ask(client, thread_id, expect_interrupt=True))
    check_credential_required(interrupts, provider)

    print("\n== consent at the provider")
    page, _ = consent(client, mock, provider)
    assert page.status_code == 200 and '"ok": true' in page.text, page.text
    connected = status(client, provider)
    assert connected["connected"] and connected["account"], connected
    print("connected as", connected["account"])

    print("\n== resume with the echoed credential (the tool call re-runs once)")
    events = resume(client, thread_id, interrupts, echoed(True))
    assert not outcome_interrupts(events), outcome_interrupts(events)
    assert any("octocat/agent-demo" in r for r in tool_results(events)), tool_results(events)

    for round_, code in ((1, 410), (2, 404)):
        if round_ == 2:
            print("\n== reconnect, check the tool works, then revoke with 404")
            page, _ = consent(client, mock, provider)
            assert page.status_code == 200
            ask(client, thread_id, expect_interrupt=False)
        gone_before = gone_lines(args.app_log)
        print(f"\n== the platform revokes the authorization ({code}); ask again (expect credential_required)")
        mock.post("/admin/revoke", params={"status": code}).raise_for_status()
        interrupts = outcome_interrupts(ask(client, thread_id, expect_interrupt=True))
        check_credential_required(interrupts, provider)
        assert not status(client, provider)["connected"], status(client, provider)
        if args.app_log:
            assert gone_lines(args.app_log) > gone_before, f"no '{GONE_LINE}' line in the app log after the {code}"
            print(f"app log: the 401 refreshed and the platform answered {code}; the authorization was dropped")
        if round_ == 1:
            print("\n== decline")
            events = resume(client, thread_id, interrupts, echoed(False))
        else:
            print("\n== cancel")
            events = resume(client, thread_id, interrupts, None, status="cancelled")
        assert not outcome_interrupts(events), outcome_interrupts(events)
        print("tool result:", tool_results(events)[-1])
        assert "did not connect" in tool_results(events)[-1], tool_results(events)

    print("\n== rejected callbacks")
    cancelled, _ = consent(client, mock, provider, allow=False)
    print("cancelled:", cancelled.status_code)
    assert cancelled.status_code == 400 and "cancelled" in cancelled.text
    redirect_url = httpx.URL(client.post(f"/api/oauth/{provider}/authorize").json()["redirect_url"])
    decision = mock.get("/authorize/decision", params={**dict(redirect_url.params), "allow": "1"})
    callback = httpx.URL(decision.headers["location"])
    other_user = client.get(
        callback.path, params=dict(callback.params), headers={"x-datarobot-user-id": "someone-else"}
    )
    print("other user:", other_user.status_code)
    assert other_user.status_code == 400 and "different user" in other_user.text
    replay = client.get(callback.path, params=dict(callback.params))
    print("replayed state:", replay.status_code)
    assert replay.status_code == 400 and "already used" in replay.text
    assert not status(client, provider)["connected"]

    history = client.get(f"/api/threads/{thread_id}/messages").json()
    print("\nstored history:", len(history["messages"]), "messages; pending interrupt:", bool(history["interrupt"]))
    client.delete(f"/api/threads/{thread_id}")
    print("\nOK", json.dumps(client.get("/api/oauth/providers").json()))


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAILED:", exc, file=sys.stderr)
        sys.exit(1)
