"""The OAuth plugin end to end over HTTP (/api/oauth/* and /generate/stream through AgentRunner.run),
with the fake Gateway, a fake AsyncOAuth, a fake GitHub and the in-memory Memory Service:
pause, connect, resume, decline, revoked grants, HITL interplay, and no token anywhere."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from datarobot.auth.datarobot.exceptions import OAuthAuthorizationExpired, OAuthAuthorizationNotFound
from datarobot.auth.oauth import OAuthToken
from langchain_core.tools import tool

import backend.graph
import backend.platform.identity
from backend.loader import Profile
from backend.platform.credentials.platform_oauth import NAMESPACE
from tests.backend.platform.test_credentials_run import _decoded
from tests.conftest import fake_settings
from tests.fakes.gateway import ok, tool_call, tool_calls
from tests.fakes.oauth import SCOPE_U, answer, interrupts, oauth_app_fixture, raw, tool_messages  # noqa: F401 - fixture

IDENTITY: dict[str, Any] = {"kind": "token", "provider": "github", "target": None, "scopes": [], "fields": []}
REPOS_CALL = tool_call("list_github_repos", {}, "call_g1")


@pytest.fixture
def rig(oauth_app):
    return oauth_app({"example_tools": True})


async def paused(rig, thread="t1", text="list my repos"):
    rig.gateway.script(REPOS_CALL)
    found = interrupts(await rig.run(thread, text))
    assert [i["reason"] for i in found] == ["credential_required"]
    return found


async def test_no_connection_pauses_with_credential_required(rig):
    (interrupt,) = await paused(rig)
    payload = raw(interrupt)
    assert payload["acquire"] == {"method": "oauth", "provider": "github"}
    assert interrupt["toolCallId"] == "call_g1" and payload["tool_call_id"] == "call_g1"
    assert payload["credential"] == IDENTITY
    assert payload["provider"] == "github" and payload["tool"] == "list_github_repos"
    assert rig.github.calls == 0


async def test_connect_then_resume_runs_the_tool_once_and_completes(rig):
    found = await paused(rig)
    assert (await rig.connect()).status_code == 200
    rig.gateway.script(ok("Here are your repos."))
    events = await rig.run("t1", resume=answer(found))
    assert interrupts(events) == []
    (message,) = tool_messages(events)
    assert "octocat/agent-demo" in message["content"]
    assert rig.github.calls == 1
    assert events[-1]["type"] == "RUN_FINISHED"


@pytest.mark.parametrize("status", ["resolved", "cancelled"])
async def test_declined_or_cancelled_is_an_error_with_no_second_prompt(rig, status):
    found = await paused(rig)
    rig.gateway.script(ok("Okay."))
    events = await rig.run("t1", resume=answer(found, acquired=False, status=status))
    assert interrupts(events) == []
    (message,) = tool_messages(events)
    assert "did not connect" in message["content"]
    assert rig.github.calls == 0


async def test_the_tool_retries_a_503(rig):
    await rig.connect()
    rig.github.unavailable = 1
    rig.gateway.script(REPOS_CALL, ok("Done."))
    (message,) = tool_messages(await rig.run("t0", "list my repos"))
    assert "octocat/agent-demo" in message["content"] and rig.github.calls == 2


async def connected_and_used(rig) -> str:
    await rig.connect()
    rig.gateway.script(REPOS_CALL, ok("Done."))
    events = await rig.run("t0", "list my repos")
    assert interrupts(events) == [] and rig.github.calls == 1
    return (await rig.services.store.get(NAMESPACE, SCOPE_U, "github"))["authorization_id"]


@pytest.mark.parametrize("gone", [OAuthAuthorizationExpired, OAuthAuthorizationNotFound])
async def test_revoked_at_the_platform_pauses_again_in_the_same_call(rig, gone):
    auth_id = await connected_and_used(rig)
    rig.component.gone[auth_id] = gone
    rig.github.rejected = set(rig.component.issued)  # the cached token now gets a 401
    found = await paused(rig, "t1")
    assert raw(found[0])["acquire"] == {"method": "oauth", "provider": "github"}
    assert (await rig.providers())["github"]["connected"] is False
    # Reconnect and resume: the same call completes.
    await rig.connect()
    rig.gateway.script(ok("Back."))
    events = await rig.run("t1", resume=answer(found))
    assert interrupts(events) == [] and "octocat/agent-demo" in tool_messages(events)[0]["content"]


async def test_refreshed_token_rejected_twice_drops_the_grant_and_pauses(rig):
    await connected_and_used(rig)
    rig.github.reject_all = True  # the provider rejects every token, the platform keeps refreshing
    refreshes = rig.component.refreshes
    found = await paused(rig, "t1")
    assert rig.component.refreshes == refreshes + 1  # one refresh after the first 401
    assert (await rig.providers())["github"]["connected"] is False
    assert raw(found[0])["credential"] == IDENTITY


async def test_hitl_approval_and_oauth_in_one_turn(oauth_app, monkeypatch):
    """An approval-gated tool and the OAuth tool in one turn: each interrupt gets its own
    answer, and declining the credential does not undo the approved call."""
    sent: list[str] = []

    @tool
    async def send_note(text: str) -> str:
        """Send a note."""
        sent.append(text)
        return f"sent {text}"

    monkeypatch.setitem(
        backend.graph.PROFILES, "oauth-hitl", lambda: Profile("You help.", [send_note], {"send_note": True})
    )
    rig = oauth_app({"example_tools": True}, agent_profile="oauth-hitl")
    rig.gateway.script(tool_calls(("send_note", {"text": "hi"}, "call_n"), ("list_github_repos", {}, "call_g")))
    first = interrupts(await rig.run("t1", "note and repos"))
    assert [i["reason"] for i in first] == ["tool_approval"]
    second_events = await rig.run(
        "t1", resume=[{"interruptId": i["id"], "status": "resolved", "payload": {"approved": True}} for i in first]
    )
    second = interrupts(second_events)
    assert [i["reason"] for i in second] == ["credential_required"] and second[0]["toolCallId"] == "call_g"
    assert sent == ["hi"]
    rig.gateway.script(ok("Sent the note; no repos."))
    third = await rig.run("t1", resume=answer(second, acquired=False))
    assert interrupts(third) == []
    contents = {m["toolCallId"]: m["content"] for m in tool_messages(third)}
    assert contents["call_n"] == "sent hi" and "did not connect" in contents["call_g"]
    assert sent == ["hi"] and rig.github.calls == 0


async def test_routes_and_runs_derive_the_same_scope_without_a_header(rig, monkeypatch):
    """No identity header: both the callback and the run fall back to DEFAULT_USER."""
    monkeypatch.setattr(backend.platform.identity, "get_settings", lambda: fake_settings(default_user="local-dev"))
    found = None
    rig.gateway.script(REPOS_CALL)
    found = interrupts(await rig.run("t1", "list my repos", who=None))
    state = await rig.authorize(who=None)
    assert (await rig.callback(state, who=None)).status_code == 200
    rig.gateway.script(ok("Here."))
    events = await rig.run("t1", resume=answer(found), who=None)
    assert interrupts(events) == [] and "octocat/agent-demo" in tool_messages(events)[0]["content"]


@pytest.mark.parametrize("capture", [False, True], ids=["content-off", "content-on"])
async def test_no_token_anywhere(oauth_app, fake, caplog, spans, capture):
    caplog.set_level(logging.DEBUG)
    rig = oauth_app({"example_tools": True}, otel_capture_message_content=capture)
    rig.component.exchange_token = OAuthToken(access_token="s3cret-gh-exchange")  # must be dropped
    # Pause, connect, resume.
    found = await paused(rig, "t1")
    await rig.connect()
    rig.gateway.script(ok("Here."))
    await rig.run("t1", resume=answer(found))
    # Decline.
    await rig.call("DELETE", "/api/oauth/github")
    found = await paused(rig, "t2")
    rig.gateway.script(ok("Okay."))
    await rig.run("t2", resume=answer(found, acquired=False))
    # Revoked: 401, refresh, 401, dropped, asked again.
    await rig.connect()
    rig.gateway.script(REPOS_CALL, ok("Done."))
    await rig.run("t3", "list my repos")
    rig.github.reject_all = True
    await paused(rig, "t4")
    await rig.providers()

    tokens = [*rig.component.issued, "s3cret-gh-exchange"]
    assert len(tokens) >= 4
    haystack: list[str] = []
    for session in fake.sessions.values():
        haystack += _decoded(session.wire()) + _decoded(session.events)
    for thread in ("t1", "t2", "t3", "t4"):
        haystack += _decoded(await rig.services.threads.history(SCOPE_U, thread))
    haystack += _decoded(rig.payloads) + rig.bodies + _decoded(rig.gateway.requests)
    for span in spans.get_finished_spans():
        haystack += _decoded(dict(span.attributes or {})) + [str(e.attributes) for e in span.events]
    haystack.append(caplog.text)
    text = "\n".join(haystack)
    # Positive control: the search sees tool output in the b64 checkpoint blobs.
    assert "octocat/agent-demo" in "\n".join(h for s in fake.sessions.values() for h in _decoded(s.events))
    for token in tokens:
        assert token not in text, token
