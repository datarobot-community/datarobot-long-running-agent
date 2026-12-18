"""git_repos end to end through ``AgentRunner.run`` (fake Gateway and Memory Service) against a
local smart-HTTP git server: clone_repo, then ls/read_file/grep under /repos/ (main agent and
a declarative subagent, and a profile subagent given only clone_repo by name), writes refused,
per-caller isolation, credential_required and the reject/retry ladder, and the token nowhere
it could leak."""

from __future__ import annotations

import base64
import json
import logging
import shutil

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool

import backend.graph
from backend.extensions import hookimpl
from backend.loader import BUILTIN_TOOL_NAMES, Profile
from backend.platform.credentials import Credential, CredentialNeeded, CredentialSpec
from backend.platform.identity import Caller
from backend.platform.threads import thread_key
from backend.server.factory import build_services
from plugins.git_repos import GitReposPlugin
from plugins.git_repos.cache import RepoRef
from tests.backend.test_plugin_host import PLUGIN_ENV
from tests.conftest import fake_settings
from tests.fakes.gateway import FakeGateway, ok, tool_call
from tests.fakes.git_http_server import TOKEN, commit, git_server, head  # noqa: F401 - fixture
from tests.fakes.runner_rig import FAST, Rig, install, run

B64 = base64.b64encode(f"x-access-token:{TOKEN}".encode()).decode()
ADA, BOB = Caller("ada", "user:ada"), Caller("bob", "user:bob")


def leaks(text: str) -> bool:
    return TOKEN in text or B64 in text


@pytest.fixture
async def rig(fake, monkeypatch, tmp_path, git_server):  # noqa: F811
    for name in (*PLUGIN_ENV, "GITHUB_ACCESS_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GITHUB_ACCESS_TOKEN", TOKEN)
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    rig = Rig(gateway, fake, {"agent_profile": "bare"})
    rig.server = git_server
    rig.w = f"/repos/acme/widgets@{head(git_server.root, 'acme/widgets')[:12]}"  # main's tree
    rig.plugin = GitReposPlugin()
    rig.section = {"allowed": ["acme/*"], "dir": str(tmp_path / "repos"), "base_url": git_server.url, "timeout": 20}
    yield rig
    await rig.aclose()


def results(result) -> dict[str, str]:
    """Tool results by tool call id, from the thread's state (a result the credential
    middleware returns without running the tool emits no TOOL_CALL_RESULT event)."""
    return result.tool_results


async def go(rig, *steps, caller=ADA, thread="t1", plugins=None, resume=None, text="look at acme/widgets"):
    rig.gateway.script(*steps)
    plugins = plugins or (rig.plugin,)
    settings = fake_settings(plugins, **FAST, **rig.overrides, git_repos=rig.section)
    services = build_services(settings, plugins)
    rig.built.append(services)
    result = await run(services, thread, None if resume else text, resume=resume, caller=caller)
    assert result.finished, (result.types(), result.error)
    config = {"configurable": {"thread_id": thread_key(caller.scope, thread)}}
    state = await services.runner.adapter.graph.aget_state(config)
    result.tool_results = {e.tool_call_id: e.content for e in result.events if e.type.value == "TOOL_CALL_RESULT"}
    result.tool_results |= {
        m.tool_call_id: m.content for m in state.values.get("messages", []) if isinstance(m, ToolMessage)
    }
    return result


async def test_scripted_explore_main_agent_and_declarative_subagent(rig):
    result = await go(
        rig,
        tool_call("clone_repo", {"repo": "acme/widgets"}, "c_clone"),
        tool_call("ls", {"path": f"{rig.w}"}, "c_ls"),
        tool_call("read_file", {"file_path": f"{rig.w}/README.md"}, "c_read"),
        tool_call("grep", {"pattern": "needle", "path": f"{rig.w}"}, "c_grep"),
        tool_call("glob", {"pattern": "**/*.py", "path": f"{rig.w}"}, "c_glob"),
        tool_call("write_file", {"file_path": f"{rig.w}/x.md", "content": "x"}, "c_write"),
        tool_call(
            "edit_file", {"file_path": f"{rig.w}/README.md", "old_string": "needle", "new_string": "pin"}, "c_edit"
        ),
        tool_call("task", {"description": "read the README", "subagent_type": "general-purpose"}, "c_task"),
        # The general-purpose (declarative) subagent sees the route too:
        tool_call("read_file", {"file_path": f"{rig.w}/README.md"}, "s_read"),
        tool_call("write_file", {"file_path": f"{rig.w}/y.md", "content": "y"}, "s_write"),
        ok("The README mentions a needle."),
        ok("Done."),
    )
    r = results(result)
    assert r["c_clone"].startswith("Cloned acme/widgets at ") and f"{rig.w}/" in r["c_clone"]
    assert "without files over 1 MB" in r["c_clone"]
    assert f"{rig.w}/README.md" in r["c_ls"] and ".git" not in r["c_ls"]
    assert "needle" in r["c_read"] and f"{rig.w}/README.md" in r["c_grep"]
    assert f"{rig.w}/src/app.py" in r["c_glob"]
    for key in ("c_write", "c_edit", "s_write"):
        assert "permission denied" in r[key].lower() or "read-only" in r[key].lower(), r[key]
    assert "needle" in r["s_read"] and "needle" in r["c_task"]
    tree = rig.plugin.cache.tree(ADA.scope, RepoRef("acme", "widgets"), head(rig.server.root, "acme/widgets"))
    assert sorted(p.name for p in tree.iterdir()) == ["README.md", "passwd-link", "src", "up-link"]
    assert "needle" in (tree / "README.md").read_text()  # nothing was written


@pytest.mark.parametrize("ripgrep", [True, False])
async def test_symlinks_inert(rig, monkeypatch, ripgrep):
    """Links in the repo are checked out as plain files holding their target: read_file shows
    the link text, and grep (ripgrep or the Python fallback) finds nothing from /etc/passwd."""
    if not ripgrep:
        import deepagents.backends.filesystem as fs

        monkeypatch.setattr(fs, "_resolve_ripgrep_path", lambda: None)
    elif shutil.which("rg") is None:
        pytest.skip("ripgrep is not installed")
    result = await go(
        rig,
        tool_call("clone_repo", {"repo": "acme/widgets"}, "c_clone"),
        tool_call("read_file", {"file_path": f"{rig.w}/passwd-link"}, "c_link"),
        tool_call("read_file", {"file_path": f"{rig.w}/up-link"}, "c_up"),
        tool_call("grep", {"pattern": "root", "path": "/repos/"}, "c_grep"),
        tool_call("glob", {"pattern": "**/*", "path": f"{rig.w}"}, "c_glob"),
        ok("ok"),
    )
    r = results(result)
    assert "/etc/passwd" in r["c_link"] and "root:" not in r["c_link"]
    assert "../../x" in r["c_up"]
    assert "passwd-link" not in r["c_grep"] and "root:" not in r["c_grep"]
    assert ".git" not in r["c_glob"]


async def test_user_b_cannot_read_user_a_clone(rig):
    await go(rig, tool_call("clone_repo", {"repo": "acme/widgets"}, "a_clone"), ok("cloned"))
    probes = (
        tool_call("ls", {"path": f"{rig.w}"}, "b_ls"),
        tool_call("ls", {"path": "/repos/"}, "b_root"),
        tool_call("grep", {"pattern": "needle", "path": "/repos/"}, "b_grep"),
        tool_call("grep", {"pattern": "needle", "path": "/"}, "b_grep_all"),
        tool_call("read_file", {"file_path": f"{rig.w}/README.md"}, "b_read"),
        tool_call("glob", {"pattern": "**/README.md", "path": "/repos/"}, "b_glob"),
    )
    bob = results(await go(rig, *probes, ok("nothing"), caller=BOB, thread="tb"))
    assert len(bob) == 6
    assert not any(
        "needle" in v or "widgets/README.md" in v or "widgets/src" in v for k, v in bob.items() if k != "b_read"
    )
    assert "needle" not in bob["b_read"] and ("not available" in bob["b_read"] or "not found" in bob["b_read"].lower())
    # Ada still sees her clone.
    ada = results(await go(rig, tool_call("grep", {"pattern": "needle", "path": "/repos/"}, "a_grep"), ok("found")))
    assert f"{rig.w}/README.md" in ada["a_grep"]


async def test_second_call_fetches_and_revoked_token_drops_the_copy(rig):
    await go(rig, tool_call("clone_repo", {"repo": "acme/widgets"}, "c1"), ok("cloned"))
    before = len(rig.server.upload_packs())
    new = commit(rig.server.root, "acme/widgets", {"NEW.md": "fresh\n"})
    r = results(
        await go(
            rig,
            tool_call("clone_repo", {"repo": "acme/widgets"}, "c2"),
            tool_call("read_file", {"file_path": f"/repos/acme/widgets@{new[:12]}/NEW.md"}, "c_new"),
            ok("again"),
        )
    )
    assert new in r["c2"] and f"/repos/acme/widgets@{new[:12]}/" in r["c2"] and "fresh" in r["c_new"]
    assert len(rig.server.upload_packs()) > before  # authenticated again, not served from cache
    # The token is revoked: the next call fails and the old tree is no longer readable.
    rig.server.token = "rotated"
    r = results(
        await go(
            rig,
            tool_call("clone_repo", {"repo": "acme/widgets"}, "c3"),
            tool_call("ls", {"path": f"{rig.w}"}, "c_ls"),
            tool_call("read_file", {"file_path": f"{rig.w}/README.md"}, "c_read"),
            ok("gone"),
        )
    )
    assert "rejected" in r["c3"] and not r["c3"].startswith("Cloned")
    assert "README" not in r["c_ls"] and "needle" not in r["c_read"]


async def test_bad_ref_keeps_the_clone_readable(rig):
    """A mistyped (or injected) ref is a tool error; the clone an earlier call returned stays."""
    r = results(
        await go(
            rig,
            tool_call("clone_repo", {"repo": "acme/widgets"}, "c1"),
            tool_call("clone_repo", {"repo": "acme/widgets", "ref": "no-such-branch"}, "c2"),
            tool_call("read_file", {"file_path": f"{rig.w}/README.md"}, "c_read"),
            ok("still there"),
        )
    )
    assert r["c1"].startswith("Cloned") and r["c2"].startswith("Error: could not clone") and "needle" in r["c_read"]


async def test_outside_allowlist_and_bad_names_refused_without_network(rig):
    """Refused before the credential is resolved: even a resolver that could ask the user is
    never called, nothing pauses, and the server sees no request."""
    probe = CountingResolver(acquire=True)
    result = await go(
        rig,
        tool_call("clone_repo", {"repo": "other/secret"}, "c_out"),
        tool_call("clone_repo", {"repo": "../x"}, "c_dots"),
        tool_call("clone_repo", {"repo": "acme/widgets/extra"}, "c_seg"),
        tool_call("clone_repo", {"repo": "acme/widgets", "ref": "--upload-pack=touch /tmp/x"}, "c_ref"),
        ok("refused"),
        plugins=with_probe(rig, probe),
    )
    r = results(result)
    assert "not in the repositories" in r["c_out"]
    assert all(v.startswith("Error:") for v in r.values())
    assert probe.calls == 0 and result.interrupts() == [] and rig.server.requests == []


async def test_no_token_clones_a_public_repo_anonymously(rig, monkeypatch):
    monkeypatch.delenv("GITHUB_ACCESS_TOKEN")
    rig.server.public.add("acme/widgets")
    r = results(await go(rig, tool_call("clone_repo", {"repo": "acme/widgets"}, "c1"), ok("cloned")))
    assert r["c1"].startswith("Cloned acme/widgets at ")
    assert rig.server.requests and not any(q.authorization for q in rig.server.requests)


async def test_no_token_and_a_private_repo_reports_the_missing_credential(rig, monkeypatch):
    monkeypatch.delenv("GITHUB_ACCESS_TOKEN")
    r = results(await go(rig, tool_call("clone_repo", {"repo": "acme/widgets"}, "c1"), ok("no token")))
    assert "No github credential" in r["c1"] and "can't be requested here" in r["c1"]
    assert rig.server.upload_packs(authed=True) == []  # one anonymous try, refused


async def test_wrong_token_retried_once_then_rejected(rig, monkeypatch, caplog, spans):
    monkeypatch.setenv("GITHUB_ACCESS_TOKEN", "ghp_wrongWRONGwrong0123456789")  # gitleaks:allow
    with caplog.at_level(logging.DEBUG):
        r = results(await go(rig, tool_call("clone_repo", {"repo": "acme/widgets"}, "c1"), ok("rejected")))
    assert "The github credential was rejected" in r["c1"]
    assert len(rig.server.upload_packs(authed=False)) == 2  # invalidate, then one retry
    assert "wrongWRONG" not in caplog.text + r["c1"]
    assert not list(rig.plugin.cache.root.glob("*/acme/widgets*"))


class CountingResolver:
    """A resolver for ``probe`` that can ask the user (``CredentialNeeded``) until ``tokens``
    has one; ``drop`` makes a repeated invalidate drop the grant (like PlatformOAuth)."""

    name = "probe"

    def __init__(self, *, acquire: bool = True, tokens: list[str] | None = None, drop: bool = False) -> None:
        self.acquire, self.tokens, self.drop = acquire, list(tokens or []), drop
        self.calls = 0
        self.invalidated: list[bool] = []

    async def resolve(self, spec, ctx):
        if spec.provider != "probe":
            return None
        self.calls += 1
        if self.tokens:
            return Credential({"access_token": self.tokens[0]}, source=self.name)
        if self.acquire:
            raise CredentialNeeded(spec, acquire={"method": "test", "provider": "probe"})
        return None

    async def invalidate(self, spec, ctx, credential=None, *, repeated=False):
        self.invalidated.append(repeated)
        if self.tokens:
            self.tokens.pop(0)
        return self.drop and repeated


class ResolverPlugin:
    name = "probe-resolver"

    def __init__(self, resolver) -> None:
        self.resolver = resolver

    @hookimpl
    def app_credential_resolvers(self):
        return {"probe": self.resolver}


def with_probe(rig, resolver):
    rig.plugin.spec = CredentialSpec("token", "probe")
    return (rig.plugin, ResolverPlugin(resolver))


async def test_credential_required_then_resume_clones_once(rig):
    probe = CountingResolver()
    plugins = with_probe(rig, probe)
    first = await go(rig, tool_call("clone_repo", {"repo": "acme/widgets"}, "c1"), plugins=plugins)
    (pause,) = first.interrupts()
    payload = pause.metadata["langgraph"]["raw"]
    assert (
        payload["reason"] == "credential_required"
        and payload["provider"] == "probe"
        and payload["tool"] == "clone_repo"
    )
    # One anonymous try, refused; nothing cloned before the pause.
    assert rig.server.upload_packs(authed=True) == [] and not list(rig.plugin.repos_dir.glob("*/acme"))
    probe.tokens.append(TOKEN)
    resume = [
        {
            "interruptId": pause.id,
            "status": "resolved",
            "payload": {"acquired": True, "credential": payload["credential"]},
        }
    ]
    second = await go(rig, ok("Cloned."), plugins=plugins, resume=resume)
    assert second.interrupts() == []
    (text,) = results(second).values()
    assert text.startswith("Cloned acme/widgets at ")
    # Exactly one fetch after the resume (one ref advertisement; protocol v2 then POSTs ls-refs and fetch).
    adverts = [r for r in rig.server.requests if r.method == "GET" and "git-upload-pack" in r.query and r.authed]
    assert len(adverts) == 1


async def test_rejected_twice_with_dropped_grant_asks_user(rig):
    probe = CountingResolver(tokens=["stale-1", "stale-2"], drop=True)
    first = await go(rig, tool_call("clone_repo", {"repo": "acme/widgets"}, "c1"), plugins=with_probe(rig, probe))
    (pause,) = first.interrupts()
    assert pause.metadata["langgraph"]["raw"]["reason"] == "credential_required"
    assert probe.invalidated == [False, True]
    assert len(rig.server.upload_packs(authed=False)) == 3  # both stale tokens, then one anonymous try


async def test_no_token_in_logs_results_spans_or_errors(rig, caplog, spans, monkeypatch):
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")
    with caplog.at_level(logging.DEBUG):
        ok_run = await go(
            rig,
            tool_call("clone_repo", {"repo": "acme/widgets"}, "c1"),
            tool_call("clone_repo", {"repo": "acme/missing"}, "c2"),
            tool_call("read_file", {"file_path": f"{rig.w}/README.md"}, "c3"),
            ok("done"),
        )
        rig.server.status_override, rig.server.override_body = 500, f"remote: echo {TOKEN}\n"
        bad_run = await go(rig, tool_call("clone_repo", {"repo": "acme/widgets"}, "c4"), ok("failed"), thread="t2")
    r = {**results(ok_run), **results(bad_run)}
    assert r["c1"].startswith("Cloned") and "not found" in r["c2"] and r["c4"].startswith("Error:")
    assert not any(leaks(v) for v in r.values())
    assert not leaks(caplog.text)
    attributes = [str(v) for span in spans.get_finished_spans() for v in (span.attributes or {}).values()]
    events = [str(e.attributes) for span in spans.get_finished_spans() for e in span.events]
    assert not any(leaks(a) for a in attributes + events)
    assert not any(leaks(str(e)) for e in ok_run.events + bad_run.events)


# --- a profile subagent given only clone_repo, by name ---


@tool
def echo(text: str) -> str:
    """Echo the text back (a main-agent tool the explorer is not given)."""
    return text


EXPLORER = {
    "name": "explorer",
    "description": "Clones a repository and reads it.",
    "system_prompt": "Explore. EXPLORER-PROMPT",
    "tools": ["clone_repo"],  # a plugin tool, named; the profile imports no plugin
}


@pytest.fixture
def explorer_profile(rig, monkeypatch):
    backend.graph.get_profile.cache_clear()
    monkeypatch.setitem(
        backend.graph.PROFILES, "explorer", lambda: Profile("Main.", tools=[echo], subagents=[EXPLORER])
    )
    rig.overrides["agent_profile"] = "explorer"
    yield rig
    backend.graph.get_profile.cache_clear()


def tool_names(request: dict) -> list[str]:
    return [t["function"]["name"] for t in request.get("tools", [])]


def is_explorer(request: dict) -> bool:
    return any(m["role"] == "system" and "EXPLORER-PROMPT" in json.dumps(m["content"]) for m in request["messages"])


async def test_profile_subagent_named_clone_repo_reads_repos(explorer_profile):
    rig = explorer_profile
    result = await go(
        rig,
        tool_call(
            "task", {"description": "clone acme/widgets and read its README", "subagent_type": "explorer"}, "c_task"
        ),
        tool_call("clone_repo", {"repo": "acme/widgets"}, "s_clone"),
        tool_call("read_file", {"file_path": f"{rig.w}/README.md"}, "s_read"),
        ok("The README mentions a needle."),
        ok("Done."),
        caller=ADA,
    )
    r = results(result)
    assert r["s_clone"].startswith("Cloned acme/widgets at ") and f"{rig.w}/" in r["s_clone"]
    assert "needle" in r["s_read"] and "needle" in r["c_task"]
    # The clone is Ada's (the subagent's tool runtime carried the caller), not Bob's.
    sha = head(rig.server.root, "acme/widgets")
    assert (rig.plugin.cache.tree(ADA.scope, RepoRef("acme", "widgets"), sha) / "README.md").is_file()
    assert not rig.plugin.cache.tree(BOB.scope, RepoRef("acme", "widgets"), sha).exists()

    main, *rest = rig.gateway.requests
    assert not is_explorer(main) and {"echo", "clone_repo", "task"} <= set(tool_names(main))
    sub = [q for q in rest if is_explorer(q)]
    assert len(sub) == 3  # clone, read, answer
    for request in sub:
        raw = set(tool_names(request))
        assert raw - BUILTIN_TOOL_NAMES == {"clone_repo"}
        assert "echo" not in raw and "task" not in raw  # narrowed; can't delegate back out

    sub_text = json.dumps(sub)
    assert not leaks(sub_text) and not any(leaks(v) for v in r.values())
    assert not any(leaks(str(e)) for e in result.events)


async def test_profile_subagent_naming_a_tool_no_plugin_offers_fails(explorer_profile):
    """Without the git_repos plugin, the explorer's named clone_repo fails build_services itself,
    naming the subagent and the tool."""
    with pytest.raises(ValueError, match=r"'explorer'.*'clone_repo'"):
        explorer_profile.services(())


async def test_clone_reports_git_progress_on_its_tool_call(rig):
    result = await go(rig, tool_call("clone_repo", {"repo": "acme/widgets"}, "c1"), ok("cloned"))
    progress = [e.value for e in result.events if e.type.value == "CUSTOM" and e.name == "tool_progress"]
    assert progress and all(p["toolCallId"] == "c1" for p in progress), result.types()
    assert not any(leaks(p["text"]) for p in progress)
