"""Extra read-only filesystem routes (``backend.loader``): ``ReadOnlyRoute``, ``merge_routes``,
``route_permissions``; and, through ``build_graph``, routes a plugin mounts next to /skills/."""

from __future__ import annotations

import logging
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest
from deepagents import FilesystemPermission
from deepagents.backends import CompositeBackend, StateBackend
from deepagents.middleware.filesystem import FilesystemMiddleware, _check_fs_permission
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from backend import graph
from backend.extensions import Extensions
from backend.loader import (
    RESERVED_ROUTES,
    ReadOnlyFilesystemBackend,
    ReadOnlyRoute,
    compose_backend,
    merge_permissions,
    merge_routes,
    route_permissions,
)
from backend.platform.identity import Caller
from backend.server.context import RunContext
from tests.backend.test_loader import CONFIG, build, call, scripted
from tests.backend.test_loader import use_profile as use_profile  # a fixture


@pytest.fixture
def data(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    (root / "notes.md").write_text("a needle in a haystack\n")
    return root


def disk(root: Path) -> ReadOnlyFilesystemBackend:
    return ReadOnlyFilesystemBackend(root_dir=root, virtual_mode=True)


def snapshot(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): p.read_text() for p in sorted(root.rglob("*")) if p.is_file()}


def refused(route) -> list[str | None]:
    return [
        route.write("/x.md", "x").error,
        route.edit("/notes.md", "needle", "pin").error,
        route.delete("/notes.md").error,
        route.upload_files([("/x.md", b"x")])[0].error,
    ]


def explode(_runtime):
    raise AssertionError("the factory must not be resolved")


# ReadOnlyRoute


def test_static_route_reads_and_refuses_writes(data):
    before = snapshot(data)
    route = ReadOnlyRoute(disk(data))
    assert [e["path"] for e in route.ls("/").entries or []] == ["/notes.md"]
    file_data = route.read("/notes.md").file_data
    assert file_data is not None and "needle" in file_data["content"]
    assert [m["path"] for m in route.grep("needle", "/").matches or []] == ["/notes.md"]
    assert [m["path"] for m in route.glob("*.md").matches or []] == ["/notes.md"]
    content = route.download_files(["/notes.md"])[0].content
    assert content is not None and content.startswith(b"a needle")
    errors = refused(route)
    assert all(errors) and errors[-1] == "permission_denied"
    assert snapshot(data) == before


def test_writes_never_resolve_the_factory(data):
    assert all(refused(ReadOnlyRoute(explode)))


async def test_async_paths(data):
    before = snapshot(data)
    route = ReadOnlyRoute(disk(data))
    assert [e["path"] for e in (await route.als("/")).entries or []] == ["/notes.md"]
    file_data = (await route.aread("/notes.md")).file_data
    assert file_data is not None and "needle" in file_data["content"]
    assert [m["path"] for m in (await route.agrep("needle", "/", max_count=5)).matches or []] == ["/notes.md"]
    assert [m["path"] for m in (await route.aglob("*.md")).matches or []] == ["/notes.md"]
    assert (await route.adownload_files(["/notes.md"]))[0].content
    blocked = ReadOnlyRoute(explode)
    assert (await blocked.awrite("/x.md", "x")).error
    assert (await blocked.aedit("/notes.md", "needle", "pin")).error
    assert (await blocked.adelete("/notes.md")).error
    assert (await blocked.aupload_files([("/x.md", b"x")]))[0].error == "permission_denied"
    assert snapshot(data) == before


def test_factory_gets_none_outside_a_graph(data):
    seen = []

    def factory(runtime):
        seen.append(runtime)
        return None if runtime is None else disk(data)  # the contract: no runtime, nothing

    route = ReadOnlyRoute(factory)
    assert route.ls("/").entries == []
    assert route.grep("needle").matches == [] and route.glob("**/*.md").matches == []
    assert "not available" in (route.read("/notes.md").error or "")
    assert route.download_files(["/notes.md"])[0].error == "file_not_found"
    assert seen == [None] * 5  # resolved on every file operation


def test_a_failing_factory_is_an_empty_route_and_logs_only_the_class(data, caplog):
    def factory(_runtime):
        raise PermissionError("/home/secret token=abc")

    route = ReadOnlyRoute(factory, name="/data/")
    with caplog.at_level(logging.WARNING, logger="backend.loader"):
        assert route.ls("/").entries == []
    assert "PermissionError" in caplog.text and "/data/" in caplog.text
    assert "secret" not in caplog.text and "abc" not in caplog.text
    assert route.grep("needle").matches == [] and route.read("/notes.md").error


# merge_routes


def test_merge_routes_wraps_extra_routes(data):
    own = {"/skills/": disk(data)}
    routes = merge_routes(own, {"/data/": disk(data), "/repos/": lambda rt: None})
    assert routes["/skills/"] is own["/skills/"]
    assert isinstance(routes["/data/"], ReadOnlyRoute) and isinstance(routes["/repos/"], ReadOnlyRoute)
    assert compose_backend({}, {}) is None
    assert isinstance(compose_backend({}, {"/data/": disk(data)}), CompositeBackend)


@pytest.mark.parametrize(
    "routes",
    [
        {"/skills/": None},  # reserved even when the profile has no skills
        {"/skills/x/": None},
        {"/Skills/": None},
        {"/large_tool_results/": None},
        {"/conversation_history/": None},
        {"/data/": None, "/data/sub/": None},
        {"/data/": None, "/DATA/": None},
        {"data/": None},
        {"/data": None},
        {"/": None},
        {"//": None},
        {"/a//b/": None},
        {"/../": None},
        {"/a/../b/": None},
        {"/./": None},
        {"/da ta/": None},
        {"/da*/": None},
        {"/da?/": None},
        {"/da[t]a/": None},
    ],
)
def test_bad_or_overlapping_prefixes_raise(routes):
    with pytest.raises(ValueError, match="Filesystem route"):
        merge_routes({}, routes)


def test_extra_route_cannot_overlap_an_own_route(data):
    with pytest.raises(ValueError, match="overlaps '/docs/'"):
        merge_routes({"/docs/": disk(data)}, {"/docs/a/": disk(data)})


def test_reserved_routes_match_deepagents():
    """deepagents exposes no constants for its artifact paths (0.7.23); this catches drift."""
    middleware = FilesystemMiddleware(backend=CompositeBackend(default=StateBackend(), routes={}))
    paths = (middleware._large_tool_results_prefix, middleware._conversation_history_prefix, middleware._blobs_prefix)
    assert {f"{p}/" for p in paths} <= set(RESERVED_ROUTES)


# Permission rules


def test_route_rules():
    rules = route_permissions(["/data/"])
    assert _check_fs_permission(rules, "write", "/data/a") == "deny"  # private API
    assert _check_fs_permission(rules, "write", "/data/sub/a.md") == "deny"
    assert _check_fs_permission(rules, "read", "/data/a") == "allow"
    assert _check_fs_permission(rules, "write", "/notes.txt") == "allow"
    assert route_permissions([]) is None


def test_route_denials_come_first():
    allow_all = [FilesystemPermission(operations=["write"], paths=["/**"], mode="allow")]
    rules = merge_permissions(route_permissions(["/data/"]), allow_all)
    assert _check_fs_permission(rules, "write", "/data/x") == "deny"
    assert _check_fs_permission(rules, "write", "/notes.txt") == "allow"
    assert merge_permissions(None, None) is None and merge_permissions([], None) is None


# Through build_graph: the main agent and declarative subagents

READER = {"name": "reader", "description": "Reads files.", "system_prompt": "Read files.", "permissions": []}


def replies(result) -> dict[str, Any]:
    return {m.tool_call_id: m.content for m in result["messages"] if isinstance(m, ToolMessage)}


def run(monkeypatch, *script, routes, profile="bare", subagents=(), tools=(), context=None):
    graph = build(
        monkeypatch,
        scripted(*script, AIMessage("done")),
        profile=profile,
        extensions=Extensions(backend_routes=routes, subagents=list(subagents), tools=list(tools)),
    )
    return graph.invoke({"messages": [("user", "go")]}, CONFIG, context=context)


@pytest.fixture
def created(monkeypatch):
    """The parts build_graph hands the profile's graph_factory, by field name."""
    seen: dict = {}
    real = graph.build_parts

    def spy(*args, **kwargs):
        parts = real(*args, **kwargs)
        seen.update({f.name: getattr(parts, f.name) for f in fields(parts)})
        return parts

    monkeypatch.setattr(graph, "build_parts", spy)
    return seen


def test_main_agent_reads_plugin_route(monkeypatch, data, created):
    result = run(
        monkeypatch,
        call("ls", 0, path="/data/"),
        call("read_file", 1, file_path="/data/notes.md"),
        call("grep", 2, pattern="needle", path="/data/"),
        routes={"/data/": disk(data)},
    )
    out = replies(result)
    assert "/data/notes.md" in out["c0"] and "needle" in out["c1"] and "/data/notes.md" in out["c2"]
    # The chat profile has no skills, yet the plugin route gets a CompositeBackend.
    assert isinstance(created["backend"], CompositeBackend) and set(created["backend"].routes) == {"/data/"}
    assert _check_fs_permission(created["permissions"], "write", "/data/x") == "deny"


def test_chat_without_routes_keeps_deepagents_defaults(monkeypatch, created):
    build(monkeypatch, profile="bare")
    assert (created["backend"], created["permissions"]) == (None, None)


def test_writes_to_plugin_route_are_refused(monkeypatch, data):
    before = snapshot(data)
    result = run(
        monkeypatch,
        call("write_file", 0, file_path="/data/x.md", content="x"),
        call("edit_file", 1, file_path="/data/notes.md", old_string="needle", new_string="pin"),
        call("delete", 2, file_path="/data/notes.md"),
        routes={"/data/": disk(data)},
    )
    for denied in replies(result).values():
        assert "permission denied" in denied.lower(), denied
    assert snapshot(data) == before


def test_subagent_with_own_permissions_cannot_write(monkeypatch, data):
    before = snapshot(data)
    result = run(
        monkeypatch,
        call("task", 0, description="read the notes", subagent_type="reader"),
        call("read_file", 1, file_path="/data/notes.md"),
        call("write_file", 2, file_path="/data/x.md", content="x"),
        call("edit_file", 3, file_path="/data/notes.md", old_string="needle", new_string="pin"),
        AIMessage("read it"),  # the subagent's answer
        routes={"/data/": disk(data)},
        subagents=[READER],
    )
    assert "read it" in replies(result)["c0"]
    # The subagent's own tool messages stay in its graph; the files tell what happened.
    assert snapshot(data) == before


def test_subagent_tool_results(monkeypatch, data):
    """The subagent's tool messages, seen by the model on its next call."""
    model = scripted(
        call("task", 0, description="read the notes", subagent_type="reader"),
        call("read_file", 1, file_path="/data/notes.md"),
        call("write_file", 2, file_path="/data/x.md", content="x"),
        call("edit_file", 3, file_path="/data/notes.md", old_string="needle", new_string="pin"),
        call("grep", 4, pattern="needle", path="/data/"),
        AIMessage("read it"),
        AIMessage("done"),
    )
    extensions = Extensions(backend_routes={"/data/": disk(data)}, subagents=[READER])
    graph = build(monkeypatch, model, profile="bare", extensions=extensions)
    graph.invoke({"messages": [("user", "go")]}, CONFIG)
    seen = {m.tool_call_id: m.content for m in model.seen[-2] if isinstance(m, ToolMessage)}  # subagent's last call
    assert "needle" in seen["c1"] and "/data/notes.md" in seen["c4"]
    for refused_id in ("c2", "c3"):
        assert "read-only" in seen[refused_id].lower(), seen[refused_id]  # no deny rule: the route refuses
    assert not (data / "x.md").exists()


def test_profile_with_skills_keeps_skills_route(monkeypatch, data, created):
    result = run(
        monkeypatch,
        call("read_file", 0, file_path="/skills/meeting-times/SKILL.md"),
        call("read_file", 1, file_path="/data/notes.md"),
        routes={"/data/": disk(data)},
        profile="default",
    )
    out = replies(result)
    assert "Meeting times" in out["c0"] and "needle" in out["c1"]
    assert set(created["backend"].routes) == {"/skills/", "/data/"}


def test_route_denial_beats_a_profile_allow_rule(monkeypatch, data, use_profile):
    class AllowAll(graph.Profile):
        permissions = [FilesystemPermission(operations=["write"], paths=["/**"], mode="allow")]

    use_profile(AllowAll("p"))
    result = run(
        monkeypatch,
        call("write_file", 0, file_path="/data/x.md", content="x"),
        routes={"/data/": disk(data)},
        profile="default",
    )
    assert "permission denied" in replies(result)["c0"].lower()
    assert not (data / "x.md").exists()


@pytest.mark.parametrize("profile", ["default", "bare"])
@pytest.mark.parametrize("prefix", ["/skills/", "/skills/x/", "/large_tool_results/", "data/", "/"])
def test_route_conflicts_raise(monkeypatch, data, profile, prefix):
    with pytest.raises(ValueError, match="Filesystem route"):
        build(monkeypatch, profile=profile, extensions=Extensions(backend_routes={prefix: disk(data)}))


def test_route_conflicts_raise_for_nested_routes(monkeypatch, data):
    with pytest.raises(ValueError, match="overlaps '/data/'"):
        routes = {"/data/": disk(data), "/data/sub/": disk(data)}
        build(monkeypatch, profile="bare", extensions=Extensions(backend_routes=routes))


# Per-caller factories


@pytest.fixture
def roots(tmp_path):
    made = {}
    for user in ("ada", "bob"):
        made[user] = tmp_path / user
        made[user].mkdir()
        (made[user] / f"{user[0]}.md").write_text(f"{user}'s needle\n")
    return made


def per_caller(roots):
    def factory(runtime):
        if runtime is None:
            return None
        return disk(roots[runtime.context.caller.user])

    return factory


def as_user(user: str) -> RunContext:
    return RunContext(Caller(user, f"user:{user}"), "t")


def test_factory_route_resolves_per_caller(monkeypatch, roots):
    routes = {"/data/": per_caller(roots)}
    script = (
        call("ls", 0, path="/data/"),
        call("grep", 1, pattern="needle", path="/"),
        call("glob", 2, pattern="**/*.md"),
        call("grep", 3, pattern="needle"),
    )
    for user, own, other in (("ada", "a.md", "b.md"), ("bob", "b.md", "a.md")):
        out = replies(run(monkeypatch, *script, routes=routes, context=as_user(user)))
        for reply in out.values():
            assert f"/data/{own}" in reply and other not in reply, (user, reply)


def test_factory_sees_the_caller_inside_a_subagent(monkeypatch, roots):
    model = scripted(
        call("task", 0, description="list", subagent_type="reader"),
        call("ls", 1, path="/data/"),
        AIMessage("listed"),
        AIMessage("done"),
    )
    graph = build(
        monkeypatch,
        model,
        profile="bare",
        extensions=Extensions(backend_routes={"/data/": per_caller(roots)}, subagents=[READER]),
    )
    graph.invoke({"messages": [("user", "go")]}, CONFIG, context=as_user("bob"))
    seen = {m.tool_call_id: m.content for m in model.seen[-2] if isinstance(m, ToolMessage)}
    assert "/data/b.md" in seen["c1"] and "a.md" not in seen["c1"]


async def test_factory_resolves_the_caller_in_an_async_run(monkeypatch, roots):
    model = scripted(call("read_file", 0, file_path="/data/a.md"), call("ls", 1, path="/data/"), AIMessage("done"))
    extensions = Extensions(backend_routes={"/data/": per_caller(roots)})
    graph = build(monkeypatch, model, profile="bare", extensions=extensions)
    result = await graph.ainvoke({"messages": [("user", "go")]}, CONFIG, context=as_user("ada"))
    out = replies(result)
    assert "ada's needle" in out["c0"] and "/data/a.md" in out["c1"]


def test_failing_factory_keeps_plain_grep_working(monkeypatch):
    def deny(_runtime):
        raise PermissionError("no access")

    result = run(
        monkeypatch,
        call("write_file", 0, file_path="/notes.txt", content="a needle"),
        call("grep", 1, pattern="needle"),
        call("ls", 2, path="/data/"),
        routes={"/data/": deny},
        context=as_user("ada"),
    )
    out = replies(result)
    assert "/notes.txt" in out["c1"]
    assert "error" not in out["c2"].lower()


# deepagents' own artifact writes still land with a route mounted


def test_large_tool_result_is_still_evicted(monkeypatch, data):
    @tool
    def dump() -> str:
        """Return a lot of text."""
        return "needle " * 60_000

    result = run(monkeypatch, call("dump", 0), routes={"/data/": disk(data)}, tools=[dump])
    assert "/large_tool_results/" in replies(result)["c0"]
    assert any(path.startswith("/large_tool_results/") for path in result["files"])
