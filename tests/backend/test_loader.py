"""The agent fixtures layout: one file per tool, skill and subagent, loaded by backend.loader."""

from __future__ import annotations

import ast
import copy
import re
import textwrap
import uuid
from pathlib import Path
from typing import Any

import pytest
from deepagents.middleware.filesystem import _check_fs_permission
from deepagents.middleware.skills import SkillsMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from backend import graph
from backend.extensions import Extensions
from backend.loader import (
    BUILTIN_TOOL_NAMES,
    Profile,
    apply_main_approvals,
    load_profile,
    main_agent_tools,
    merge_subagents,
    merge_tools,
    resolve_subagent_tools,
)
from backend.platform.checkpointer import MemoryCheckpointStore
from backend.platform.memory import MemoryContext
from tests.conftest import fake_settings
from tests.fakes.doc_store import DictDocStore

APP_DIR = Path(graph.__file__).parent
AGENT_DIR = APP_DIR.parent / "agent"
SKILL = "---\nname: {name}\ndescription: {name} skill for tests.\n---\n\n# {name}\n"
ECHO_TOOL = """
from langchain_core.tools import tool

@tool
def echo(text: str) -> str:
    \"\"\"Echo the text back.\"\"\"
    return text
"""


def make_fixtures(tmp_path: Path, monkeypatch, files: dict[str, str]) -> str:
    """Write a uniquely named fixtures package under tmp_path and put it on sys.path."""
    name = f"fx_{uuid.uuid4().hex[:8]}"
    base = {"__init__.py": "", "prompt.md": "Test prompt.\n", "tools/__init__.py": "", "subagents/__init__.py": ""}
    for rel, text in {**base, **files}.items():
        path = tmp_path / name / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))
    monkeypatch.syspath_prepend(str(tmp_path))
    return name


class ScriptedModel(GenericFakeChatModel):
    """Replies with scripted AIMessages (tool calls included) and records what it was sent."""

    seen: list[Any] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def scripted(*replies: AIMessage) -> ScriptedModel:
    return ScriptedModel(messages=iter(replies))


def call(name: str, i: int = 0, **args) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}])


@pytest.fixture
def use_profile(monkeypatch):
    """Point AGENT_PROFILE=default at a given profile (and back afterwards)."""

    def use(profile):
        graph.get_profile.cache_clear()
        monkeypatch.setitem(graph.PROFILES, "default", lambda: profile)

    yield use
    graph.get_profile.cache_clear()


def build(monkeypatch, model=None, profile="default", extensions=None, checkpointer=None):
    if model is not None:
        monkeypatch.setattr(graph, "build_model", lambda settings: model)
    settings = fake_settings(agent_profile=profile)
    return graph.build_graph(settings, checkpointer or InMemorySaver(), extensions or Extensions(), DictDocStore())


def tool_names(graph) -> set[str]:
    return set(graph.nodes["tools"].bound.tools_by_name)


CONFIG = {"configurable": {"thread_id": "t"}}


# One-file tool


def test_one_tool_file_is_discovered(tmp_path, monkeypatch, use_profile):
    profile = load_profile(make_fixtures(tmp_path, monkeypatch, {"tools/echo.py": ECHO_TOOL}))
    assert [t.name for t in profile.tools] == ["echo"]
    assert profile.instructions == "Test prompt."
    use_profile(profile)
    assert "echo" in tool_names(build(monkeypatch))


def test_only_exported_tools_are_collected(tmp_path, monkeypatch):
    pkg = make_fixtures(
        tmp_path,
        monkeypatch,
        {
            "tools/echo.py": ECHO_TOOL,
            # Re-exporting the same object is fine; __all__ hides an imported helper tool.
            "tools/uses_echo.py": "from .echo import echo\n" + ECHO_TOOL.replace("echo", "shout"),
            "tools/hidden.py": "from .echo import echo as helper\n__all__ = []\n",
            "tools/_shared.py": ECHO_TOOL.replace("echo", "private"),
        },
    )
    assert sorted(t.name for t in load_profile(pkg).tools) == ["echo", "shout"]


def test_two_tools_with_one_name_raise(tmp_path, monkeypatch):
    pkg = make_fixtures(tmp_path, monkeypatch, {"tools/a.py": ECHO_TOOL, "tools/b.py": ECHO_TOOL})
    with pytest.raises(ValueError, match=r"'echo' is defined in tools/a.py and tools/b.py"):
        load_profile(pkg)


def test_interrupt_on_lives_with_the_tool(tmp_path, monkeypatch):
    gate = 'INTERRUPT_ON = {"echo": {"allowed_decisions": ["approve"]}}\n'
    pkg = make_fixtures(tmp_path, monkeypatch, {"tools/echo.py": ECHO_TOOL + gate})
    assert load_profile(pkg).interrupt_on == {"echo": {"allowed_decisions": ["approve"]}}

    # A module may only gate the tools it exports itself.
    other = 'INTERRUPT_ON = {"echo": True}\n' + ECHO_TOOL.replace("echo", "other")
    pkg = make_fixtures(tmp_path, monkeypatch, {"tools/echo.py": ECHO_TOOL, "tools/other.py": other})
    with pytest.raises(ValueError, match=r"tools/other.py names tools it doesn't export: \['echo'\]"):
        load_profile(pkg)


def test_empty_all_exports_nothing_and_imports_are_not_gated(tmp_path, monkeypatch):
    gate = 'INTERRUPT_ON = {"echo": True}\n'
    # __all__ = [] means no tools, even with an imported one in the namespace.
    pkg = make_fixtures(
        tmp_path,
        monkeypatch,
        {
            "tools/echo.py": ECHO_TOOL,
            "tools/hidden.py": "from .echo import echo\n__all__ = []\n",
        },
    )
    profile = load_profile(pkg)
    assert [t.name for t in profile.tools] == ["echo"] and profile.interrupt_on is None
    for importer in ("from .echo import echo\n__all__ = []\n", "from .echo import echo\n"):
        pkg = make_fixtures(tmp_path, monkeypatch, {"tools/echo.py": ECHO_TOOL, "tools/gate.py": importer + gate})
        with pytest.raises(ValueError, match=r"tools/gate.py names tools it doesn't export: \['echo'\]"):
            load_profile(pkg)


def _tool(name: str):
    from langchain_core.tools import StructuredTool

    return StructuredTool.from_function(lambda text: text, name=name, description=f"{name} tool.")


def test_tool_names_must_be_unique_across_agent_plugins_and_builtins(tmp_path, monkeypatch, use_profile):
    echo = _tool("echo")
    assert [t.name for t in merge_tools([echo], [_tool("shout")])] == ["echo", "shout"]
    with pytest.raises(ValueError, match="'echo' is defined twice"):
        merge_tools([echo], [_tool("echo")])
    with pytest.raises(ValueError, match="'echo' is defined twice"):
        merge_tools([], [echo, _tool("echo")])
    for name in ("write_file", "task", "execute", "read_file"):
        with pytest.raises(ValueError, match=f"'{name}' from a plugin clashes with a deepagents built-in"):
            merge_tools([], [_tool(name)])
    pkg = make_fixtures(tmp_path, monkeypatch, {"tools/w.py": ECHO_TOOL.replace("echo", "write_file")})
    use_profile(load_profile(pkg))
    with pytest.raises(ValueError, match="'write_file' from the agent clashes"):
        build(monkeypatch)
    use_profile(Profile("p", [echo]))
    with pytest.raises(ValueError, match="'echo' is defined twice"):
        build(monkeypatch, extensions=Extensions(tools=[_tool("echo")]))


def test_builtin_tool_names_cover_deepagents():
    from deepagents.middleware.filesystem import _ALL_FS_TOOL_NAMES  # private: guards an upgrade

    assert _ALL_FS_TOOL_NAMES <= BUILTIN_TOOL_NAMES
    assert CHAT_TOOLS <= BUILTIN_TOOL_NAMES


# The default profile


def test_default_profile():
    """agent/'s tools and skills, the template's among them (an agent added to agent/ keeps them)."""
    profile = graph.get_profile("default")
    assert {"get_current_time", "send_message"} <= {t.name for t in profile.tools}
    assert "send_message" in (profile.interrupt_on or {})
    assert profile.skills_dir == AGENT_DIR / "skills"


def test_send_message_pauses_for_approval(monkeypatch):
    model = scripted(call("send_message", to="a@b.c", body="hi"), AIMessage("done"))
    graph = build(monkeypatch, model)
    result = graph.invoke({"messages": [("user", "send hi to a@b.c")]}, CONFIG)
    assert result["__interrupt__"][0].value["action_requests"][0]["name"] == "send_message"
    assert not any(isinstance(m, ToolMessage) for m in result["messages"])  # not run yet


def test_profiles_load_lazily(monkeypatch):
    graph.get_profile.cache_clear()
    monkeypatch.setitem(graph.PROFILES, "default", lambda: 1 / 0)  # a broken fixtures dir
    try:
        assert graph.get_profile("bare").tools == []
        with pytest.raises(ZeroDivisionError):
            graph.get_profile("default")
    finally:
        graph.get_profile.cache_clear()


# One-file skill


def test_one_skill_file_is_listed(tmp_path, monkeypatch):
    profile = load_profile(make_fixtures(tmp_path, monkeypatch, {"skills/hello/SKILL.md": SKILL.format(name="hello")}))
    update = SkillsMiddleware(backend=profile.backend, sources=profile.skills).before_agent({"messages": []}, None, {})
    assert update is not None
    assert [s["name"] for s in update["skills_metadata"]] == ["hello"]
    # No skills directory: deepagents' defaults (no skills middleware, StateBackend, no rules).
    bare = load_profile(make_fixtures(tmp_path, monkeypatch, {}))
    assert (bare.skills, bare.backend, bare.permissions) == (None, None, None)


def test_default_profile_lists_the_example_skill(monkeypatch):
    model = scripted(AIMessage("hello"))
    graph = build(monkeypatch, model)
    assert "SkillsMiddleware.before_agent" in graph.nodes
    assert "SkillsMiddleware.before_model" not in graph.nodes  # UnpinnedSkillsMiddleware
    result = graph.invoke({"messages": [("user", "hi")]}, CONFIG)
    skills = result.get("skills_metadata") or graph.get_state(CONFIG).values["skills_metadata"]
    assert "meeting-times" in [s["name"] for s in skills]
    assert "meeting-times" in model.seen[0][0].text  # the system prompt lists it


# Skills are read-only; the scratch filesystem stays in state


def test_skill_write_rule():
    rules = graph.get_profile("default").permissions
    assert _check_fs_permission(rules, "write", "/skills/meeting-times/SKILL.md") == "deny"  # private API
    assert _check_fs_permission(rules, "write", "/skills/new.md") == "deny"
    assert _check_fs_permission(rules, "read", "/skills/meeting-times/SKILL.md") == "allow"
    assert _check_fs_permission(rules, "write", "/notes.txt") == "allow"


def test_agent_cannot_write_skills(monkeypatch):
    skill = AGENT_DIR / "skills" / "meeting-times" / "SKILL.md"
    before = skill.read_text()
    # One call per turn: deepagents rejects parallel mutations of one path.
    model = scripted(
        call("write_file", 0, file_path="/skills/meeting-times/SKILL.md", content="x"),
        call("write_file", 1, file_path="/skills/new.md", content="x"),
        call("edit_file", 2, file_path="/skills/meeting-times/SKILL.md", old_string="Meeting", new_string="X"),
        call("read_file", 3, file_path="/skills/meeting-times/SKILL.md"),
        call("write_file", 4, file_path="/notes.txt", content="scratch"),
        AIMessage("done"),
    )
    result = build(monkeypatch, model).invoke({"messages": [("user", "go")]}, CONFIG)
    replies = {m.tool_call_id: m.content for m in result["messages"] if isinstance(m, ToolMessage)}
    for denied in ("c0", "c1", "c2"):
        assert "permission denied" in replies[denied].lower(), replies[denied]
    assert "Meeting times" in replies["c3"]
    assert skill.read_text() == before
    assert not (skill.parents[1] / "new.md").exists()
    assert "/notes.txt" in result["files"]  # the default backend is still StateBackend


def test_skills_stay_read_only_without_permission_rules(monkeypatch, use_profile):
    """A subagent spec with its own ``permissions`` replaces the parent's rules; the
    skills backend itself must still refuse writes."""
    default = graph.get_profile("default")

    class NoRules(Profile):
        permissions = None

    profile = NoRules(default.instructions, default.tools, default.interrupt_on, default.subagents, default.skills_dir)
    assert profile.skills_dir is not None
    skill = profile.skills_dir / "meeting-times" / "SKILL.md"
    before = skill.read_text()
    assert profile.backend is not None
    disk = profile.backend.routes["/skills/"]
    assert disk.write("/meeting-times/SKILL.md", "x").error
    assert disk.edit("/meeting-times/SKILL.md", "Meeting", "X").error
    assert disk.delete("/meeting-times/SKILL.md").error
    assert disk.upload_files([("/new.md", b"x")])[0].error == "permission_denied"

    use_profile(profile)
    model = scripted(
        call("write_file", 0, file_path="/skills/meeting-times/SKILL.md", content="x"),
        call("edit_file", 1, file_path="/skills/meeting-times/SKILL.md", old_string="Meeting", new_string="X"),
        call("write_file", 2, file_path="/skills/new.md", content="x"),
        AIMessage("done"),
    )
    result = build(monkeypatch, model).invoke({"messages": [("user", "go")]}, CONFIG)
    replies = {m.tool_call_id: m.content for m in result["messages"] if isinstance(m, ToolMessage)}
    for refused in ("c0", "c1", "c2"):
        assert "read-only" in replies[refused].lower(), replies[refused]
    assert skill.read_text() == before
    assert not (skill.parents[1] / "new.md").exists()


# Subagents


def test_subagent_file_is_collected_and_merged(tmp_path, monkeypatch, use_profile):
    spec = 'SUBAGENT = {"name": "helper", "description": "Helps.", "system_prompt": "Help."}\n'
    profile = load_profile(make_fixtures(tmp_path, monkeypatch, {"subagents/helper.py": spec}))
    assert [s["name"] for s in profile.subagents] == ["helper"]

    plugin = {"name": "planner", "description": "Plans.", "system_prompt": "Plan."}
    assert [s["name"] for s in merge_subagents(profile.subagents, [plugin])] == ["helper", "planner"]
    with pytest.raises(ValueError, match="'helper' is defined in the agent's subagents/ and by a plugin"):
        merge_subagents(profile.subagents, [{**plugin, "name": "helper"}])

    use_profile(profile)
    graph = build(monkeypatch, extensions=Extensions(subagents=[plugin]))
    assert "task" in tool_names(graph)
    description = graph.nodes["tools"].bound.tools_by_name["task"].description
    assert "helper" in description and "planner" in description


def test_duplicate_subagent_files_raise(tmp_path, monkeypatch):
    spec = 'SUBAGENT = {"name": "helper", "description": "Helps.", "system_prompt": "Help."}\n'
    pkg = make_fixtures(tmp_path, monkeypatch, {"subagents/a.py": spec, "subagents/b.py": spec})
    with pytest.raises(ValueError, match="'helper' is defined in subagents/a.py and subagents/b.py"):
        load_profile(pkg)


# Subagent tools by name


@tool("clone_repo")
def clone_stub(repo: str) -> str:
    """Stand-in for a plugin's clone_repo (no plugin import)."""
    return repo


@tool
def echo_tool(text: str) -> str:
    """Echo the text back."""
    return text


@tool
def other_tool(text: str) -> str:
    """Another tool."""
    return text


AVAILABLE = [clone_stub, echo_tool, other_tool]


def spec(**extra) -> dict:
    return {"name": "explorer", "description": "Explores.", "system_prompt": "Explore.", **extra}


def test_resolve_subagent_tools_by_name():
    original = spec(tools=["clone_repo", echo_tool])
    tools_list = original["tools"]
    snapshot = copy.deepcopy(original)
    (out,) = resolve_subagent_tools([original], AVAILABLE)
    assert out is not original and out["tools"] is not tools_list
    assert len(out["tools"]) == 2 and out["tools"][0] is clone_stub and out["tools"][1] is echo_tool
    assert original == snapshot and original["tools"] is tools_list and original["tools"][0] == "clone_repo"
    assert {k: v for k, v in out.items() if k != "tools"} == {k: v for k, v in original.items() if k != "tools"}


NON_DICT_POLICIES = [None, False, True, [], "echo_tool", [("echo_tool", True)]]
NON_DICT_IDS = ["none", "false", "true", "list", "str", "pairs"]


@pytest.mark.parametrize("own", NON_DICT_POLICIES, ids=NON_DICT_IDS)
def test_whole_policy_opt_out_fails_like_none(own):
    """A non-dict whole policy (False like None, or a malformed one) with main gates fails
    with a ValueError naming the subagent and the sorted main-gated tools, not a TypeError."""
    main = {"other_tool": True, "echo_tool": True, "clone_repo": False}
    ending = (
        "a main-agent gate can't be dropped"
        if own is None or own is False
        else "interrupt_on must be a dict of tool -> True/False/InterruptOnConfig"
    )
    match = (
        rf"Subagent 'explorer' sets interrupt_on={re.escape(repr(own))}, "
        rf"but the main agent gates \['echo_tool', 'other_tool'\] for approval; {re.escape(ending)}$"
    )
    with pytest.raises(ValueError, match=match):
        apply_main_approvals([spec(interrupt_on=own)], main)


@pytest.mark.parametrize("own", [None, False], ids=["none", "false"])
@pytest.mark.parametrize("main", [None, {}, {"echo_tool": False}], ids=["main-none", "main-empty", "main-not-a-gate"])
def test_no_main_gates_accepts_none_or_false(main, own):
    """With no main gates, interrupt_on=None/False means no own gates; the spec is kept as is."""
    given = spec(tools=[echo_tool], interrupt_on=own)
    assert apply_main_approvals([given], main)[0] is given


@pytest.mark.parametrize("own", [True, [], "echo_tool", [("echo_tool", True)]], ids=["true", "list", "str", "pairs"])
def test_no_main_gates_rejects_non_dict_policy(own):
    """With no main gates, any other non-dict policy (True too) still fails at startup."""
    with pytest.raises(ValueError, match=r"Subagent 'explorer' sets interrupt_on=.*must be a dict"):
        apply_main_approvals([spec(interrupt_on=own)], None)


@pytest.mark.parametrize(
    "given",
    [
        spec(tools=[echo_tool]),
        spec(),
        spec(tools=[]),
        {"name": "c", "description": "Compiled.", "runnable": object()},
        {"name": "a", "description": "Async.", "graph_id": "g"},
        spec(mode="fork", tools=[echo_tool]),
    ],
    ids=["objects", "no-tools", "empty", "compiled", "async", "fork"],
)
def test_resolve_subagent_tools_passes_through(given):
    assert resolve_subagent_tools([given], AVAILABLE)[0] is given


def test_resolve_subagent_tools_fork_names_resolved():
    fork = spec(mode="fork", tools=["clone_repo"])
    (out,) = resolve_subagent_tools([fork], AVAILABLE)
    assert out["tools"][0] is clone_stub and out["mode"] == "fork"
    assert "middleware" not in out  # resolution adds no middleware (forks stay untraced here)


def echo_fn(text: str) -> str:
    """A plain callable tool."""
    return text


echo_fn.__name__ = "echo_tool"


@pytest.mark.parametrize(
    ("tools", "match"),
    [
        (["nope"], r"'explorer'.*'nope'.*enabled plugin.*\['clone_repo', 'echo_tool', 'other_tool'\].*MCP/JDBC"),
        (["read_file"], r"'explorer'.*'read_file'.*built-in"),
        (["task"], r"'explorer'.*'task'.*built-in"),
        (["echo_tool", echo_tool], r"'explorer'.*'echo_tool' twice"),
        (["echo_tool", "echo_tool"], r"'echo_tool' twice"),
        (["echo_tool", echo_fn], r"'echo_tool' twice"),
        ([{"type": "function", "function": {"name": "clone_repo"}}, "clone_repo"], r"'clone_repo' twice"),
    ],
)
def test_resolve_subagent_tools_errors(tools, match):
    with pytest.raises(ValueError, match=match):
        resolve_subagent_tools([spec(tools=tools)], AVAILABLE)


def test_resolve_subagent_tools_unknown_name_without_plugin():
    with pytest.raises(ValueError, match=r"'explorer'.*'clone_repo'"):
        resolve_subagent_tools([spec(tools=["clone_repo"])], [echo_tool])


def test_subagent_only_tools_leave_the_main_agent():
    specs = resolve_subagent_tools([spec(tools=["clone_repo"])], [clone_stub, echo_tool])
    assert main_agent_tools([clone_stub, echo_tool], specs, {"clone_repo"}) == [echo_tool]
    assert main_agent_tools([clone_stub, echo_tool], specs, ()) == [clone_stub, echo_tool]
    with pytest.raises(ValueError, match="no agent tool or enabled plugin provides.*'nope'"):
        main_agent_tools([clone_stub, echo_tool], specs, {"nope"})
    with pytest.raises(ValueError, match="no subagent is given.*'echo_tool'"):
        main_agent_tools([clone_stub, echo_tool], specs, {"echo_tool"})  # it would reach no one


def test_profile_subagent_unknown_tool_fails_build(monkeypatch, use_profile):
    """A profile subagent naming a tool nobody provides (its plugin isn't installed) fails
    at graph build, naming the subagent and the tool."""
    use_profile(Profile("Main.", tools=[echo_tool], subagents=[spec(tools=["clone_repo"])]))
    with pytest.raises(ValueError, match=r"Subagent 'explorer' names tool 'clone_repo'"):
        build(monkeypatch, extensions=Extensions())


# A main-agent gate is a floor for subagents

MAIN = {"echo_tool": {"allowed_decisions": ["approve", "reject"]}}


def test_main_approvals_merge_into_own_interrupt_on():
    """(a) A spec with its own interrupt_on gets the main entry for a main-gated tool it
    names; its own entry for another tool is kept."""
    (resolved,) = resolve_subagent_tools([spec(tools=["echo_tool"], interrupt_on={"other_tool": True})], AVAILABLE)
    (out,) = apply_main_approvals([resolved], MAIN)
    assert out["interrupt_on"] == {"other_tool": True, "echo_tool": MAIN["echo_tool"]}
    assert out["tools"] == [echo_tool]


def test_main_entry_wins_for_main_gated_tool(caplog):
    """An own entry for a main-gated tool that differs is replaced by the main one, with a
    warning naming the subagent and the tool."""
    with caplog.at_level("WARNING", logger="backend.loader"):
        (out,) = apply_main_approvals([spec(tools=[echo_tool], interrupt_on={"echo_tool": True})], MAIN)
    assert out["interrupt_on"] == MAIN
    assert any("'explorer'" in r.getMessage() and "'echo_tool'" in r.getMessage() for r in caplog.records)


def test_same_entry_as_main_does_not_warn(caplog):
    with caplog.at_level("WARNING", logger="backend.loader"):
        apply_main_approvals([spec(tools=[echo_tool], interrupt_on=dict(MAIN))], MAIN)
    assert not caplog.records


@pytest.mark.parametrize(
    "own",
    [{"echo_tool": False}, {"echo_tool": None}, None],
    ids=["false", "none-entry", "none-policy"],
)
def test_main_gated_tool_opt_out_fails(own):
    """(b) Opting a main-gated tool out (or dropping the whole policy) is a startup error."""
    with pytest.raises(ValueError, match=r"'explorer'.*'echo_tool'"):
        apply_main_approvals([spec(tools=["echo_tool"], interrupt_on=own)], MAIN)


def test_none_policy_error_lists_gates_sorted():
    main = {"other_tool": True, "echo_tool": True, "clone_repo": False}
    with pytest.raises(ValueError, match=r"'explorer' sets interrupt_on=None.*\['echo_tool', 'other_tool'\]"):
        apply_main_approvals([spec(interrupt_on=None)], main)


@pytest.mark.parametrize(
    "given",
    [
        spec(tools=[echo_tool]),
        spec(),
        {"name": "c", "description": "Compiled.", "runnable": object()},
        {"name": "a", "description": "Async.", "graph_id": "g", "interrupt_on": {}},
    ],
    ids=["objects", "no-tools", "compiled", "async"],
)
def test_spec_without_interrupt_on_unchanged(given):
    """(c) A spec without interrupt_on (it inherits the main policy), and compiled/async
    specs, come back as the same object."""
    assert apply_main_approvals([given], MAIN)[0] is given


@pytest.mark.parametrize("main", [None, {}, {"echo_tool": False}], ids=["none", "empty", "not-a-gate"])
def test_no_main_gates_leaves_specs_alone(main):
    given = spec(tools=[echo_tool], interrupt_on={"echo_tool": False})
    assert apply_main_approvals([given], main)[0] is given


def test_main_approvals_do_not_mutate():
    """(d) Neither the caller's spec, its interrupt_on nor the main policy is mutated."""
    original = spec(tools=[echo_tool], interrupt_on={"other_tool": True})
    own = original["interrupt_on"]
    main = copy.deepcopy(MAIN)
    snapshot = copy.deepcopy(original)
    (out,) = apply_main_approvals([original], main)
    assert out is not original and out["interrupt_on"] is not own
    assert original == snapshot and original["interrupt_on"] is own and own == {"other_tool": True}
    assert main == MAIN


def test_gated_tool_given_as_object():
    """(e) A main-gated tool given as an object (not a name) is covered too."""
    (out,) = apply_main_approvals([spec(tools=[echo_tool], interrupt_on={})], MAIN)
    assert out["interrupt_on"] == MAIN


def test_fork_and_explicit_general_purpose_get_the_floor():
    fork = spec(mode="fork", interrupt_on={})
    gp = {**spec(interrupt_on={"other_tool": True}), "name": "general-purpose"}
    out_fork, out_gp = apply_main_approvals([fork, gp], MAIN)
    assert out_fork["interrupt_on"] == MAIN and out_fork["mode"] == "fork"
    assert out_gp["interrupt_on"] == {"other_tool": True, **MAIN}


@pytest.mark.parametrize(
    ("own", "message"),
    [
        ({"echo_tool": False}, r"Subagent 'explorer' sets interrupt_on\['echo_tool'\]=False"),
        (False, r"Subagent 'explorer' sets interrupt_on=False, but the main agent gates \['echo_tool'\]"),
    ],
    ids=["tool-false", "policy-false"],
)
@pytest.mark.parametrize("source", ["profile", "plugin"])
def test_subagent_opt_out_of_main_gate_fails_build(monkeypatch, use_profile, source, own, message):
    """A profile or plugin subagent that opts out of a profile gate (one tool, or the whole
    policy with interrupt_on=False) fails at graph build."""
    sub = spec(tools=["echo_tool"], interrupt_on=own)
    if source == "profile":
        use_profile(Profile("Main.", tools=[echo_tool], interrupt_on=dict(MAIN), subagents=[sub]))
        extensions = Extensions()
    else:
        use_profile(Profile("Main.", tools=[echo_tool], interrupt_on=dict(MAIN)))
        extensions = Extensions(subagents=[sub])
    with pytest.raises(ValueError, match=message):
        build(monkeypatch, extensions=extensions)


# Other profiles are unchanged

# list(graph.nodes) and the tool set for a profile with no app tools (the test-only "bare"
# profile, tests/conftest.py), recorded on main (f3e7c0c) when it was the "chat" profile, plus
# the after_agent node deepagents 0.7.49 adds.
CHAT_NODES = [
    "__start__",
    "model",
    "tools",
    "_ParentNotifierMiddleware.after_agent",
    "PatchToolCallsMiddleware.before_agent",
]
CHAT_TOOLS = {"delete", "edit_file", "execute", "glob", "grep", "ls", "read_file", "task", "write_file"}


def test_bare_profile_is_unchanged(monkeypatch):
    graph = build(monkeypatch, profile="bare")
    assert list(graph.nodes) == CHAT_NODES
    assert tool_names(graph) == CHAT_TOOLS


def test_travel_builds(monkeypatch):
    graph = build(monkeypatch, profile="travel")
    assert {"get_weather", "search_flights", "book_flight"} <= tool_names(graph)
    assert "SkillsMiddleware.before_agent" not in graph.nodes


def test_travel_profile_is_the_examples_package():
    """examples/travel/ in the agent/ layout: three tools, every booking gated."""
    profile = load_profile("examples.travel")
    assert sorted(t.name for t in profile.tools) == ["book_flight", "get_weather", "search_flights"]
    assert profile.interrupt_on == {
        "book_flight": {"allowed_decisions": ["approve", "reject"], "description": "Book this flight?"}
    }
    assert profile.instructions.startswith("You are a concise travel assistant.")
    assert (profile.skills_dir, profile.subagents) == (None, [])


def test_profile_by_package_path(monkeypatch):
    """Any importable package is a profile, with no entry in PROFILES."""
    assert [t.name for t in graph.get_profile("examples.travel").tools] == [
        t.name for t in graph.get_profile("travel").tools
    ]
    built = build(monkeypatch, profile="examples.travel")
    assert {"get_weather", "search_flights", "book_flight"} <= tool_names(built)


@pytest.mark.parametrize("name", ["nope", "examples.nope", "nope.travel", "examples.travel.tools.weather", "", "a..b"])
def test_unknown_profile_names_the_value(name):
    with pytest.raises(ValueError, match=f"AGENT_PROFILE={name!r} is neither"):
        graph.get_profile(name)


# Mechanics stay apart from the app


@pytest.mark.parametrize("module", ["loader.py", "server/interrupts.py"])
def test_mechanics_module_imports_nothing_from_backend(module):
    tree = ast.parse((APP_DIR / module).read_text())
    imports = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom | ast.Import)]
    assert not [n.module for n in imports if isinstance(n, ast.ImportFrom) and n.level]  # no relative imports
    names = [n.module or "" for n in imports if isinstance(n, ast.ImportFrom)]
    names += [a.name for n in imports if isinstance(n, ast.Import) for a in n.names]
    assert not [n for n in names if n == "backend" or n.startswith("backend.")]


def test_fixtures_dir_imports_no_plugin():
    # PLUGINS names the plugins (see test_plugin_host.py); no module of the agent imports one.
    for path in AGENT_DIR.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert "plugins" not in (node.module or "").split("."), path
            elif isinstance(node, ast.Import):
                assert not any("plugins" in a.name.split(".") for a in node.names), path


# Memory Service cost of the skills middleware


async def test_memory_calls_per_turn(fake, monkeypatch):
    """One turn of the default profile (get_current_time, then an answer), counted."""
    memory = MemoryContext(fake_settings(memory_call_counts=True), transport=fake.transport)
    await memory.space()
    saver = MemoryCheckpointStore(memory)
    model = scripted(call("get_current_time"), AIMessage("It is noon."))
    graph = build(monkeypatch, model, checkpointer=saver)
    assert memory.calls is not None
    memory.calls.clear()
    with saver.run_scope():
        await graph.ainvoke({"messages": [("user", "time?")]}, CONFIG)
    snapshot = memory.calls.snapshot()
    # 17 on main before skills (2026-10-17). The skills before_agent node and deepagents'
    # after_agent node (0.7.49) are one more super-step each, so one more checkpoint each:
    # +2 appends per run, not per model call.
    assert snapshot["total"] == 21
    await memory.aclose()
