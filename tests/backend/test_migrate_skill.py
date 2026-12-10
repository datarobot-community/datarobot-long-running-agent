"""The migrate-from-agent-application skill (.agents/skills/), offline: its keep-path graph.py with a paste."""

from pathlib import Path

import pytest
from langchain.agents.middleware import AgentMiddleware

from backend.extensions import Extensions
from backend.graph import get_profile
from tests.backend.test_loader import ECHO_TOOL, build, make_fixtures

REPO = Path(__file__).parents[2]
SKILL_DIR = REPO / ".agents/skills/migrate-from-agent-application"
MARKER = "# The agent's code, pasted from agent/agent/myagent.py.\n"
# A v1 graph as the keep path's steps 2-3 leave it: two create_agent nodes, each given the adapter's middleware.
PASTE = """
from langchain.agents import create_agent
from langgraph.graph import END, START, MessagesState, StateGraph


def pasted_graph_factory(llm, tools, verbose=False, middleware=()):
    builder = StateGraph(MessagesState)
    builder.add_node("first", create_agent(llm, tools=tools, middleware=middleware, name="first"))
    builder.add_node("second", create_agent(llm, tools=tools, middleware=middleware, name="second"))
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    return builder
"""


def template_pieces() -> dict[str, str]:
    """The template's pieces, which the migration keeps in agent/; a migrated agent may replace one, which skips the
    test."""
    paths = {
        rel: REPO / "agent" / rel
        for rel in ("tools/get_current_time.py", "tools/send_message.py", "skills/meeting-times/SKILL.md")
    }
    if missing := [rel for rel, path in paths.items() if not path.is_file()]:
        pytest.skip(f"agent/ no longer has the template's {missing}")
    return {rel: path.read_text() for rel, path in paths.items()}


class Probe(AgentMiddleware):
    def before_agent(self, state, runtime):
        return None


def test_keep_path_builds_the_pasted_graph(tmp_path, monkeypatch):
    """graph.py with the paste, next to the template's pieces, builds the pasted graph's nodes, and the adapter hands
    this repo's middleware and ungated tools to the pasted agents."""
    template = (SKILL_DIR / "templates/graph.py").read_text()
    assert template.count(MARKER) == 1
    files = {"graph.py": template.replace(MARKER, MARKER + PASTE), **template_pieces()}
    name = make_fixtures(tmp_path, monkeypatch, files)
    graph = build(monkeypatch, profile=name, extensions=Extensions(middleware=[Probe()]))
    profile = get_profile(name)
    tools = sorted(t.name for t in profile.tools)
    subagents = sorted(s["name"] for s in profile.subagents)
    nodes = sorted(n for n in graph.nodes if not n.startswith("__"))
    assert profile.skills_dir is not None
    skills = sorted(s.parent.name for s in profile.skills_dir.glob("*/SKILL.md"))
    assert tools == ["get_current_time", "send_message"] and subagents == [] and skills == ["meeting-times"]
    assert nodes == ["first", "second"]
    for node in nodes:
        assert "Probe.before_agent" in graph.nodes[node].bound.nodes
    assert graph.config["recursion_limit"] == 150

    # The kept graph applies no approval gates, so a tool gated in INTERRUPT_ON (True or a config, send_message's)
    # stays out of it.
    files["tools/echo.py"] = ECHO_TOOL
    files["tools/gated.py"] = ECHO_TOOL.replace("echo", "gated") + 'INTERRUPT_ON = {"gated": True}\n'
    files["tools/configured.py"] = ECHO_TOOL.replace("echo", "configured") + 'INTERRUPT_ON = {"configured": {}}\n'
    files["tools/ungated.py"] = ECHO_TOOL.replace("echo", "ungated") + 'INTERRUPT_ON = {"ungated": False}\n'
    graph = build(monkeypatch, profile=make_fixtures(tmp_path, monkeypatch, files))
    for node in nodes:
        tools = set(graph.nodes[node].bound.nodes["tools"].bound.tools_by_name)
        assert tools == {"echo", "ungated", "get_current_time"}
