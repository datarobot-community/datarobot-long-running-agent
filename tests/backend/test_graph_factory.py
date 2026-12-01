"""The graph contract (``core.graph``): a profile's ``graph.py`` ``graph_factory(parts)`` builds
the graph, and the host checks it at startup (``backend.graph.check_graph``).

- the template's factory (``agent/graph.py``) and the default for a profile without ``graph.py``
  (``graph.deep_agent``) make the same ``create_deep_agent`` call, so behaviour is unchanged;
- a custom graph compiled with ``parts.checkpointer`` passes and runs through the runner;
- anything else fails in ``build_services``, before the server listens.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from ag_ui.core import EventType
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph

import agent.graph
from backend import graph
from backend.extensions import Extensions
from backend.loader import Profile, load_profile
from backend.server.factory import build_services
from backend.server.run_version import graph_version
from tests.backend.test_loader import make_fixtures
from tests.conftest import fake_settings
from tests.fakes.doc_store import DictDocStore
from tests.fakes.gateway import FakeGateway
from tests.fakes.genai import ScriptedChatModel, answer, collect, custom_graph, make_runner, run_input, tool_call
from tests.fakes.runner_rig import install


@tool
def get_current_time(timezone: str = "UTC") -> str:
    """The current time in a timezone."""
    return f"12:00 in {timezone}"


@pytest.fixture
def use_factory(monkeypatch):
    """Register a profile with the given graph_factory and return its AGENT_PROFILE name."""

    def use(factory, tools=()) -> str:
        name = f"gf-{uuid.uuid4().hex[:8]}"
        monkeypatch.setitem(graph.PROFILES, name, lambda: Profile("You help.", list(tools), graph_factory=factory))
        return name

    yield use
    graph.get_profile.cache_clear()


def spy(monkeypatch, module) -> dict[str, Any]:
    """Record the keyword arguments ``module`` hands ``create_deep_agent``."""
    seen: dict[str, Any] = {}
    real = module.create_deep_agent
    monkeypatch.setattr(module, "create_deep_agent", lambda **kw: seen.update(kw) or real(**kw))
    return seen


# The template (agent/graph.py). Other tests build agent/ through graph.deep_agent (see
# tests/conftest.py), so these are the only ones that depend on agent/graph.py: delete or adapt
# them when you replace it with your own graph.


def test_template_factory_and_default_make_the_same_call(monkeypatch):
    """agent/graph.py and graph.deep_agent can't drift: same create_deep_agent arguments."""
    monkeypatch.setattr(graph, "build_model", lambda _settings: ScriptedChatModel(script=[]))
    parts = graph.build_parts(fake_settings(agent_profile="template"), InMemorySaver(), Extensions(), DictDocStore())
    template, default = spy(monkeypatch, agent.graph), spy(monkeypatch, graph)
    agent.graph.graph_factory(parts)
    graph.deep_agent(parts)
    assert template and template == default
    assert template["checkpointer"] is parts.checkpointer


def test_template_profile_uses_agent_graph_py(monkeypatch):
    assert load_profile("agent").graph_factory is agent.graph.graph_factory
    monkeypatch.setattr(graph, "build_model", lambda _settings: ScriptedChatModel(script=[]))
    template, default = spy(monkeypatch, agent.graph), spy(monkeypatch, graph)
    checkpointer = InMemorySaver()
    built = graph.build_graph(fake_settings(agent_profile="template"), checkpointer, Extensions(), DictDocStore())
    assert template and not default
    assert built.checkpointer is checkpointer


# A profile without graph.py


def test_profile_without_graph_py_uses_the_default(monkeypatch):
    assert load_profile("examples.travel").graph_factory is None
    monkeypatch.setattr(graph, "build_model", lambda _settings: ScriptedChatModel(script=[]))
    default = spy(monkeypatch, graph)
    graph.build_graph(fake_settings(agent_profile="travel"), InMemorySaver(), Extensions(), DictDocStore())
    assert default


def test_host_tests_do_not_run_agent_graph_py():
    """The default profile in tests is agent/ without its graph.py (tests/conftest.py)."""
    default, template = graph.get_profile("default"), graph.get_profile("template")
    assert default.graph_factory is None
    assert template.graph_factory is agent.graph.graph_factory
    assert [t.name for t in default.tools] == [t.name for t in template.tools]
    assert default.instructions == template.instructions


# A custom graph passes the check and runs through the runner


class RecordingModel(ScriptedChatModel):
    """ScriptedChatModel that records the message contents of each call."""

    seen: list[list[str]] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append([str(m.content) for m in messages])
        return super()._generate(messages, stop, run_manager, **kwargs)

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append([str(m.content) for m in messages])
        async for chunk in super()._astream(messages, stop, run_manager, **kwargs):
            yield chunk


async def test_custom_graph_runs_through_the_runner(monkeypatch, memory, use_factory):
    got: list[Any] = []

    def factory(parts):
        got.append(parts)
        return custom_graph(parts.model, parts.tools, parts.checkpointer)

    name = use_factory(factory, [get_current_time])
    model = RecordingModel(
        script=[
            tool_call("get_current_time", {"timezone": "Europe/Lisbon"}, "call_t1"),
            answer("Noon."),
            answer("Still noon."),
        ]
    )
    runner = make_runner(monkeypatch, memory, fake_settings(agent_profile=name), model)
    (parts,) = got
    assert [t.name for t in parts.tools] == ["get_current_time"]

    thread_id = str(uuid.uuid4())
    events = await collect(runner, run_input(thread_id, "What time is it in Lisbon?"))
    assert events[-1].type == EventType.RUN_FINISHED
    results = [e for e in events if e.type == EventType.TOOL_CALL_RESULT]
    assert [e.content for e in results] == ["12:00 in Europe/Lisbon"]

    # The second run on the thread sees the first: the graph shares the runner's checkpointer.
    events = await collect(runner, run_input(thread_id, "And now?"))
    assert events[-1].type == EventType.RUN_FINISHED
    assert model.seen[-1] == ["What time is it in Lisbon?", "", "12:00 in Europe/Lisbon", "Noon.", "And now?"]


def test_custom_graph_logs_what_it_was_handed(monkeypatch, use_factory, caplog):
    def factory(parts):
        return custom_graph(parts.model, parts.tools, parts.checkpointer)

    name = use_factory(factory)
    monkeypatch.setitem(
        graph.PROFILES,
        name,
        lambda: Profile("You help.", [get_current_time], {"get_current_time": True}, graph_factory=factory),
    )
    monkeypatch.setattr(graph, "build_model", lambda _settings: ScriptedChatModel(script=[]))
    with caplog.at_level("INFO", logger="backend.graph"):
        graph.build_graph(fake_settings(agent_profile=name), InMemorySaver(), Extensions(), DictDocStore())
    (line,) = [r.getMessage() for r in caplog.records if "graph_factory builds the graph" in r.getMessage()]
    assert "approval gates for [get_current_time]" in line
    assert "ApprovalEditMiddleware, CredentialMiddleware" in line


def test_profile_without_graph_py_logs_nothing(monkeypatch, caplog):
    monkeypatch.setattr(graph, "build_model", lambda _settings: ScriptedChatModel(script=[]))
    with caplog.at_level("INFO", logger="backend.graph"):
        graph.build_graph(fake_settings(agent_profile="travel"), InMemorySaver(), Extensions(), DictDocStore())
    assert not [r for r in caplog.records if "graph_factory builds the graph" in r.getMessage()]


# The agent version covers the graph


def test_graph_version_tells_the_graphs_apart(tmp_path, monkeypatch):
    first = make_fixtures(tmp_path / "a", monkeypatch, {"graph.py": "def graph_factory(parts):\n    return 1\n"})
    second = make_fixtures(tmp_path / "b", monkeypatch, {"graph.py": "def graph_factory(parts):\n    return 2\n"})
    a, b = (graph_version(load_profile(p).graph_factory) for p in (first, second))
    assert graph_version(None) == "default"
    assert len({a, b, "default"}) == 3
    assert a == graph_version(load_profile(first).graph_factory)  # stable
    assert graph_version(agent.graph.graph_factory).startswith("agent.graph.graph_factory:")


def test_agent_version_changes_with_the_graph(fake, use_factory, monkeypatch):
    install(monkeypatch, FakeGateway(), fake)
    tools = [get_current_time]
    custom = use_factory(lambda parts: custom_graph(parts.model, parts.tools, parts.checkpointer), tools)
    monkeypatch.setitem(graph.PROFILES, "same-without-graph-py", lambda: Profile("You help.", list(tools)))
    version = lambda name: build_services(fake_settings(agent_profile=name), []).runner.version  # noqa: E731
    assert version(custom) != version("same-without-graph-py")


# Anything else fails at startup


def _uncompiled(parts):
    builder = StateGraph(MessagesState)
    builder.add_node("noop", lambda state: {})
    builder.add_edge(START, "noop")
    return builder


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        (lambda parts: custom_graph(parts.model, parts.tools), "compiled without a checkpointer"),
        (
            lambda parts: custom_graph(parts.model, parts.tools, InMemorySaver()),
            r"different checkpointer \(InMemorySaver\)",
        ),
        (lambda parts: custom_graph(parts.model, parts.tools, True), r"different checkpointer \(bool\)"),
        (_uncompiled, "returned StateGraph; it must return a compiled StateGraph"),
        (lambda parts: None, "returned NoneType"),
    ],
    ids=["no-checkpointer", "other-saver", "checkpointer-true", "uncompiled", "none"],
)
def test_wrong_graph_fails_at_startup(use_factory, factory, message):
    name = use_factory(factory)
    with pytest.raises(ValueError, match=message) as raised:
        build_services(fake_settings(agent_profile=name), [])
    assert str(raised.value).startswith(f"AGENT_PROFILE='{name}': graph.py graph_factory returned ")


# The loader finds graph.py


def test_loader_reads_graph_factory(tmp_path, monkeypatch):
    pkg = make_fixtures(tmp_path, monkeypatch, {"graph.py": "def graph_factory(parts):\n    return parts\n"})
    factory = load_profile(pkg).graph_factory
    assert factory is not None
    assert factory("p") == "p"


def test_loader_without_graph_py_gives_none(tmp_path, monkeypatch):
    assert load_profile(make_fixtures(tmp_path, monkeypatch, {})).graph_factory is None


def test_graph_py_without_graph_factory_fails(tmp_path, monkeypatch):
    pkg = make_fixtures(tmp_path, monkeypatch, {"graph.py": "build = None\n"})
    with pytest.raises(ValueError, match=rf"^{pkg}/graph.py must define graph_factory\(parts\)$"):
        load_profile(pkg)


def test_graph_py_import_error_propagates(tmp_path, monkeypatch):
    pkg = make_fixtures(tmp_path, monkeypatch, {"graph.py": "import not_a_module_anywhere\n"})
    with pytest.raises(ModuleNotFoundError, match="not_a_module_anywhere"):
        load_profile(pkg)
