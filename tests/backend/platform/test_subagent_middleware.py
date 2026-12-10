"""Subagent middleware (``backend.platform.subagent_middleware``): every declarative subagent carries the
base middleware, and the general-purpose subagent is supplied explicitly only where deepagents
would auto-add it, built the way deepagents builds its own."""

from __future__ import annotations

import copy
import dataclasses
import logging
import uuid
from typing import Any

import deepagents.graph as dgraph
import pytest
from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
from deepagents.middleware.skills import SkillsMiddleware
from deepagents.middleware.subagents import DEFAULT_GENERAL_PURPOSE_DESCRIPTION, DEFAULT_SUBAGENT_PROMPT
from deepagents.profiles import GeneralPurposeSubagentProfile, HarnessProfile
from deepagents.profiles.harness import harness_profiles as hp
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from backend import graph as graph_module
from backend.config import Settings
from backend.extensions import Extensions, PluginContext, create_plugin_manager, hookimpl
from backend.loader import Profile, load_profile
from backend.platform import subagent_middleware
from backend.server.interrupts import ApprovalEditMiddleware
from tests.backend.test_loader import make_fixtures
from tests.conftest import fake_settings
from tests.fakes.doc_store import DictDocStore
from tests.fakes.genai import ScriptedChatModel, answer, collect, make_runner, run_input, tool_call

# Base middleware the app gives the main agent and every declarative subagent.
CREDENTIALS = "Credentials"
EDITS = ApprovalEditMiddleware.name
BASE = {EDITS, CREDENTIALS}


# --- helpers ---


class Named(AgentMiddleware):
    """A middleware with a chosen ``.name`` that counts the model calls it wraps."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self._name = name
        self.calls = 0

    @property
    def name(self) -> str:
        return self._name

    def wrap_model_call(self, request, handler):
        self.calls += 1
        return handler(request)

    async def awrap_model_call(self, request, handler):
        self.calls += 1
        return await handler(request)


def plugin_extensions(*, subagents: list | None = None, middleware: list | None = None) -> Extensions:
    class TestPlugin:
        name = "test-subagents"

        @hookimpl
        def agent_subagents(self):
            return subagents or []

        @hookimpl
        def agent_middleware(self):
            return middleware or []

    return Extensions.collect(create_plugin_manager([TestPlugin()]), PluginContext(settings=None, memory=None))


@pytest.fixture
def use_profile(monkeypatch):
    """Point AGENT_PROFILE=default at a given Profile (PROFILES holds factories; get_profile caches)."""

    def use(profile: Profile) -> None:
        graph_module.get_profile.cache_clear()
        monkeypatch.setitem(graph_module.PROFILES, "default", lambda: profile)

    yield use
    graph_module.get_profile.cache_clear()


@pytest.fixture(autouse=True)
def no_agent_subagents(use_profile):
    """The default profile without agent/'s own subagents: these tests count subagents, name their own and check the
    general-purpose one the host supplies."""
    use_profile(dataclasses.replace(graph_module.get_profile("default"), subagents=[], subagent_only_tools=frozenset()))


@pytest.fixture
def harness(monkeypatch):
    """Register a harness profile for a model under the key deepagents resolves for it."""
    hp._ensure_harness_profiles_loaded()

    def register(model, profile: HarnessProfile) -> None:
        from deepagents._models import get_model_identifier, get_model_provider

        monkeypatch.setitem(hp._HARNESS_PROFILES, f"{get_model_provider(model)}:{get_model_identifier(model)}", profile)

    return register


@pytest.fixture
def captured(monkeypatch) -> dict[str, Any]:
    """What create_deep_agent hands SubAgentMiddleware (processed subagent specs) and the
    main agent's create_agent (its final middleware stack)."""
    seen: dict[str, Any] = {}
    real_mw: Any = dgraph.SubAgentMiddleware  # Any: subclassed below
    real_create = dgraph.create_agent

    class Spy(real_mw):
        def __init__(self, *args, subagents, **kwargs):
            seen["subagents"] = subagents
            super().__init__(*args, subagents=subagents, **kwargs)

    def create(model, **kwargs):
        seen["middleware"] = kwargs["middleware"]
        seen["tools"] = kwargs["tools"]
        return real_create(model, **kwargs)

    monkeypatch.setattr(dgraph, "SubAgentMiddleware", Spy)
    monkeypatch.setattr(dgraph, "create_agent", create)
    return seen


def build(monkeypatch, model=None, extensions: Extensions | None = None):
    model = model or ScriptedChatModel(script=[])
    monkeypatch.setattr(graph_module, "build_model", lambda _settings: model)
    return graph_module.build_graph(fake_settings(), InMemorySaver(), extensions or Extensions(), DictDocStore())


def gp_of(seen: dict[str, Any]) -> dict[str, Any]:
    """The general-purpose spec: exactly one, in every test that asks for it."""
    gps = [s for s in seen.get("subagents", []) if s["name"] == "general-purpose"]
    assert len(gps) == 1
    return gps[0]


def names(spec: dict[str, Any]) -> list[str]:
    return [m.name for m in spec["middleware"]]


def delegate(subagent_type: str, *sub: Any) -> list:
    return [
        tool_call("task", {"description": "Say hi", "subagent_type": subagent_type}, "call_task"),
        *(sub or [answer("hi")]),
        answer("Done."),
    ]


async def run_delegation(monkeypatch, memory, spans, script, extensions=None):
    model = ScriptedChatModel(script=script)
    runner = make_runner(monkeypatch, memory, fake_settings(), model, extensions)
    events = await collect(runner, run_input(str(uuid.uuid4()), "Delegate."))
    assert events[-1].type.value == "RUN_FINISHED", events[-1]
    finished = spans.get_finished_spans()
    (root,) = [s for s in finished if s.name.startswith("invoke_agent")]
    (task,) = [s for s in finished if s.name == "execute_tool task"]
    assert {s.context.trace_id for s in finished} == {root.context.trace_id}
    chats = [s for s in finished if s.name.startswith("chat ")]
    under_task = [s for s in finished if s.parent is not None and s.parent.span_id == task.context.span_id]
    return model, chats, under_task


# --- with_middleware (pure) ---


def test_with_middleware_never_mutates_the_spec():
    base = Named(CREDENTIALS)
    own = Named("Own")
    spec = {"name": "a", "description": "d", "system_prompt": "p", "middleware": [own]}
    before = {**spec, "middleware": list(spec["middleware"])}
    out = subagent_middleware.with_middleware(spec, [base])
    assert out is not spec and out["middleware"] == [base, own]
    assert spec == before and spec["middleware"] == [own]


def test_with_middleware_skips_an_existing_name():
    mine = Named(CREDENTIALS)
    spec = {"name": "a", "description": "d", "system_prompt": "p", "middleware": [mine]}
    assert subagent_middleware.with_middleware(spec, [Named(CREDENTIALS)]) is spec


@pytest.mark.parametrize(
    "spec",
    [
        {"name": "c", "description": "d", "runnable": object()},  # CompiledSubAgent
        {"name": "r", "description": "d", "graph_id": "g", "url": "http://x"},  # AsyncSubAgent
        {"name": "f", "description": "d", "system_prompt": "p", "mode": "fork"},  # inherits main middleware
    ],
    ids=["compiled", "async", "fork"],
)
def test_with_middleware_passes_through(spec):
    assert subagent_middleware.with_middleware(spec, [Named(CREDENTIALS)]) is spec


def test_gp_core_slot_names_match_deepagents():
    from deepagents.backends import StateBackend
    from deepagents.middleware.filesystem import FilesystemMiddleware
    from deepagents.middleware.summarization import create_summarization_middleware

    model = ScriptedChatModel(script=[])
    built = [
        FilesystemMiddleware(backend=StateBackend()),
        create_summarization_middleware(model, StateBackend()),
        PatchToolCallsMiddleware(),
    ]
    assert tuple(m.name for m in built) == subagent_middleware.GP_CORE_SLOTS
    assert SkillsMiddleware(backend=StateBackend(), sources=["/s/"]).name == subagent_middleware.SKILLS_SLOT


# --- the harness-profile lookup is the one create_deep_agent uses ---


def test_harness_profile_lookup_is_deepagents(monkeypatch):
    seen: list[tuple[Any, Any, Any]] = []
    real = dgraph._harness_profile_for_model

    def spy(model, spec):
        profile = real(model, spec)
        seen.append((model, spec, profile))
        return profile

    monkeypatch.setattr(dgraph, "_harness_profile_for_model", spy)
    settings = Settings(datarobot_endpoint="https://example.invalid/api/v2", datarobot_api_token="t")
    graph_module.build_graph(settings, InMemorySaver(), Extensions(), DictDocStore())
    model, spec, profile = seen[0]  # create_deep_agent's own lookup, for the main agent
    assert spec is None and model.model_name == graph_module.gateway_model(settings.llm_model)
    assert subagent_middleware.harness_profile(graph_module.build_model(settings)) == profile
    # The default LLM_MODEL (anthropic/... through ChatOpenAI) resolves to no profile, so the
    # skip rules never fire in the default config.
    assert profile == HarnessProfile()


def test_harness_profile_lookup_finds_a_registered_profile(harness):
    model = ScriptedChatModel(script=[])
    registered = HarnessProfile(system_prompt_suffix="registered")
    harness(model, registered)
    assert subagent_middleware.harness_profile(model) == dgraph._harness_profile_for_model(model, None) == registered


# --- the runner's callbacks reach subagent internals ---


async def test_plugin_subagent_is_traced(monkeypatch, memory, spans):
    spec = {"name": "plugin-planner", "description": "Plans.", "system_prompt": "You plan."}
    before = copy.deepcopy(spec)
    ext = plugin_extensions(subagents=[spec])
    model, chats, under_task = await run_delegation(
        monkeypatch,
        memory,
        spans,
        delegate("plugin-planner", tool_call("get_current_time", {}, "call_p"), answer("ok")),
        ext,
    )
    assert model.calls == 4 and len(chats) == 4
    assert sorted(s.name for s in under_task) == sorted([chats[0].name, chats[0].name, "execute_tool get_current_time"])
    assert spec == before


async def test_file_subagent_is_traced(monkeypatch, memory, spans, tmp_path, use_profile):
    pkg = make_fixtures(
        tmp_path,
        monkeypatch,
        {
            "subagents/helper.py": 'SUBAGENT = {"name": "helper", "description": "Helps.", "system_prompt": "You help."}\n'
        },
    )
    use_profile(load_profile(pkg))
    _, chats, under_task = await run_delegation(monkeypatch, memory, spans, delegate("helper"))
    assert len(chats) == 3 and [s.name for s in under_task] == [chats[0].name]


def test_spec_with_base_middleware_is_not_double_wrapped(monkeypatch, captured):
    mine = Named(CREDENTIALS)
    own_list = [mine]
    spec = {"name": "own", "description": "Own.", "system_prompt": "You own.", "middleware": own_list}
    build(monkeypatch, extensions=plugin_extensions(subagents=[spec]))
    # The subagent's own copy only, no second one; the missing base middleware is added.
    stack = spec_named(captured, "own")["middleware"]
    assert [m for m in stack if m.name == CREDENTIALS] == [mine] and EDITS in names({"middleware": stack})
    assert spec["middleware"] is own_list and own_list == [mine]


async def test_fork_subagent_traced_once(monkeypatch, memory, spans):
    spec = {"name": "forker", "description": "Forks.", "system_prompt": "Also do this.", "mode": "fork"}
    ext = plugin_extensions(subagents=[spec])
    model, chats, under_task = await run_delegation(monkeypatch, memory, spans, delegate("forker"), ext)
    assert model.calls == len(chats) == 3 and len(under_task) == 1


async def test_compiled_subagent_unchanged_and_traced(monkeypatch, memory, spans):
    inner = ScriptedChatModel(script=[answer("compiled says hi")])
    spec = {"name": "compiled", "description": "Prebuilt.", "runnable": create_agent(inner, tools=[], name="compiled")}
    ext = plugin_extensions(subagents=[spec])
    _, chats, under_task = await run_delegation(monkeypatch, memory, spans, delegate("compiled", answer("unused")), ext)
    # Its graph is built elsewhere, so the base can't add middleware, but the callbacks still
    # see its model call: the main agent's two chat spans, and the subagent's under the task.
    assert inner.calls == 1 and len(chats) == 3 and [s.name for s in under_task] == [chats[0].name]


# --- where the base middleware sits ---


def test_base_middleware_first_among_app_and_plugin_middleware(monkeypatch, captured):
    plugin_mw = Named("PluginThing")
    build(monkeypatch, extensions=plugin_extensions(middleware=[plugin_mw]))
    stack = names({"middleware": captured["middleware"]})
    # deepagents splices caller middleware in after its core (Filesystem, SubAgent,
    # Summarization, PatchToolCalls); reviewer edits come first among what the app passes (so
    # everything after them sees the args that run), then the credential seam, in the main
    # agent and in subagents. No tracing middleware: spans come from the runner's callbacks.
    assert stack.index(EDITS) == stack.index("PatchToolCallsMiddleware") + 1
    assert stack.index(CREDENTIALS) == stack.index(EDITS) + 1
    assert stack.index(CREDENTIALS) < stack.index("PluginThing")
    assert "GenAITracing" not in stack
    gp = names(gp_of(captured))
    assert gp.index(EDITS) == gp.index("PatchToolCallsMiddleware") + 1
    assert gp.index(CREDENTIALS) == gp.index(EDITS) + 1
    assert "GenAITracing" not in gp


# --- subagent tools by name ---


@tool
def lookup(query: str) -> str:
    """Look something up."""
    return query


@tool
def unrelated(query: str) -> str:
    """A main-agent tool the subagent is not given."""
    return query


NAMED = {"name": "x", "description": "Uses lookup.", "system_prompt": "X.", "tools": ["lookup"]}


def spec_named(seen: dict[str, Any], name: str) -> dict[str, Any]:
    (spec,) = [s for s in seen["subagents"] if s["name"] == name]
    return spec


@pytest.mark.parametrize("source", ["profile", "plugin"])
def test_named_tool_resolved_with_base(monkeypatch, captured, use_profile, source):
    """A name in a profile or plugin subagent's tools resolves to the agent's or plugin's tool,
    and resolution composes with the base middleware; the main agent's tools are as before."""
    if source == "profile":
        use_profile(Profile("Main.", tools=[lookup, unrelated], subagents=[NAMED]))
        extensions = Extensions()
    else:
        use_profile(Profile("Main.", tools=[unrelated]))
        extensions = Extensions(tools=[lookup], subagents=[NAMED])
    build(monkeypatch, extensions=extensions)
    spec = spec_named(captured, "x")
    assert [t.name for t in spec["tools"]] == ["lookup"]
    stack = names(spec)
    assert stack.index(EDITS) == stack.index("PatchToolCallsMiddleware") + 1
    assert stack.index(CREDENTIALS) == stack.index(EDITS) + 1
    assert {"lookup", "unrelated"} <= {t.name for t in captured["tools"]}
    assert NAMED["tools"] == ["lookup"]  # the caller's spec is untouched


def test_named_tool_inherits_main_approval_policy(monkeypatch, captured, use_profile):
    """A spec without interrupt_on inherits the main agent's policy for the tool it names;
    one with its own interrupt_on still gets the main gate (a floor), and one that opts the
    tool out fails at build. The general-purpose spec inherits the main policy too."""
    own = {**NAMED, "name": "y", "interrupt_on": {}}
    use_profile(Profile("Main.", tools=[lookup], interrupt_on={"lookup": True}, subagents=[NAMED, own]))
    build(monkeypatch)
    assert "lookup" in spec_named(captured, "x")["interrupt_on"]
    assert spec_named(captured, "y")["interrupt_on"]["lookup"] is True
    assert "lookup" in gp_of(captured)["interrupt_on"]
    opt_out = {**NAMED, "name": "z", "interrupt_on": {"lookup": False}}
    use_profile(Profile("Main.", tools=[lookup], interrupt_on={"lookup": True}, subagents=[opt_out]))
    with pytest.raises(ValueError, match=r"Subagent 'z' sets interrupt_on\['lookup'\]=False"):
        build(monkeypatch)


# --- general-purpose insertion rules ---


def test_gp_default_inserted_once(monkeypatch, captured):
    graph = build(monkeypatch)
    gp = gp_of(captured)
    assert CREDENTIALS in names(gp)
    assert [s["name"] for s in captured["subagents"]].count("general-purpose") == 1
    sub = next(m for m in captured["middleware"] if isinstance(m, dgraph.SubAgentMiddleware))
    task = next(t for t in sub.tools if t.name == "task")
    assert task.description.count("- general-purpose:") == 1
    assert graph is not None


def test_gp_disabled_by_profile_stays_disabled(monkeypatch, captured, harness):
    model = ScriptedChatModel(script=[])
    harness(model, HarnessProfile(general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)))
    build(monkeypatch, model)
    assert "subagents" not in captured  # no GP and no other subagents: no task tool at all
    assert not any(isinstance(m, dgraph.SubAgentMiddleware) for m in captured["middleware"])


def test_gp_disabled_with_other_subagents(monkeypatch, captured, harness):
    model = ScriptedChatModel(script=[])
    harness(model, HarnessProfile(general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)))
    build(monkeypatch, model, plugin_extensions(subagents=[{"name": "p", "description": "P.", "system_prompt": "p"}]))
    assert [s["name"] for s in captured["subagents"]] == ["p"]


def test_supplied_gp_used_as_given(monkeypatch, captured):
    own = Named("MyGPThing")
    spec = {"name": "general-purpose", "description": "My GP.", "system_prompt": "Mine.", "middleware": [own]}
    build(monkeypatch, extensions=plugin_extensions(subagents=[spec]))
    gp = gp_of(captured)
    assert gp["description"] == "My GP." and gp["system_prompt"] == "Mine."
    assert own in gp["middleware"] and CREDENTIALS in names(gp)


async def test_gp_slot_middleware_reaches_gp(monkeypatch, memory, spans, captured):
    patch = Named("PatchToolCallsMiddleware")
    summarize = Named("SummarizationMiddleware")
    ext = plugin_extensions(middleware=[patch, summarize])
    _, chats, under_task = await run_delegation(monkeypatch, memory, spans, delegate("general-purpose"), ext)
    gp = gp_of(captured)
    assert patch in gp["middleware"] and summarize in gp["middleware"]
    assert names(gp).count("PatchToolCallsMiddleware") == 1
    # Both instances are in the main and the GP stacks: they see all three model calls.
    assert patch.calls == summarize.calls == 3 and len(under_task) == 1


def test_gp_profile_overrides_honoured(monkeypatch, captured, harness):
    model = ScriptedChatModel(script=[])
    harness(
        model,
        HarnessProfile(
            system_prompt_suffix="SUFFIX",
            general_purpose_subagent=GeneralPurposeSubagentProfile(description="GP desc.", system_prompt="GP prompt."),
        ),
    )
    build(monkeypatch, model)
    gp = gp_of(captured)
    assert gp["description"] == "GP desc."
    assert gp["system_prompt"] == "GP prompt.\n\nSUFFIX"  # the suffix once
    assert CREDENTIALS in names(gp)


def test_gp_left_alone_when_profile_excludes_middleware(monkeypatch, captured, harness, caplog):
    model = ScriptedChatModel(script=[])
    harness(model, HarnessProfile(excluded_middleware=frozenset({"AnthropicPromptCachingMiddleware"})))
    with caplog.at_level(logging.INFO, logger="backend.platform.subagent_middleware"):
        build(monkeypatch, model)
    gp = gp_of(captured)
    assert CREDENTIALS not in names(gp)  # deepagents' own
    assert "AnthropicPromptCachingMiddleware" not in names(gp)
    assert (
        "left to deepagents (no approval edits or credential pauses): profile sets excluded_middleware" in caplog.text
    )


def test_gp_left_alone_when_profile_sets_both_prompts(monkeypatch, captured, harness, caplog):
    model = ScriptedChatModel(script=[])
    harness(
        model,
        HarnessProfile(
            base_system_prompt="BASE", general_purpose_subagent=GeneralPurposeSubagentProfile(system_prompt="GP.")
        ),
    )
    with caplog.at_level(logging.INFO, logger="backend.platform.subagent_middleware"):
        build(monkeypatch, model)
    gp = gp_of(captured)
    assert CREDENTIALS not in names(gp) and gp["system_prompt"] == "GP."
    assert "both base_system_prompt and a general-purpose system_prompt" in caplog.text


# --- parity with deepagents' own auto-added GP ---


def _gp_view(gp: dict[str, Any]) -> dict[str, Any]:
    return {
        "middleware": [n for n in names(gp) if n not in BASE],
        "system_prompt": gp["system_prompt"],
        "description": gp["description"],
        "tools": [t.name for t in gp["tools"]],
        "interrupt_on": gp.get("interrupt_on"),
        "model": gp["model"],
    }


def _parity(monkeypatch, captured, model, extensions=None):
    build(monkeypatch, model, extensions)
    ours = gp_of(captured)
    with monkeypatch.context() as m:
        m.setattr(subagent_middleware, "general_purpose_spec", lambda *a, **k: None)
        build(monkeypatch, model, extensions)
    theirs = gp_of(captured)
    assert CREDENTIALS in names(ours) and CREDENTIALS not in names(theirs)
    assert _gp_view(ours) == _gp_view(theirs)
    # Inherited main-agent middleware is the same instance in both.
    shared = [m for m in theirs["middleware"] if m in (extensions.middleware if extensions else [])]
    assert all(m in ours["middleware"] for m in shared)
    return ours, theirs


class Extra(AgentMiddleware):
    name = "ProfileExtra"


PARITY_PROFILES = {
    "default": None,
    "extra_middleware": HarnessProfile(extra_middleware=[Extra()]),
    "gp_overrides": HarnessProfile(
        system_prompt_suffix="S",
        general_purpose_subagent=GeneralPurposeSubagentProfile(description="D", system_prompt="P"),
    ),
    "suffix_only": HarnessProfile(system_prompt_suffix="S"),
    "base_prompt": HarnessProfile(base_system_prompt="B"),
    "excluded_tools": HarnessProfile(excluded_tools=frozenset({"grep"})),
    "tool_descriptions": HarnessProfile(tool_description_overrides={"ls": "List."}),
}


@pytest.mark.parametrize("key", list(PARITY_PROFILES))
def test_gp_parity_with_deepagents(monkeypatch, captured, harness, key):
    model = ScriptedChatModel(script=[])
    if PARITY_PROFILES[key] is not None:
        harness(model, PARITY_PROFILES[key])
    ours, _ = _parity(monkeypatch, captured, model)
    if key == "gp_overrides":
        assert ours["system_prompt"] == "P\n\nS" and ours["description"] == "D"
    if key == "default":
        assert ours["description"] == DEFAULT_GENERAL_PURPOSE_DESCRIPTION
        assert ours["system_prompt"] == DEFAULT_SUBAGENT_PROMPT
        assert "SkillsMiddleware" in names(ours)  # the default fixtures have skills
        assert ours["interrupt_on"] and "send_message" in ours["interrupt_on"]


def test_gp_parity_with_slot_override_plugins(monkeypatch, captured):
    ext = plugin_extensions(middleware=[Named("PatchToolCallsMiddleware"), Named("NotASlot")])
    ours, _ = _parity(monkeypatch, captured, ScriptedChatModel(script=[]), ext)
    assert "NotASlot" not in names(ours)


def test_gp_parity_with_factory_extra_and_a_candidate(monkeypatch, captured, harness):
    model = ScriptedChatModel(script=[])
    harness(model, HarnessProfile(extra_middleware=lambda: [Extra()]))
    # A plugin middleware named like the profile's extra slot is inherited, as deepagents does.
    ext = plugin_extensions(middleware=[Named("ProfileExtra")])
    ours, _ = _parity(monkeypatch, captured, model, ext)
    assert ext.middleware[0] in ours["middleware"]


def test_gp_parity_skills_from_plugin_middleware(monkeypatch, captured, use_profile):
    # No profile skills; a plugin's SkillsMiddleware takes the slot (deepagents' _passed_skills_sources).
    from deepagents.backends import StateBackend

    use_profile(Profile("You help."))
    skills = SkillsMiddleware(backend=StateBackend(), sources=["/plugin-skills/"])
    ext = plugin_extensions(middleware=[skills])
    ours, _ = _parity(monkeypatch, captured, ScriptedChatModel(script=[]), ext)
    assert skills in ours["middleware"] and ours.get("skills") == ["/plugin-skills/"]


def test_extra_middleware_factory_not_built_more_than_by_deepagents(monkeypatch, harness):
    model = ScriptedChatModel(script=[])
    counter = {"n": 0}

    def factory():
        counter["n"] += 1
        return [Extra()]

    harness(model, HarnessProfile(extra_middleware=factory))
    build(monkeypatch, model)
    ours = counter["n"]
    counter["n"] = 0
    with monkeypatch.context() as m:
        m.setattr(subagent_middleware, "general_purpose_spec", lambda *a, **k: None)
        build(monkeypatch, model)
    assert ours == counter["n"] == 2  # main stack + GP stack, as on main
