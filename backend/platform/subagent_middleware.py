"""Subagent middleware: give deepagents subagents the app's base middleware
(``ApprovalEditMiddleware``, ``CredentialMiddleware``), so a reviewer's edits apply to their
tool calls and their tools can pause for ``credential_required`` as the main agent's do.
Tracing is not middleware: the runner's callbacks reach every subagent
(``backend.platform.tracing``).

Mechanics: imports only deepagents and langchain, never
``backend.*`` or a plugin. ``graph.build_parts`` is the glue.

- Declarative (dict) ``SubAgent`` specs get the middleware ahead of their own, as a new
  dict; the caller's spec is never mutated, and a spec that already lists a middleware of
  that name is left alone. Forked specs (``mode: "fork"``) already inherit the main agent's
  middleware, so they are left alone too.
- ``CompiledSubAgent`` (``runnable``) and ``AsyncSubAgent`` (``graph_id``) specs pass
  through unchanged: their graphs are built elsewhere.
- deepagents' auto-added ``general-purpose`` subagent only inherits main-agent middleware
  that overrides one of its default slots, which the base middleware doesn't. ``general_purpose_spec``
  supplies an explicit ``general-purpose`` spec instead, only where deepagents would add
  one, and lets deepagents' own declarative-subagent path build it (graph.py:660-790 in
  deepagents 0.7.23): that path assembles the same default slots from the same harness
  profile as the auto-add (graph.py:822-880), with the same tools, permissions,
  ``interrupt_on`` and tool exclusions. The spec only adds what the auto-add would take
  from elsewhere: the profile's GP description / prompt overrides, the resolved skills,
  and main-agent middleware that overrides a GP slot (deepagents' ``_gp_inheritable``).
  ``tests/backend/platform/test_subagent_middleware.py`` pins the result against deepagents' own auto-added GP.

Where the auto-add and the declarative path differ, the base inserts nothing and logs why,
leaving deepagents' GP (without approval edits or credential pauses) as it is:

- a profile with ``excluded_middleware``: the declarative path checks each exclusion
  against the subagent's own stack, so one that names main-only middleware would raise;
- a profile that sets both ``base_system_prompt`` and a GP ``system_prompt``: the
  declarative path would apply ``base_system_prompt`` over the GP override.

In a declarative subagent, ``_apply_custom_middleware`` splices new spec middleware in
after the Filesystem / Summarization / PatchToolCalls core, the same place it lands in the
main agent.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from deepagents.graph import _passed_skills_sources
from deepagents.middleware._prompt_caching import append_prompt_caching_middleware
from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT
from deepagents.profiles import GeneralPurposeSubagentProfile, HarnessProfile
from deepagents.profiles.harness.harness_profiles import _harness_profile_for_model
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel

logger = logging.getLogger(__name__)

GENERAL_PURPOSE = GENERAL_PURPOSE_SUBAGENT["name"]

# The core slots of deepagents' auto-added GP stack, by ``.name`` (graph.py:824-831):
# FilesystemMiddleware, create_summarization_middleware(...) and PatchToolCallsMiddleware.
# Constants rather than instances, so nothing is built twice; the parity test pins them.
GP_CORE_SLOTS = ("FilesystemMiddleware", "SummarizationMiddleware", "PatchToolCallsMiddleware")
SKILLS_SLOT = "SkillsMiddleware"


def harness_profile(model: BaseChatModel) -> HarnessProfile:
    """The harness profile ``create_deep_agent`` resolves for ``model``.

    deepagents has no public lookup (0.7.23: ``_harness_profile_for_model``). The spec is
    None because the app passes a model instance, not a ``provider:model`` string.
    ``tests/backend/platform/test_subagent_middleware.py`` checks this against what ``create_deep_agent`` resolves."""
    return _harness_profile_for_model(model, None)


def with_middleware(spec: Any, extra: Sequence[AgentMiddleware]) -> Any:
    """``spec`` with ``extra`` ahead of its own middleware (a new dict), or ``spec`` itself
    when it is compiled, async, forked, or already has every name in ``extra``."""
    if "runnable" in spec or "graph_id" in spec or spec.get("mode") == "fork":
        return spec
    own = list(spec.get("middleware", []))
    names = {m.name for m in own}
    add = [m for m in extra if m.name not in names]
    return {**spec, "middleware": [*add, *own]} if add else spec


def _gp_slot_names(profile: HarnessProfile, skills: list[str] | None, candidates: set[str]) -> set[str]:
    """Names of the default GP slots (graph.py:822-835) that ``candidates`` could fill."""
    names = set(GP_CORE_SLOTS)
    caching: list[AgentMiddleware] = []
    append_prompt_caching_middleware(caching)
    names |= {m.name for m in caching}
    if skills is not None:
        names.add(SKILLS_SLOT)
    # extra_middleware may be a factory: build it only when a main-agent middleware could
    # still match one of its names (deepagents builds it again for the GP stack itself).
    if candidates - names and profile.extra_middleware:
        names |= {m.name for m in profile.materialize_extra_middleware()}
    return names


def general_purpose_spec(
    model: BaseChatModel,
    *,
    middleware: Sequence[AgentMiddleware],
    main_middleware: Sequence[AgentMiddleware],
    skills: list[str] | None,
    supplied: Sequence[Any],
) -> dict[str, Any] | None:
    """An explicit ``general-purpose`` spec carrying ``middleware``, or None where deepagents
    would not auto-add GP (or where the base leaves it to deepagents; see the module doc).

    ``main_middleware`` and ``skills`` are what ``create_deep_agent`` gets as ``middleware``
    and ``skills``."""
    if any(spec["name"] == GENERAL_PURPOSE for spec in supplied):
        return None  # an explicit spec overrides the default, as in deepagents
    profile = harness_profile(model)
    gp = profile.general_purpose_subagent or GeneralPurposeSubagentProfile()
    if gp.enabled is False:
        return None
    if profile.excluded_middleware:
        logger.info(
            "general-purpose subagent left to deepagents (no approval edits or credential pauses): profile sets excluded_middleware"
        )
        return None
    if profile.base_system_prompt is not None and gp.system_prompt is not None:
        logger.info(
            "general-purpose subagent left to deepagents (no approval edits or credential pauses): "
            "profile sets both base_system_prompt and a general-purpose system_prompt"
        )
        return None
    if skills is None:  # as create_deep_agent does (graph.py:676)
        skills = _passed_skills_sources(main_middleware)
    own = {m.name for m in middleware}
    candidates = {m.name for m in main_middleware} - own
    slots = _gp_slot_names(profile, skills, candidates)
    inheritable = [m for m in main_middleware if m.name in slots and m.name not in own]
    spec: dict[str, Any] = {**GENERAL_PURPOSE_SUBAGENT, "middleware": [*middleware, *inheritable]}
    if skills is not None:
        spec["skills"] = list(skills)
    if gp.description is not None:
        spec["description"] = gp.description
    if gp.system_prompt is not None:
        # Raw: deepagents' declarative path appends the profile's system_prompt_suffix.
        spec["system_prompt"] = gp.system_prompt
    return spec


def subagents_with_base(
    specs: Sequence[Any],
    base: Sequence[AgentMiddleware],
    *,
    model: BaseChatModel,
    main_middleware: Sequence[AgentMiddleware],
    skills: list[str] | None,
) -> list[Any]:
    """``specs`` with the ``base`` middleware (in order) added, plus an explicit GP spec where
    deepagents would auto-add one. Pass the result as ``create_deep_agent(subagents=...)``."""
    base = list(base)
    gp = general_purpose_spec(model, middleware=base, main_middleware=main_middleware, skills=skills, supplied=specs)
    with_base = [with_middleware(spec, base) for spec in specs]
    # First, where deepagents inserts its own GP.
    return [gp, *with_base] if gp is not None else with_base
