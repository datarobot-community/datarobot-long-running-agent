"""Load an agent definition from a convention-based directory (a Python package).

This is mechanics: it imports only the standard library, ``core``,
deepagents and langchain_core, never ``backend.*``. The layout it reads::

    <package>/
      prompt.md                  the system prompt (required)
      tools/<name>.py            tools; optional INTERRUPT_ON next to them
      skills/<name>/SKILL.md     deepagents skills, mounted read-only at /skills/
      subagents/<name>.py        one ``SUBAGENT = {...}`` (a deepagents SubAgent) per module;
                                 its ``tools`` may name agent or plugin tools (str)
      graph.py                   optional ``graph_factory(parts)`` (``core.graph``): the
                                 compiled graph the server runs

A new tool, skill or subagent is one new file; nothing is registered by hand.

Slash commands: every skill is a command unless its frontmatter sets
``metadata.user-invocable: "false"`` (``skill_commands``). A user message that starts with
``/<skill>`` pins that skill for the run (``match_skill_command``, done in the skills
middleware's ``before_agent``).

It also composes the agent's filesystem: ``compose_backend`` mounts the profile's routes
(``/skills/``) and extra read-only routes (from plugins) on one ``CompositeBackend``.

Approvals: a main-agent gate is a floor for subagents. ``apply_main_approvals`` merges the
main agent's ``interrupt_on`` gates into a subagent's own ``interrupt_on`` and refuses an
opt-out at startup.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
import re
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import ModuleType
from typing import Any, override

from deepagents import CompiledSubAgent, FilesystemPermission, SubAgent
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from deepagents.backends.protocol import (
    BackendProtocol,
    DeleteResult,
    EditResult,
    FileDownloadResponse,
    FileUploadResponse,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
    _grep_call_kwargs,  # private (0.7.49): the max_count/ignore_case keywords a backend's grep takes
)

# Private (0.7.23), used only here and pinned by tests/test_skill_commands.py: the frontmatter
# parser the skills middleware loads skills with, and the message it pins a skill with.
from deepagents.middleware.skills import (
    SkillMetadata,
    SkillsMiddleware,
    _parse_skill_metadata,
    _pinned_skill_body,
    _pinned_skill_message,
)
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.runtime import Runtime, get_runtime

from core.graph import GraphFactory

logger = logging.getLogger(__name__)

SKILLS_ROUTE = "/skills/"
# Prefixes no extra route may use or overlap: the skills route (even in a profile without
# skills, so a plugin works the same under every profile) and the artifact paths deepagents
# writes to under ``artifacts_root="/"`` (evicted tool results, offloaded history, binary
# blobs); a read-only route there would swallow those writes. Pinned by tests against
# FilesystemMiddleware, since deepagents exposes no constants for them.
RESERVED_ROUTES = (SKILLS_ROUTE, "/large_tool_results/", "/conversation_history/", "/blobs/")
# One or more path segments of letters, digits, '.', '_' or '-', each followed by '/'.
_ROUTE_PREFIX = re.compile(r"/(?:[A-Za-z0-9._-]+/)+")

# A route resolved on every file operation from the run's Runtime (None outside a graph).
RouteFactory = Callable[["Runtime[Any] | None"], "BackendProtocol | None"]

# Tools deepagents adds itself (filesystem, shell, todos, subagents); an app or plugin tool
# with one of these names would shadow or be shadowed by it.
BUILTIN_TOOL_NAMES = frozenset(
    {"ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep", "execute", "write_todos", "task"}
)


class ReadOnlyFilesystemBackend(FilesystemBackend):
    """A FilesystemBackend that refuses every write, edit, delete and upload.

    The skills route is shared by every user and outlives threads, so it must not depend on
    permission rules alone: a subagent spec that sets its own ``permissions`` replaces the
    parent's. The async variants delegate to these."""

    @override
    def write(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error=f"Error: '{file_path}' is read-only")

    @override
    def edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> EditResult:  # noqa: FBT001, FBT002
        return EditResult(error=f"Error: '{file_path}' is read-only")

    @override
    def delete(self, file_path: str) -> DeleteResult:
        return DeleteResult(error=f"Error: '{file_path}' is read-only")

    @override
    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=path, error="permission_denied") for path, _ in files]


class _Unavailable(BackendProtocol):
    """What a route is when its factory has nothing for this run: empty and read-only."""

    @override
    def ls(self, path: str) -> LsResult:
        return LsResult(entries=[])

    @override
    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        return ReadResult(error=f"Error: '{file_path}' is not available")

    @override
    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> GrepResult:
        return GrepResult(matches=[])

    @override
    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        return GlobResult(matches=[])

    @override
    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        return [FileDownloadResponse(path=p, error="file_not_found") for p in paths]


_UNAVAILABLE = _Unavailable()


class ReadOnlyRoute(BackendProtocol):
    """A read-only view of a backend, or of a ``RouteFactory`` resolved on every file operation.

    Writes, edits, deletes and uploads are refused here, without resolving the target: a
    subagent spec with its own ``permissions`` replaces the parent's deny rules, and a
    factory may be costly. A factory gets the run's ``Runtime`` (``get_runtime()``, which
    reaches subagents and async tools too) or ``None`` outside a graph. When it returns
    ``None`` or raises, the route is empty for that call (only the exception class is
    logged), so a search across every route (``grep`` at ``/``) keeps working."""

    def __init__(self, target: BackendProtocol | RouteFactory, name: str = "route") -> None:
        self._target_or_factory = target
        self.name = name

    def _target(self) -> BackendProtocol:
        target = self._target_or_factory
        if isinstance(target, BackendProtocol):
            return target
        try:
            runtime: Runtime[Any] | None = get_runtime()
        except RuntimeError, KeyError:
            runtime = None
        try:
            resolved = target(runtime)
        except Exception as exc:  # noqa: BLE001 - any factory failure means "nothing here"
            # The class only: a message could carry a path or a token.
            logger.warning("Filesystem route %s is unavailable: its factory raised %s", self.name, type(exc).__name__)
            return _UNAVAILABLE
        return resolved if resolved is not None else _UNAVAILABLE

    @override
    def ls(self, path: str) -> LsResult:
        return self._target().ls(path)

    @override
    async def als(self, path: str) -> LsResult:
        return await self._target().als(path)

    @override
    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        return self._target().read(file_path, offset, limit)

    @override
    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        return await self._target().aread(file_path, offset, limit)

    @override
    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> GrepResult:
        target = self._target()
        kwargs = _grep_call_kwargs(type(target), "grep", max_count=max_count, ignore_case=ignore_case)
        return target.grep(pattern, path, glob, **kwargs)

    @override
    async def agrep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> GrepResult:
        target = self._target()
        kwargs = _grep_call_kwargs(type(target), "agrep", max_count=max_count, ignore_case=ignore_case)
        return await target.agrep(pattern, path, glob, **kwargs)

    @override
    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        return self._target().glob(pattern, path)

    @override
    async def aglob(self, pattern: str, path: str | None = None) -> GlobResult:
        return await self._target().aglob(pattern, path)

    @override
    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        return self._target().download_files(paths)

    @override
    async def adownload_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        return await self._target().adownload_files(paths)

    @override
    def write(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error=f"Error: '{file_path}' is read-only")

    @override
    async def awrite(self, file_path: str, content: str) -> WriteResult:
        return self.write(file_path, content)

    @override
    def edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> EditResult:  # noqa: FBT001, FBT002
        return EditResult(error=f"Error: '{file_path}' is read-only")

    @override
    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,  # noqa: FBT001, FBT002
    ) -> EditResult:
        return self.edit(file_path, old_string, new_string, replace_all)

    @override
    def delete(self, file_path: str) -> DeleteResult:
        return DeleteResult(error=f"Error: '{file_path}' is read-only")

    @override
    async def adelete(self, file_path: str) -> DeleteResult:
        return self.delete(file_path)

    @override
    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=path, error="permission_denied") for path, _ in files]

    @override
    async def aupload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return self.upload_files(files)


def _overlap(a: str, b: str) -> bool:
    a, b = a.lower(), b.lower()  # routes differing only by case would confuse the model
    return a.startswith(b) or b.startswith(a)


def merge_routes(
    own: Mapping[str, BackendProtocol], extra: Mapping[str, BackendProtocol | RouteFactory]
) -> dict[str, BackendProtocol]:
    """``own`` plus ``extra`` wrapped in ``ReadOnlyRoute``. An ``extra`` prefix that is not
    ``/<segment>/...`` (no glob characters, whitespace, ``.``/``..`` or empty segments), or
    that equals or overlaps a reserved route, an ``own`` route or another ``extra`` route
    (ignoring case), raises ``ValueError``."""
    taken = [*RESERVED_ROUTES, *own]
    for prefix in extra:
        segments = prefix.split("/")[1:-1]
        if not _ROUTE_PREFIX.fullmatch(prefix) or {".", ".."} & set(segments):
            raise ValueError(
                f"Filesystem route {prefix!r} must look like '/name/' (segments of letters, digits, '.', '_', '-')"
            )
        if clash := next((t for t in taken if _overlap(prefix, t)), None):
            raise ValueError(f"Filesystem route {prefix!r} overlaps {clash!r}")
        taken.append(prefix)
    return {**own, **{p: ReadOnlyRoute(b, name=p) for p, b in extra.items()}}


def compose_backend(
    own: Mapping[str, BackendProtocol], extra: Mapping[str, BackendProtocol | RouteFactory]
) -> CompositeBackend | None:
    """Graph state as the default filesystem, with the routes mounted on it; ``None`` (the
    deepagents default) when there are no routes."""
    routes = merge_routes(own, extra)
    return CompositeBackend(default=StateBackend(), routes=routes) if routes else None


def route_permissions(prefixes: Iterable[str]) -> list[FilesystemPermission] | None:
    """A write-deny rule per route, so the file tools give a clear denial (the routes refuse
    writes themselves anyway)."""
    rules = [FilesystemPermission(operations=["write"], paths=[f"{p}**"], mode="deny") for p in prefixes]
    return rules or None


def merge_permissions(*rule_lists: list[FilesystemPermission] | None) -> list[FilesystemPermission] | None:
    """The rule lists in order (the first matching rule wins, so pass route denials first);
    ``None`` when there are none."""
    return [r for rules in rule_lists for r in rules or []] or None


# Slash commands. A command is the first token of the message: "/" then a skill name (the
# Agent Skills charset), followed by whitespace or the end. "/etc/hosts" and "/a/b" don't match.
_SKILL_COMMAND = re.compile(r"/([a-z0-9-]{1,64})(?=\s|$)")
# The id prefix of a pinned skill message. AG-UI drops additional_kwargs, so this is how the
# browser tells it apart from what the user wrote (and hides it), live and after a reload.
PINNED_SKILL_ID_PREFIX = "pinned-skill-"
ARGUMENT_HINT_KEY = "argument-hint"  # metadata keys (the Agent Skills metadata map: strings)
USER_INVOCABLE_KEY = "user-invocable"
# additional_kwargs keys on the HumanMessages deepagents writes itself (read_file's media, a
# pinned SKILL.md, a summary). Same rule as the guardrails plugin's.
_INTERNAL_KWARGS = ("read_file_media_result", "lc_source")


@dataclass(frozen=True)
class SkillCommand:
    """A skill as a slash command, for the composer's list."""

    name: str
    description: str
    argument_hint: str | None = None


def is_user_invocable(skill: Mapping[str, Any]) -> bool:
    """Whether a skill (``SkillMetadata``) is a command: not ``metadata.user-invocable: "false"``."""
    value = (skill.get("metadata") or {}).get(USER_INVOCABLE_KEY, "true")
    return str(value).strip().lower() not in {"false", "no", "0"}


def skill_commands(skills_dir: Path | None) -> list[SkillCommand]:
    """The user-invocable skills in ``skills_dir`` (``<name>/SKILL.md``), by name. Parsed as
    the skills middleware parses them, so a skill it skips (bad frontmatter) is no command."""
    if skills_dir is None:
        return []
    commands = []
    for path in sorted(skills_dir.glob("*/SKILL.md")):
        directory = path.parent.name
        skill = _parse_skill_metadata(
            path.read_text(encoding="utf-8"), f"{SKILLS_ROUTE}{directory}/SKILL.md", directory
        )
        if skill is None or not is_user_invocable(skill):
            continue
        hint = (skill.get("metadata") or {}).get(ARGUMENT_HINT_KEY, "").strip() or None
        commands.append(SkillCommand(skill["name"], skill["description"], hint))
    return commands


def _first_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                return part
            if isinstance(part, Mapping) and part.get("type") == "text":
                return str(part.get("text", ""))
    return ""


def match_skill_command(content: Any, names: Iterable[str]) -> str | None:
    """The skill a message invokes: its first text starts with ``/<name>`` (no leading
    whitespace), followed by whitespace or the end, and ``name`` is one of ``names``.
    Otherwise None: an unknown name, a path (``/etc/hosts``), a name mid-message."""
    match = _SKILL_COMMAND.match(_first_text(content))
    name: str | None = match.group(1) if match else None
    return name if name is not None and name in set(names) else None


def is_user_message(message: AnyMessage) -> bool:
    """A HumanMessage the user wrote, not one deepagents (or the pin) added."""
    if not isinstance(message, HumanMessage):
        return False
    kwargs = message.additional_kwargs or {}
    return not any(kwargs.get(key) for key in _INTERNAL_KWARGS)


def _command_to_pin(state: Mapping[str, Any], skills: Sequence[SkillMetadata]) -> SkillMetadata | None:
    """The skill the run's new user message invokes. Only when the last message is the
    user's: a resumed run (last message an AI tool call) never pins again."""
    messages = state.get("messages") or []
    if not messages or not is_user_message(messages[-1]):
        return None
    invocable = {s["name"]: s for s in skills if is_user_invocable(s)}
    name = match_skill_command(messages[-1].content, invocable)
    return invocable[name] if name else None


def _pinned_message(skill: SkillMetadata, response: FileDownloadResponse) -> HumanMessage | None:
    """deepagents' pinned-skill message (``lc_source: pinned_skill``), with a recognizable id."""
    body = _pinned_skill_body(skill, response)
    if body is None:
        logger.warning("Skill command /%s: %s is unreadable; not pinned", skill["name"], skill["path"])
        return None
    message = _pinned_skill_message(skill, body)
    message.id = f"{PINNED_SKILL_ID_PREFIX}{uuid.uuid4()}"
    return message


class UnpinnedSkillsMiddleware(SkillsMiddleware):
    """deepagents' SkillsMiddleware without its ``before_model`` node (it serves
    ``pinned_skills``, which this app never sets). Each graph node is a super-step, so each
    checkpoint saves one more Memory Service append per model call; dropping the node keeps
    that cost to the ``before_agent`` load. Same name, so it takes the native skills slot.

    Slash commands pin in ``before_agent`` instead (once per run, in the node that already
    runs): when the run's new user message starts with ``/<skill>``, the skill's SKILL.md is
    appended after it, as deepagents would pin it, with a ``PINNED_SKILL_ID_PREFIX`` id. The
    user's message is kept as typed. Every transport reaches the graph here."""

    before_model = AgentMiddleware.before_model
    abefore_model = AgentMiddleware.abefore_model

    @property
    @override
    def name(self) -> str:
        return "SkillsMiddleware"

    @staticmethod
    def _skills(state: Mapping[str, Any], update: Mapping[str, Any] | None) -> list[SkillMetadata]:
        skills: list[SkillMetadata] = (update if update is not None else state).get("skills_metadata") or []
        return skills

    @staticmethod
    def _with_pin(update: Any, message: HumanMessage | None) -> Any:
        if message is None:
            return update
        return {**(update or {}), "messages": [message]}

    @override
    def before_agent(self, state: Any, runtime: Runtime, config: RunnableConfig) -> Any:
        update = super().before_agent(state, runtime, config)
        skill = _command_to_pin(state, self._skills(state, update))
        if skill is None:
            return update
        (response,) = self._backend.download_files([skill["path"]])
        return self._with_pin(update, _pinned_message(skill, response))

    @override
    async def abefore_agent(self, state: Any, runtime: Runtime, config: RunnableConfig) -> Any:
        update = await super().abefore_agent(state, runtime, config)
        skill = _command_to_pin(state, self._skills(state, update))
        if skill is None:
            return update
        (response,) = await self._backend.adownload_files([skill["path"]])
        return self._with_pin(update, _pinned_message(skill, response))


@dataclass(frozen=True)
class Profile:
    """Everything ``build_parts`` and ``build_graph`` take from an agent definition."""

    instructions: str
    tools: list[BaseTool] = field(default_factory=list)
    interrupt_on: dict[str, Any] | None = None
    subagents: list[SubAgent] = field(default_factory=list)
    skills_dir: Path | None = None
    # Tools (agent or plugin, by name) only subagents get: the main agent must delegate.
    subagent_only_tools: frozenset[str] = frozenset()
    # The profile's graph.py graph_factory(parts); None (no graph.py) means the default deep agent.
    graph_factory: GraphFactory | None = None

    # The skills settings for create_deep_agent; None (deepagents' defaults) without skills.
    @property
    def skills(self) -> list[str] | None:
        return [SKILLS_ROUTE] if self.skills_dir else None

    @cached_property
    def skill_commands(self) -> list[SkillCommand]:
        """The skills a user can invoke as ``/<name>`` (see ``skill_commands``)."""
        return skill_commands(self.skills_dir)

    @property
    def middleware(self) -> list[AgentMiddleware[Any, Any, Any]]:
        backend, sources = self.backend, self.skills  # both set whenever skills_dir is
        if backend is None or not sources:
            return []
        return [UnpinnedSkillsMiddleware(backend=backend, sources=sources)]

    @cached_property
    def routes(self) -> dict[str, BackendProtocol]:
        # Only /skills/ is read from disk; scratch files stay in graph state.
        if not self.skills_dir:
            return {}
        return {SKILLS_ROUTE: ReadOnlyFilesystemBackend(root_dir=self.skills_dir, virtual_mode=True)}

    @cached_property
    def backend(self) -> CompositeBackend | None:
        return compose_backend(self.routes, {})

    @property
    def permissions(self) -> list[FilesystemPermission] | None:
        # The backend is read-only anyway; the rule gives the file tools a clear denial.
        return route_permissions(self.routes)


def _submodules(package: str) -> list[ModuleType]:
    try:
        pkg = importlib.import_module(package)
    except ModuleNotFoundError as e:
        if e.name == package:
            return []  # the directory is optional
        raise
    names = sorted(m.name for m in pkgutil.iter_modules(pkg.__path__) if not m.name.startswith("_"))
    return [importlib.import_module(f"{package}.{name}") for name in names]


def _defined_in(tool: BaseTool, module: ModuleType) -> bool:
    # A @tool function knows its module; a tool instance of some class can't tell, so it counts.
    fn = getattr(tool, "func", None) or getattr(tool, "coroutine", None)
    if fn is None:
        return True
    defined_in: str = getattr(fn, "__module__", module.__name__)
    return defined_in == module.__name__


def _exported_tools(module: ModuleType) -> list[BaseTool]:
    # __all__ when defined (``__all__ = []`` exports none). Otherwise the module's own tools,
    # so a tool it imports from a sibling isn't exported (or gated) here too.
    if hasattr(module, "__all__"):
        return [v for n in module.__all__ if isinstance(v := getattr(module, n), BaseTool)]
    return [v for v in vars(module).values() if isinstance(v, BaseTool) and _defined_in(v, module)]


def _load_tools(package: str) -> tuple[list[BaseTool], dict[str, Any]]:
    tools: dict[str, tuple[BaseTool, str]] = {}
    interrupt_on: dict[str, Any] = {}
    for module in _submodules(f"{package}.tools"):
        where = f"tools/{module.__name__.rsplit('.', 1)[1]}.py"
        exported = _exported_tools(module)
        for t in exported:
            if t.name in tools and tools[t.name][0] is not t:
                raise ValueError(f"Tool {t.name!r} is defined in {tools[t.name][1]} and {where}")
            tools.setdefault(t.name, (t, where))
        # The approval policy lives next to the tool: a module may only gate its own tools.
        policy = getattr(module, "INTERRUPT_ON", {})
        if unknown := set(policy) - {t.name for t in exported}:
            raise ValueError(f"INTERRUPT_ON in {where} names tools it doesn't export: {sorted(unknown)}")
        interrupt_on.update(policy)
    return [t for t, _ in tools.values()], interrupt_on


def _load_subagents(package: str) -> list[SubAgent]:
    subagents: dict[str, tuple[SubAgent, str]] = {}
    for module in _submodules(f"{package}.subagents"):
        where = f"subagents/{module.__name__.rsplit('.', 1)[1]}.py"
        spec = getattr(module, "SUBAGENT", None)
        if spec is None:
            raise ValueError(f"{where} has no SUBAGENT")
        if spec["name"] in subagents:
            raise ValueError(f"Subagent {spec['name']!r} is defined in {subagents[spec['name']][1]} and {where}")
        subagents[spec["name"]] = (spec, where)
    return [s for s, _ in subagents.values()]


def load_profile(package: str) -> Profile:
    """Build a Profile from the fixtures package ``package`` (e.g. ``"agent"``)."""
    root = Path(importlib.import_module(package).__path__[0]).resolve()
    tools, interrupt_on = _load_tools(package)
    skills = root / "skills"
    return Profile(
        instructions=(root / "prompt.md").read_text(encoding="utf-8").strip(),
        tools=tools,
        interrupt_on=interrupt_on or None,
        subagents=_load_subagents(package),
        skills_dir=skills if any(skills.glob("*/SKILL.md")) else None,
        subagent_only_tools=frozenset(getattr(importlib.import_module(package), "SUBAGENT_ONLY_TOOLS", ())),
        graph_factory=_load_graph_factory(package),
    )


def _load_graph_factory(package: str) -> GraphFactory | None:
    """``<package>/graph.py``'s ``graph_factory``, or None without a ``graph.py``. An error
    raised while importing ``graph.py`` propagates, as for ``tools/``."""
    try:
        module = importlib.import_module(f"{package}.graph")
    except ModuleNotFoundError as e:
        if e.name == f"{package}.graph":
            return None  # graph.py is optional
        raise
    factory = getattr(module, "graph_factory", None)
    if not callable(factory):
        raise ValueError(f"{package.replace('.', '/')}/graph.py must define graph_factory(parts)")
    return factory


def merge_tools(own: list[BaseTool], extra: list[BaseTool]) -> list[BaseTool]:
    """``own + extra``; a name defined twice, or one deepagents already uses, raises."""
    names: set[str] = set()
    for source, tools in (("the agent", own), ("a plugin", extra)):
        for t in tools:
            if t.name in BUILTIN_TOOL_NAMES:
                raise ValueError(f"Tool {t.name!r} from {source} clashes with a deepagents built-in tool")
            if t.name in names:
                raise ValueError(f"Tool {t.name!r} is defined twice (the agent's tools and plugins)")
            names.add(t.name)
    return [*own, *extra]


def main_agent_tools(tools: Sequence[BaseTool], specs: Sequence[Any], only: Iterable[str]) -> list[BaseTool]:
    """``tools`` without the ``only`` ones (``Profile.subagent_only_tools``), which go to the
    subagents that name them and never to the main agent, so it can't skip delegating. Each
    name must be one of ``tools`` and given to some subagent (``specs``, as resolved by
    ``resolve_subagent_tools``); otherwise it raises, since the tool would reach no one."""
    only = set(only)
    if unknown := only - {t.name for t in tools}:
        raise ValueError(f"SUBAGENT_ONLY_TOOLS names tools no agent tool or enabled plugin provides: {sorted(unknown)}")
    given = {getattr(t, "name", None) for spec in specs if isinstance(spec, dict) for t in spec.get("tools") or ()}
    if orphaned := only - given:
        raise ValueError(f"SUBAGENT_ONLY_TOOLS names tools no subagent is given: {sorted(orphaned)}")
    return [t for t in tools if t.name not in only]


def merge_subagents(
    own: Sequence[SubAgent | CompiledSubAgent], extra: Sequence[SubAgent | CompiledSubAgent]
) -> list[SubAgent | CompiledSubAgent]:
    """``own + extra``; a name defined twice raises instead of deepagents' bare duplicate error."""
    names = {s["name"] for s in own}
    for s in extra:
        if s["name"] in names:
            raise ValueError(f"Subagent {s['name']!r} is defined in the agent's subagents/ and by a plugin")
        names.add(s["name"])
    return [*own, *extra]


def _entry_name(entry: Any) -> str | None:
    """The tool name of a ``SubAgent.tools`` entry (a tool, a dict schema, a callable), or None."""
    if isinstance(entry, BaseTool):
        return entry.name
    if isinstance(entry, Mapping):
        name = entry.get("name") or (entry.get("function") or {}).get("name")
        return name if isinstance(name, str) else None
    fn_name: str | None = getattr(entry, "__name__", None) if callable(entry) else None
    return fn_name


def resolve_subagent_tools(specs: Sequence[Any], tools: Sequence[BaseTool]) -> list[Any]:
    """``specs`` with each tool name (a ``str`` in a declarative spec's ``tools``) replaced by
    the tool of that name from ``tools`` (the agent's and plugins' tools, ``merge_tools``).

    So a subagent can be given a plugin tool without importing the plugin. Other entries
    (tools, callables, dicts) are kept as they are, in place. A spec is returned as is when
    it is compiled (``runnable``) or async (``graph_id``), or lists no name (no ``tools``,
    ``[]``, objects only); otherwise as a new dict with a new list, never mutating the
    caller's. A fork is resolved only when it lists names (deepagents uses a fork's own
    ``tools`` when it sets them), otherwise returned as is.

    Approvals: see ``apply_main_approvals``.

    Raises ``ValueError`` naming the subagent and the tool for a name no tool in ``tools``
    has (unknown, or its plugin is off or unconfigured), for a deepagents built-in (they
    come from middleware), and for a tool listed twice (by name and as an object, say)."""
    by_name = {t.name: t for t in tools}
    return [_resolve_spec(spec, by_name) for spec in specs]


def _resolve_spec(spec: Any, by_name: Mapping[str, BaseTool]) -> Any:
    if "runnable" in spec or "graph_id" in spec:
        return spec
    entries = spec.get("tools") or []
    if not any(isinstance(e, str) for e in entries):
        return spec
    who = spec["name"]
    seen: set[str] = set()
    resolved: list[Any] = []
    for entry in entries:
        if isinstance(entry, str):
            if entry in BUILTIN_TOOL_NAMES:
                raise ValueError(
                    f"Subagent {who!r} names tool {entry!r}, which is a deepagents built-in "
                    "(added by middleware); don't list it"
                )
            if entry not in by_name:
                raise ValueError(
                    f"Subagent {who!r} names tool {entry!r}, which no agent tool or enabled plugin provides "
                    f"(is its plugin configured?); available: {sorted(by_name)} "
                    "(tools from plugin middleware such as MCP/JDBC can't be named)"
                )
            name: str | None
            name, entry = entry, by_name[entry]
        else:
            name = _entry_name(entry)
        if name is not None:
            if name in seen:
                raise ValueError(f"Subagent {who!r} lists tool {name!r} twice")
            seen.add(name)
        resolved.append(entry)
    return {**spec, "tools": resolved}


def _is_gate(value: Any) -> bool:
    """Whether an ``interrupt_on`` value pauses the tool: ``True`` or an ``InterruptOnConfig``."""
    return value is True or isinstance(value, Mapping)


def apply_main_approvals(specs: Sequence[Any], interrupt_on: Mapping[str, Any] | None) -> list[Any]:
    """``specs`` with the main agent's approval gates (``interrupt_on``, the profile's) kept.

    The rule: a main-agent gate is a floor for subagents. deepagents uses a declarative
    spec's own ``interrupt_on`` in place of the main agent's, so without this a subagent
    could run a main-gated tool (named, given as an object, a ``SUBAGENT_ONLY_TOOLS`` tool,
    or inherited) without approval. A gate is a ``True`` or mapping value; ``False`` and
    ``None`` are not gates.

    - A spec without ``interrupt_on`` is returned as is: deepagents gives it the main
      policy. So are compiled (``runnable``) and async (``graph_id``) specs, and every spec
      when the main agent gates nothing.
    - A spec (a fork too) whose ``interrupt_on`` is a dict comes back as a new dict with a
      new ``interrupt_on``: its own entries plus every main gate, and the main entry wins
      for a main-gated tool. All main gates are merged, not just those of the spec's tools;
      a gate for a tool the subagent doesn't have does nothing. A subagent may still add
      gates, or tighten decisions for tools the main agent doesn't gate. An own entry for a
      main-gated tool that differs from the main one is replaced, with a warning (so a
      tightened gate isn't undone quietly).
    - An explicit opt-out raises ``ValueError`` naming the subagent and the tool(s): a
      main-gated tool set to ``False``/``None``, or ``interrupt_on`` set to ``None``,
      ``False`` or any other non-dict while the main agent gates anything (for a non-dict
      other than ``None``/``False`` the message says the policy must be a dict). The
      caller's specs are never mutated.
    - With no main gates, ``interrupt_on=None``/``False`` means no own gates (deepagents
      treats ``False`` like ``{}``), and any other non-dict raises ``ValueError``. ``True``
      is not a valid whole policy: deepagents would crash on it later.

    Limits: compiled and async subagents are built elsewhere and carry their own approvals
    (deepagents passes them no ``interrupt_on``), so the floor doesn't reach them. Only
    ``interrupt_on`` is a floor: gates deepagents generates from ``FilesystemPermission``
    rules with ``mode="interrupt"`` come from the subagent's own ``permissions`` when it
    sets them. A main gate on a file tool (``{"edit_file": True}``) replaces the
    path-scoped entry deepagents would generate for that subagent from its permissions
    with an unconditional gate."""
    gates = {tool: value for tool, value in (interrupt_on or {}).items() if _is_gate(value)}
    if not gates:
        for spec in specs:
            _check_own_policy(spec)
        return list(specs)
    return [_apply_gates(spec, gates) for spec in specs]


def _check_own_policy(spec: Any) -> None:
    """With no main gates: a spec's own ``interrupt_on`` is ``None``, ``False`` or a dict."""
    if "runnable" in spec or "graph_id" in spec or "interrupt_on" not in spec:
        return
    own = spec["interrupt_on"]
    if own is None or own is False or isinstance(own, Mapping):
        return
    raise ValueError(
        f"Subagent {spec['name']!r} sets interrupt_on={own!r}; it must be a dict of tool -> "
        "True/False/InterruptOnConfig, or None/False for no own gates"
    )


def _apply_gates(spec: Any, gates: Mapping[str, Any]) -> Any:
    if "runnable" in spec or "graph_id" in spec or "interrupt_on" not in spec:
        return spec
    who = spec["name"]
    own = spec["interrupt_on"]
    if not isinstance(own, Mapping):
        reason = (
            "a main-agent gate can't be dropped"
            if own is None or own is False
            else "interrupt_on must be a dict of tool -> True/False/InterruptOnConfig"
        )
        raise ValueError(
            f"Subagent {who!r} sets interrupt_on={own!r}, but the main agent gates {sorted(gates)} for approval; "
            + reason
        )
    for tool in gates:
        if tool in own and not _is_gate(own[tool]):
            raise ValueError(
                f"Subagent {who!r} sets interrupt_on[{tool!r}]={own[tool]!r}, but the main agent gates "
                f"{tool!r} for approval; a main-agent gate can't be dropped"
            )
        if tool in own and own[tool] != gates[tool]:
            logger.warning("Subagent %r sets its own approval for %r; the main agent's gate replaces it", who, tool)
    return {**spec, "interrupt_on": {**own, **gates}}
