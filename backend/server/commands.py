"""The slash-command list the chat UI gets in ``window.__APP_CONFIG__.commands``.

Skills come from the profile (``Profile.skill_commands``); the built-ins run in the browser
(``frontend/src/lib/commands.ts``), and ``SLASH_BUILTINS`` picks which of them are on. A
built-in wins over a skill of the same name: the browser runs it and never sends it.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from ..loader import SkillCommand

logger = logging.getLogger(__name__)

# Names and aliases of the browser's built-in commands (keep in step with commands.ts).
BUILTIN_COMMANDS: dict[str, tuple[str, ...]] = {
    "new": ("clear",),
    "rename": (),
    "delete": (),
    "theme": (),
    "help": (),
}


def parse_builtins(value: str) -> str | list[str]:
    """``SLASH_BUILTINS``: ``"all"``, ``"none"``, or the listed built-ins (unknown names are
    dropped with a warning)."""
    value = value.strip().lower()
    if value in {"", "all"}:
        return "all"
    if value == "none":
        return "none"
    names = [n.strip() for n in value.split(",") if n.strip()]
    if unknown := [n for n in names if n not in BUILTIN_COMMANDS]:
        logger.warning(
            "SLASH_BUILTINS names unknown built-in commands %s; known: %s", unknown, sorted(BUILTIN_COMMANDS)
        )
    return [n for n in dict.fromkeys(names) if n in BUILTIN_COMMANDS]


def _enabled_names(builtins: str | list[str]) -> set[str]:
    keep = BUILTIN_COMMANDS if builtins == "all" else {} if builtins == "none" else builtins
    return {name for b in keep for name in (b, *BUILTIN_COMMANDS[b])}


def commands_config(skills: Sequence[SkillCommand], builtins_setting: str) -> dict[str, Any]:
    """``{"skills": [{name, description, argumentHint}], "builtins": "all" | "none" | [names]}``.
    A skill shadowed by an enabled built-in is left out, with a warning."""
    builtins = parse_builtins(builtins_setting)
    taken = _enabled_names(builtins)
    listed = []
    for skill in skills:
        if skill.name in taken:
            logger.warning(
                "Skill %r has the name of a built-in slash command; /%s runs the built-in", skill.name, skill.name
            )
            continue
        listed.append({"name": skill.name, "description": skill.description, "argumentHint": skill.argument_hint})
    return {"skills": listed, "builtins": builtins}
