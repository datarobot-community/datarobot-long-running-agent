"""The agent card's workload routes in ../.datarobot.yaml: docs/guides/deployment.md#optional-a-public-agent-card."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

START_MARKER = "# >>> infra routes"
END_MARKER = "# <<< infra routes"
# plugins/a2a/server.py CARD_PATH and ROOT_CARD_PATH
CARD_PATHS = ("/a2a/.well-known/agent-card.json", "/.well-known/agent-card.json")
ENV_NAME = "A2A_PUBLIC_CARD"
TRUE = {"1", "true", "t", "yes", "y", "on"}
FALSE = {"0", "false", "f", "no", "n", "off"}
VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class RoutesError(Exception):
    """The setting can't be read, or the manifest can't be updated safely."""


def _bool(value: Any, where: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (str, int)) and str(value).strip().lower() in TRUE | FALSE:
        return str(value).strip().lower() in TRUE
    raise RoutesError(f"{where}: {value!r} is not a boolean")


def _expand(value: Any, environ: Mapping[str, str]) -> Any:
    if not isinstance(value, str):
        return value

    def var(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in environ:
            raise RoutesError(f"workflow.yaml a2a.public_card: ${{{name}}} is not set")
        return environ[name]

    return VAR.sub(var, value)


def public_card_enabled(workflow: Path, environ: Mapping[str, str] = os.environ) -> bool:
    """``a2a.public_card`` as the app reads it, and off without the a2a plugin."""
    if "a2a" not in {p.strip() for p in environ.get("PLUGINS", "").split(",")}:
        return False
    if environ.get(ENV_NAME, "").strip():
        return _bool(environ[ENV_NAME], ENV_NAME)
    if not workflow.is_file():
        return False
    try:
        raw = yaml.safe_load(workflow.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise RoutesError(f"{workflow}: {e}") from None
    a2a = raw.get("a2a") if isinstance(raw, dict) else None
    if not isinstance(a2a, dict) or a2a.get("public_card") is None:
        return False
    return _bool(_expand(a2a["public_card"], environ), "workflow.yaml a2a.public_card")


def render(public: bool, indent: str) -> list[str]:
    if not public:
        return []
    lines: list[str] = [f"{indent}routes:\n"]
    for path in CARD_PATHS:
        lines += [f"{indent}  - path: {path}\n", f"{indent}    auth: optional\n"]
    return lines


def update_routes(text: str, public: bool) -> str:
    """Manifest ``text`` with the lines between the markers rewritten. Off, a manifest without the
    markers, or with routes of its own, is left as it is."""
    lines = text.splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines) if line.strip().startswith(START_MARKER)]
    ends = [i for i, line in enumerate(lines) if line.strip().startswith(END_MARKER)]
    if len(starts) != 1 or len(ends) != 1 or ends[0] < starts[0]:
        if not public:
            return text
        raise RoutesError(f"expected one '{START_MARKER}' line followed by one '{END_MARKER}' line")
    start, end = starts[0], ends[0]
    outside = [
        line
        for i, line in enumerate(lines)
        if not (start <= i <= end) and re.match(r"^\s*routes:", line) and not line.lstrip().startswith("#")
    ]
    if outside and public:
        raise RoutesError("routes declared outside the infra routes block; remove them, or the markers")
    marker = lines[start]
    indent = marker[: len(marker) - len(marker.lstrip())]
    return "".join(lines[: start + 1] + render(public, indent) + lines[end:])


def write_routes(path: Path, public: bool) -> bool:
    """Rewrite the routes in the manifest at ``path``; whether the file changed."""
    text = path.read_text(encoding="utf-8")
    new_text = update_routes(text, public)
    if new_text == text:
        return False
    path.write_text(new_text, encoding="utf-8")
    return True
