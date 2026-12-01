"""Write the dev stack's DATAROBOT_USE_CASE_ID and MEMORY_SPACE_ID outputs into ../.env for local runs.

`task infra:up:dev` (run by `task start`) runs it after updating the dev stack, so the backend
(which reads .env) uses that memory space and exports OTEL to that use case. Only the names in
DOTENV_OUTPUTS and OPTIONAL_OUTPUTS are written. An existing ``NAME=`` line is replaced in place (``export NAME=...``
too, keeping the ``export``); otherwise the line is appended. Nothing else in .env changes.

Stdlib only (run with ``uv run --no-project``), like outputs_to_manifest.py.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from outputs_to_manifest import UNKNOWN

INFRA_DIR = Path(__file__).resolve().parent
DEFAULT_DOTENV = INFRA_DIR.parent / ".env"
DOTENV_OUTPUTS = ("DATAROBOT_USE_CASE_ID", "MEMORY_SPACE_ID")
# Written when the stack has them (MEM0_SPACE_ID only when PLUGINS lists mem0).
OPTIONAL_OUTPUTS = ("MEM0_SPACE_ID",)


def _assignment(name: str) -> re.Pattern[str]:
    return re.compile(rf"^\s*(?:export\s+)?{re.escape(name)}\s*=")


def set_dotenv(text: str, values: dict[str, str]) -> str:
    """``text`` with each ``NAME=value`` of ``values`` replaced in place, or appended."""
    lines = text.splitlines(keepends=True)
    for name, value in values.items():
        line = f"{name}={value}\n"
        matches = [i for i, existing in enumerate(lines) if _assignment(name).match(existing)]
        if matches:
            # Keep an `export ` prefix, for a .env that is sourced in a shell.
            exported = lines[matches[0]].lstrip().startswith("export")
            lines[matches[0]] = f"export {line}" if exported else line
            # A later duplicate would win when .env is loaded: drop it.
            for i in reversed(matches[1:]):
                del lines[i]
        else:
            if lines and not lines[-1].endswith("\n"):
                lines[-1] += "\n"
            lines.append(line)
    return "".join(lines)


def select_outputs(outputs: dict[str, object]) -> dict[str, str]:
    return {
        name: value
        for name in DOTENV_OUTPUTS + OPTIONAL_OUTPUTS
        if isinstance(value := outputs.get(name), str) and value and value != UNKNOWN
    }


def read_stack_outputs(stack: str) -> dict[str, object]:
    result = subprocess.run(
        ["pulumi", "stack", "output", "--json", "--non-interactive", "--stack", stack],
        cwd=INFRA_DIR,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        raise SystemExit(f"infra:up:dev: `pulumi stack output` failed for stack {stack}")
    outputs: dict[str, object] = json.loads(result.stdout or "{}")
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stack", default="dev")
    parser.add_argument("--dotenv", type=Path, default=DEFAULT_DOTENV)
    parser.add_argument(
        "--outputs-json",
        type=Path,
        help="read outputs from this file instead of running `pulumi stack output --json`",
    )
    args = parser.parse_args(argv)

    outputs = json.loads(args.outputs_json.read_text()) if args.outputs_json else read_stack_outputs(args.stack)
    values = select_outputs(outputs)
    missing = [name for name in DOTENV_OUTPUTS if name not in values]
    if missing:
        print(f"infra:up:dev: stack {args.stack} has no {', '.join(missing)} output; {args.dotenv.name} unchanged.")
        return 1
    text = args.dotenv.read_text() if args.dotenv.exists() else ""
    new_text = set_dotenv(text, values)
    if new_text != text:
        args.dotenv.write_text(new_text)
    for name, value in values.items():
        print(f"infra:up:dev: {name}={value} in {args.dotenv.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
