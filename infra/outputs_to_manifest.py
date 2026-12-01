"""Write the deployed stack's outputs into ../.datarobot.yaml.

``DATAROBOT_USE_CASE_ID`` becomes the top-level ``useCaseId``, which links the workload to the
use case. Every other stack output whose name looks like an environment variable
(``^[A-Z][A-Z0-9_]*$``) and whose value is a scalar becomes a ``source: string`` entry of the
workload's ``environmentVars``, between the ``# >>> infra outputs`` and ``# <<< infra outputs``
markers. The whole block is rewritten each run, so removing an export removes its variable.
Nothing else in the file is touched. Secret outputs are skipped: export a credential id instead.

Stdlib only (run with ``uv run --no-project``). With no ``pulumi`` on PATH or no such stack,
it says so and leaves the manifest alone.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

INFRA_DIR = Path(__file__).resolve().parent
DEFAULT_MANIFEST = INFRA_DIR.parent / ".datarobot.yaml"

START_MARKER = "# >>> infra outputs"
END_MARKER = "# <<< infra outputs"
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
# A `name:` line of an environmentVars entry, uncommented (`- name: X` or `  name: X`).
NAME_LINE = re.compile(r"^\s*(?:-\s+)?name:\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?\s*$")
VALUE_LINE = re.compile(r"^\s*value:\s*(.*?)\s*$")
SECRET = "[secret]"
# Pulumi's placeholder for an output it couldn't compute: what `pulumi stack output` shows for a
# resource an update didn't reach (a failed or `--target` update).
UNKNOWN = "04da6b54-80e4-46f7-96ec-b56ff0331ba9"
USE_CASE_OUTPUT = "DATAROBOT_USE_CASE_ID"
USE_CASE_LINE = re.compile(r"^useCaseId:.*$")


class ManifestError(Exception):
    """The manifest can't be updated safely (missing markers, a name clash)."""


def select_outputs(outputs: dict[str, object]) -> tuple[dict[str, str], list[str]]:
    """Return (env vars to write, warnings) from `pulumi stack output --json`."""
    env: dict[str, str] = {}
    warnings: list[str] = []
    for name, value in sorted(outputs.items()):
        if not ENV_NAME.match(name):
            continue
        if value == SECRET:
            warnings.append(
                f"skipped {name}: it is a secret output, and the manifest stores literals. "
                "Store the secret as a DataRobot credential and export its id instead."
            )
        elif value == UNKNOWN:
            warnings.append(
                f"skipped {name}: its resource hasn't been created yet; run `task infra:up:prod` to create it"
            )
        elif value is None:
            warnings.append(f"skipped {name}: its value is null")
        elif isinstance(value, bool):
            env[name] = "true" if value else "false"
        elif isinstance(value, (str, int, float)):
            env[name] = str(value)
        else:
            warnings.append(f"skipped {name}: only scalar outputs become env vars")
    return env, warnings


def _find_block(lines: list[str]) -> tuple[int, int, str]:
    starts = [i for i, line in enumerate(lines) if line.strip().startswith(START_MARKER)]
    ends = [i for i, line in enumerate(lines) if line.strip().startswith(END_MARKER)]
    if len(starts) != 1 or len(ends) != 1 or ends[0] < starts[0]:
        raise ManifestError(
            f"expected one '{START_MARKER}' line followed by one '{END_MARKER}' line in "
            "environmentVars; restore them from the template's .datarobot.yaml"
        )
    start = starts[0]
    # Entries line up with the list item before the block; a formatter may have moved the comments.
    item = next((line for line in reversed(lines[:start]) if line.lstrip().startswith("- ")), lines[start])
    indent = item[: len(item) - len(item.lstrip())]
    return start, ends[0], indent


def _parse_block(block: list[str]) -> dict[str, str]:
    entries: dict[str, str] = {}
    name: str | None = None
    for line in block:
        if line.lstrip().startswith("#"):
            continue
        if m := NAME_LINE.match(line):
            name = m.group(1)
            entries[name] = ""
        elif name and (m := VALUE_LINE.match(line)):
            raw = m.group(1)
            try:
                entries[name] = json.loads(raw) if raw.startswith('"') else raw.strip("'")
            except json.JSONDecodeError:
                entries[name] = raw
    return entries


def _render_block(env: dict[str, str], indent: str) -> list[str]:
    out: list[str] = []
    for name in sorted(env):
        out += [
            f"{indent}- source: string\n",
            f"{indent}  name: {name}\n",
            # A JSON string is a valid YAML double-quoted scalar.
            f"{indent}  value: {json.dumps(env[name])}\n",
        ]
    return out


def update_manifest(text: str, env: dict[str, str]) -> tuple[str, dict[str, str], dict[str, str]]:
    """Rewrite the marked block for `env`. Return (new text, previous entries, new entries)."""
    lines = text.splitlines(keepends=True)
    start, end, indent = _find_block(lines)
    previous = _parse_block(lines[start + 1 : end])
    outside = {
        m.group(1)
        for i, line in enumerate(lines)
        if not (start <= i <= end) and not line.lstrip().startswith("#") and (m := NAME_LINE.match(line))
    }
    clashes = sorted(outside & set(env))
    if clashes:
        raise ManifestError(
            f"{', '.join(clashes)} declared both by the stack and outside the infra outputs block "
            "in .datarobot.yaml; remove one of them"
        )
    new_lines = lines[: start + 1] + _render_block(env, indent) + lines[end:]
    return "".join(new_lines), previous, env


def set_use_case(text: str, use_case_id: str) -> str:
    """``text`` with the top-level ``useCaseId`` set: replaced in place, or added after ``name``."""
    lines = text.splitlines(keepends=True)
    line = f"useCaseId: {use_case_id}\n"
    for i, existing in enumerate(lines):
        if USE_CASE_LINE.match(existing):
            lines[i] = line
            return "".join(lines)
    after_name = next((i + 1 for i, existing in enumerate(lines) if existing.startswith("name:")), 0)
    lines.insert(after_name, line)
    return "".join(lines)


def describe_changes(previous: dict[str, str], current: dict[str, str]) -> list[str]:
    report = []
    for name in sorted(set(previous) | set(current)):
        if name not in previous:
            report.append(f"  + {name}={current[name]}")
        elif name not in current:
            report.append(f"  - {name}")
        elif previous[name] != current[name]:
            report.append(f"  ~ {name}={current[name]} (was {previous[name]})")
    return report


def read_stack_outputs(stack_dir: Path, stack: str) -> dict[str, object] | None:
    """`pulumi stack output --json` of ``stack``, or None (with a message) when it can't be read."""
    if shutil.which("pulumi") is None:
        print("infra:env: pulumi is not on PATH; leaving .datarobot.yaml as it is.")
        return None
    result = subprocess.run(
        ["pulumi", "stack", "output", "--json", "--non-interactive", "--stack", stack],
        cwd=stack_dir,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        print(
            f"infra:env: no outputs from Pulumi stack {stack} (`task infra:up:prod` creates it); leaving .datarobot.yaml as it is."
        )
        return None
    outputs: dict[str, object] = json.loads(result.stdout or "{}")
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--stack", default="prod")
    parser.add_argument(
        "--outputs-json",
        type=Path,
        help="read outputs from this file instead of running `pulumi stack output --json`",
    )
    args = parser.parse_args(argv)

    if args.outputs_json:
        outputs = json.loads(args.outputs_json.read_text())
    else:
        outputs = read_stack_outputs(INFRA_DIR, args.stack)
        if outputs is None:
            return 0

    env, warnings = select_outputs(outputs)
    for warning in warnings:
        print(f"infra:env: {warning}", file=sys.stderr)
    use_case_id = env.pop(USE_CASE_OUTPUT, None)

    text = args.manifest.read_text()
    try:
        new_text, previous, current = update_manifest(text, env)
    except ManifestError as exc:
        print(f"infra:env: {exc}", file=sys.stderr)
        return 1

    changes = describe_changes(previous, current)
    if use_case_id:
        new_text = set_use_case(new_text, use_case_id)
        if f"useCaseId: {use_case_id}\n" not in text:
            changes.append(f"  ~ useCaseId: {use_case_id}")
    if new_text != text:
        args.manifest.write_text(new_text)
    if changes:
        print(f"infra:env: updated {args.manifest.name}:")
        print("\n".join(changes))
    else:
        print(f"infra:env: {args.manifest.name} is up to date ({len(current)} vars).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
