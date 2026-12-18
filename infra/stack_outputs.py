"""Write a Pulumi program's outputs into a .env file, or print a stack's outputs as shell exports.

The dotenv half of `datarobot_pulumi_utils.pulumi.stack_outputs`, kept here so infra needs only
`pulumi`. Fix a bug in both.

Call these from the program, next to ``pulumi.export``::

    outputs = {"DATAROBOT_USE_CASE_ID": use_case.id, "MEMORY_SPACE_ID": space.id}
    for name, value in outputs.items():
        pulumi.export(name, value)
    write_dotenv("../.env", outputs)

The file is written once, after ``pulumi up`` has resolved every output; ``pulumi preview``
writes nothing. If a resource fails, its output never resolves and the file is left as it was.
Secret outputs are left out with a warning: export a credential id instead.

``write_dotenv`` replaces an existing ``NAME=`` line in place (``export NAME=...`` keeps its
``export``) or appends one. Nothing else in the file changes.

Run as a script, it reads ``pulumi stack output --json`` on stdin and prints ``export NAME='value'``
lines for a POSIX shell to ``eval``. A secret output stops it. ``task deploy`` uses it in place of ``pulumi stack output
--shell``, which prints PowerShell on Windows.
"""

from __future__ import annotations

import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

import pulumi

ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]*")


def write_dotenv(path: str | Path, outputs: Mapping[str, pulumi.Input[Any]]) -> pulumi.Output[None] | None:
    """Write ``outputs`` into the .env file at ``path`` once they resolve. See the module docstring."""
    return _when_resolved(outputs, lambda values: _write_dotenv(Path(path), values))


def _when_resolved(
    outputs: Mapping[str, pulumi.Input[Any]], write: Callable[[dict[str, str]], None]
) -> pulumi.Output[None] | None:
    """Call ``write`` with the scalar, non-secret ``outputs`` as strings, once all of them resolve.

    Returns the Output of that call (None in preview), so a caller or a test can wait for the write.
    """
    bad = [name for name in outputs if not ENV_NAME.fullmatch(name)]
    if bad:
        raise ValueError(f"not environment variable names: {', '.join(bad)}")
    if pulumi.runtime.is_dry_run():
        return None
    resolved = {name: pulumi.Output.from_input(value) for name, value in outputs.items()}
    secret: dict[str, pulumi.Output[bool]] = {
        name: pulumi.Output.from_input(output.is_secret()) for name, output in resolved.items()
    }

    def _write(args: list[Any]) -> None:
        # `Output.all()` with no outputs resolves to [], not {}.
        raw, is_secret = dict(args[0]), dict(args[1])
        values: dict[str, str] = {}
        for name, value in sorted(raw.items()):
            if is_secret[name]:
                pulumi.log.warn(
                    f"skipped {name}: it is a secret. Store it as a DataRobot credential and export its id."
                )
            elif isinstance(value, bool):
                values[name] = "true" if value else "false"
            elif isinstance(value, (str, int, float)):
                values[name] = str(value)
            else:
                pulumi.log.warn(f"skipped {name}: only string, number and bool outputs are written")
        write(values)

    return pulumi.Output.all(pulumi.Output.all(**resolved), pulumi.Output.all(**secret)).apply(_write)


def _write_dotenv(path: Path, values: dict[str, str]) -> None:
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    new_text = set_dotenv(text, values)
    if new_text != text:
        path.write_text(new_text, encoding="utf-8")
        pulumi.log.info(f"wrote {', '.join(values)} to {path}")


def _assignment(name: str) -> re.Pattern[str]:
    return re.compile(rf"^\s*(?:export\s+)?{re.escape(name)}\s*=")


def set_dotenv(text: str, values: Mapping[str, str]) -> str:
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


# What `pulumi stack output --json` prints for a secret without --show-secrets.
MASKED_SECRET = "[secret]"


def shell_exports(outputs: Mapping[str, Any]) -> str:
    """``export NAME='value'`` lines for the scalar, non-secret ``outputs`` of a stack."""
    lines = []
    for name, value in sorted(outputs.items()):
        if not ENV_NAME.fullmatch(name):
            raise ValueError(f"not an environment variable name: {name!r}")
        if value == MASKED_SECRET:
            # Skipping it would let a value from .env stand in for it: stop the deploy instead.
            raise ValueError(f"{name} is a secret output. Export a credential id instead.")
        if isinstance(value, bool):
            lines.append(f"export {name}={'true' if value else 'false'}")
        elif isinstance(value, (str, int, float)):
            lines.append(f"export {name}={shlex.quote(str(value))}")
        else:
            print(f"skipped {name}: only string, number and bool outputs are exported", file=sys.stderr)
    return "".join(f"{line}\n" for line in lines)


if __name__ == "__main__":
    sys.stdout.write(shell_exports(json.load(sys.stdin)))
