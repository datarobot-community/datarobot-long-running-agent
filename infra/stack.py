"""The agent's name, and the Pulumi stacks named after it.

The agent's name is ``name`` in ../.datarobot.yaml. Its stacks are ``<name>-dev`` for local runs and
``<name>-prod`` for the deployed agent; ``INFRA_DEV_STACK`` and ``INFRA_STACK`` override them. The name is
committed, so every clone uses the same stacks. Pulumi tells stacks apart only by project and stack name, and
every agent made from this template has the same project, so two agents need different names.

    python stack.py start            # name a new agent after AGENT_NAME, asked by `dr start`
    python stack.py select dev|prod  # select the stack, creating a missing one, and print its name
    python stack.py up dev|prod      # the same, but stop when a deployed agent's stack is missing
    python stack.py exports          # the deployed stack's outputs and AGENT_NAME as shell exports
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

INFRA = Path(__file__).parent
MANIFEST = INFRA.parent / ".datarobot.yaml"
TEMPLATE_NAME = "my-agent"
# A regex for what may follow a value in the manifest: a comment, and \r on Windows.
LINE_END = r"[ \t]*(?:[ \t]#.*)?\r?$"
VARIABLES = {"dev": "INFRA_DEV_STACK", "prod": "INFRA_STACK"}


def agent_name(manifest: str) -> str:
    # In double quotes, in single quotes, or bare. A `#` inside quotes is part of the name.
    match = re.search(rf"^name:[ \t]*(?:\"(.*?)\"|'(.*?)'|(.*?)){LINE_END}", manifest, flags=re.MULTILINE)
    if not match:
        return ""
    double, single, bare = match.groups()
    return str(json.loads(f'"{double}"') if double is not None else single or bare or "")


def is_deployed(manifest: str) -> bool:
    return bool(re.search(r"^workloadId:", manifest, flags=re.MULTILINE))


def set_name(manifest: str, name: str) -> str:
    """``manifest`` with ``name`` as the workload's and the artifact's name, in place of the template's."""
    # A JSON string is a valid YAML one, so a name such as `yes` or `42` stays a string.
    quoted = json.dumps(name, ensure_ascii=False)
    return re.sub(
        rf"^( *name:) ([\"']?){TEMPLATE_NAME}\2(?={LINE_END})",
        lambda m: f"{m[1]} {quoted}",
        manifest,
        flags=re.MULTILINE,
    )


def stack_name(kind: str, name: str) -> str:
    """The ``kind`` (dev or prod) stack of the agent called ``name``."""
    if override := os.environ.get(VARIABLES[kind]):
        return override
    if name in ("", TEMPLATE_NAME):
        raise SystemExit("infra: the agent has no name yet. Set AGENT_NAME in .env, then run `task start`.")
    # Pulumi allows only these characters.
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-")
    if not slug:
        raise SystemExit(f"infra: the agent's name needs Latin letters or digits for its Pulumi stacks, not {name!r}.")
    return f"{slug}-{kind}"


def pulumi(*args: str) -> subprocess.CompletedProcess[str]:
    """Run pulumi in infra/. Its errors go to the terminal."""
    # A local backend needs the passphrase variable set, even if empty.
    env = {"PULUMI_CONFIG_PASSPHRASE": "", "PULUMI_SKIP_UPDATE_CHECK": "1", **os.environ}
    return subprocess.run(["pulumi", *args, "--non-interactive"], cwd=INFRA, env=env, stdout=subprocess.PIPE, text=True)


def start() -> None:
    """Name a new agent. Creating both its stacks here is what proves that no other agent has the name."""
    # Bytes, so the file keeps its line endings on Windows.
    manifest = MANIFEST.read_bytes().decode("utf-8")
    name = os.environ.get("AGENT_NAME", "").strip()
    committed = agent_name(manifest)
    if committed not in ("", TEMPLATE_NAME, name) and name:
        raise SystemExit(
            f"infra: this is the agent {committed} (`name` in .datarobot.yaml), but AGENT_NAME in .env is {name}.\n"
            f"Set AGENT_NAME={committed} in .env and run `task start` again. For a new agent, start from the template."
        )
    if committed != TEMPLATE_NAME or is_deployed(manifest) or name in ("", TEMPLATE_NAME):
        return
    created: list[str] = []
    for kind, variable in VARIABLES.items():
        if os.environ.get(variable):
            continue
        stack = stack_name(kind, name)
        if pulumi("stack", "init", stack, "--no-select").returncode:
            # Still empty, and left behind they would block the next try.
            for other in created:
                pulumi("stack", "rm", other, "--yes")
            raise SystemExit(
                f"infra: could not create the Pulumi stack {stack}, see the error above. If it already exists, another\n"
                "agent has this name: change AGENT_NAME in .env and run `task start` again. If it is this agent's own,\n"
                f"write {name} in place of {TEMPLATE_NAME} in .datarobot.yaml."
            )
        created.append(stack)
    MANIFEST.write_bytes(set_name(manifest, name).encode("utf-8"))
    print(f"named the agent {name} in .datarobot.yaml")


def select(kind: str) -> str:
    stack = stack_name(kind, agent_name(MANIFEST.read_text(encoding="utf-8")))
    if code := pulumi("stack", "select", stack, "--create").returncode:
        raise SystemExit(code)
    return stack


def up(kind: str) -> str:
    """``select``, but never a new stack for a deployed agent: it would move to an empty memory space, and its chats
    would seem lost."""
    manifest = MANIFEST.read_text(encoding="utf-8")
    if kind == "dev" or not is_deployed(manifest):
        return select(kind)
    stack = stack_name(kind, agent_name(manifest))
    if pulumi("stack", "select", stack).returncode:
        raise SystemExit(
            f"infra: could not select the Pulumi stack {stack}, see the error above. The agent is deployed (.datarobot.yaml\n"
            "has its workloadId), so the stack with its chats should exist. Log in to the Pulumi account that has it, or set\n"
            f"INFRA_STACK in .env to its name. To go on without the chats, run `pulumi stack init {stack}` in infra/."
        )
    return stack


def exports() -> str:
    # Imported here: it needs the pulumi package, and `start` runs before the install.
    from stack_outputs import shell_exports

    name = agent_name(MANIFEST.read_text(encoding="utf-8"))
    stack = stack_name("prod", name)
    # JSON, not `--shell`, which prints PowerShell on Windows.
    done = pulumi("stack", "output", "--json", "--stack", stack)
    if done.returncode:
        raise SystemExit(done.returncode)
    outputs = json.loads(done.stdout)
    if not outputs:
        raise SystemExit(f"infra: the stack {stack} is empty. Run `task deploy` first.")
    # The committed name, since a CI deploy has no .env. The UI shows it.
    return shell_exports({**outputs, "AGENT_NAME": "" if name == TEMPLATE_NAME else name})


if __name__ == "__main__":
    # Windows would write \r\n, and Task's shell leaves the \r in the stack name. Its default encoding fails on some names.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(newline="\n", encoding="utf-8")
    match sys.argv[1:]:
        case ["start"]:
            start()
        case ["select", "dev" | "prod" as kind]:
            print(select(kind))
        case ["up", "dev" | "prod" as kind]:
            print(up(kind))
        case ["exports"]:
            sys.stdout.write(exports())
        case _:
            raise SystemExit("usage: stack.py start, stack.py select|up dev|prod, or stack.py exports")
