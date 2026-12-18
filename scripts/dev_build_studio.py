#!/usr/bin/env python
"""Build Studio (`dr build-studio`, the xp dashboard) for `task dev`, on the dev use case.

Run from the repo root with .env loaded: Analyze trace runs .venv/bin/tensile from here.
It never fails `task dev`: if Build Studio can't start, it says why and exits 0, so the
backend and the frontend keep running.

    DEV_BUILD_STUDIO=false   don't start it
    BUILD_STUDIO_PORT        its port (default 8090)
    DATAROBOT_USE_CASE_ID    the entity it watches (written to .env by `task infra:up:dev`)

Python (run with `uv run`), not bash, so `task dev` starts Build Studio on Windows too.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from os import environ


def _leading_int(part: str) -> int:
    """The leading integer of a dotted-version part, like awk's `+ 0` (0 when there is none)."""
    match = re.match(r"\d+", part)
    return int(match.group()) if match else 0


def _version_lt(a: str, b: str) -> bool:
    """a < b, compared numerically by dotted part; a missing part counts as 0."""
    pa, pb = a.split("."), b.split(".")
    for i in range(max(len(pa), len(pb))):
        xa = _leading_int(pa[i]) if i < len(pa) else 0
        xb = _leading_int(pb[i]) if i < len(pb) else 0
        if xa != xb:
            return xa < xb
    return False


def _dr_output(dr: str, *args: str) -> str:
    """dr's stdout (its stderr dropped), or "" when it cannot run."""
    try:
        done = subprocess.run([dr, *args], capture_output=True, text=True, check=False)
    except OSError:
        return ""
    return done.stdout


def main() -> int:
    dev = environ.get("DEV_BUILD_STUDIO", "")
    if (dev or "true").lower() in {"false", "0", "no", "off"}:
        print(f"dev:build-studio: off (DEV_BUILD_STUDIO={dev}).")
        return 0

    dr = shutil.which("dr")
    if dr is None:
        print("dev:build-studio: skipped: the dr CLI is not on PATH.")
        return 0

    # An older dr answers `build-studio --help` with its root help, and exits 0.
    if "dr build-studio" not in _dr_output(dr, "--skip-plugin-update-check", "build-studio", "--help"):
        print("dev:build-studio: skipped: Build Studio needs dr 0.19.0 or later (`dr self version`; `dr self update`).")
        return 0

    # --skip-plugin-update-check keeps dr from prompting (nothing can answer here), so an xp
    # installed earlier is never moved forward. Analyze trace is on by default from xp 2.5.0
    # (Assist from 2.3.0); older ones start without it.
    xp_version = "".join(_dr_output(dr, "--skip-plugin-update-check", "plugin", "version", "xp").split())
    if xp_version and _version_lt(xp_version, "2.5.0"):
        print(
            f"dev:build-studio: WARNING: the xp plugin is {xp_version}; Analyze trace needs 2.5.0 or later. "
            "Run `dr plugin update xp`, then restart `task dev`."
        )

    entity: list[str] = []
    use_case = environ.get("DATAROBOT_USE_CASE_ID", "")
    if use_case:
        entity = ["--entity-type", "use_case", "--entity-id", use_case]
    else:
        print(
            "dev:build-studio: no DATAROBOT_USE_CASE_ID in .env (run `task infra:up:dev`); "
            "pick an entity in Build Studio."
        )

    port = environ.get("BUILD_STUDIO_PORT") or "8090"
    print(f"dev:build-studio: Build Studio on http://localhost:{port}")
    sys.stdout.flush()

    # --yes: install the xp and opencode plugins if they're missing (nothing can answer a prompt here).
    command = [dr, "--skip-plugin-update-check", "build-studio", "--yes", *entity, "--port", port, "--plain-output"]
    status = subprocess.run(command, check=False).returncode
    if status != 0:
        print(
            f"dev:build-studio: Build Studio exited with status {status} "
            f"(port {port} in use? `dr auth check`?); the app keeps running."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
