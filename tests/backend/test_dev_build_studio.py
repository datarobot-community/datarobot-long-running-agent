"""scripts/dev-build-studio.sh (`task dev`'s Build Studio) against a fake `dr`, and its Taskfile wiring."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "dev-build-studio.sh"

# Records its arguments; answers `build-studio --help` like dr 0.19.0+ (FAKE_DR_OLD: like an
# older dr, which prints its root help and exits 0) and `plugin version xp` with FAKE_XP
# (unset: not installed); exits FAKE_DR_STATUS when run.
FAKE_DR = """#!/bin/sh
if [ "$2" = "plugin" ]; then
  if [ -n "${FAKE_XP:-}" ]; then echo "$FAKE_XP"; exit 0; fi
  echo 'Error: plugin "xp" not found' >&2; exit 1
fi
if [ "$3" = "--help" ]; then
  if [ -n "${FAKE_DR_OLD:-}" ]; then echo "Usage: dr [command]"; else echo "Usage: dr build-studio [flags]"; fi
  exit 0
fi
echo "$@" > "$FAKE_DR_ARGS"
exit "${FAKE_DR_STATUS:-0}"
"""

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


@pytest.fixture
def run(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    dr = bin_dir / "dr"
    dr.write_text(FAKE_DR)
    dr.chmod(0o755)
    args_file = tmp_path / "args"

    def run(**env: str) -> tuple[subprocess.CompletedProcess[str], list[str] | None]:
        full = {
            "PATH": f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
            "HOME": str(tmp_path),
            "FAKE_DR_ARGS": str(args_file),
            **env,
        }
        result = subprocess.run(["bash", str(SCRIPT)], env=full, capture_output=True, text=True, timeout=30)
        args = args_file.read_text().split() if args_file.exists() else None
        return result, args

    return run


def test_starts_on_the_dev_use_case(run):
    result, args = run(DATAROBOT_USE_CASE_ID="uc123")
    assert result.returncode == 0, result.stdout + result.stderr
    assert args == [
        "--skip-plugin-update-check",
        "build-studio",
        "--yes",
        "--entity-type",
        "use_case",
        "--entity-id",
        "uc123",
        "--port",
        "8090",
        "--plain-output",
    ]


def test_port(run):
    _, args = run(DATAROBOT_USE_CASE_ID="uc123", BUILD_STUDIO_PORT="9001")
    assert args is not None and args[args.index("--port") + 1] == "9001"


def test_without_a_use_case_starts_on_the_picker(run):
    result, args = run(DATAROBOT_USE_CASE_ID="")
    assert result.returncode == 0
    assert args is not None and "--entity-id" not in args and "--entity-type" not in args
    assert "no DATAROBOT_USE_CASE_ID" in result.stdout


def test_older_dr_is_skipped(run):
    result, args = run(DATAROBOT_USE_CASE_ID="uc123", FAKE_DR_OLD="1")
    assert result.returncode == 0
    assert args is None
    assert "needs dr 0.19.0 or later" in result.stdout


@pytest.mark.parametrize(("xp", "warned"), [("2.1.0", True), ("2.4.9", True), ("2.5.0", False), ("2.10.1", False)])
def test_warns_on_an_xp_without_analyze_trace(run, xp, warned):
    result, args = run(DATAROBOT_USE_CASE_ID="uc123", FAKE_XP=xp)
    assert result.returncode == 0
    assert args is not None  # starts either way
    assert ("dr plugin update xp" in result.stdout) is warned


def test_no_warning_before_xp_is_installed(run):
    # --yes installs the latest.
    result, args = run(DATAROBOT_USE_CASE_ID="uc123")
    assert args is not None
    assert "WARNING" not in result.stdout


@pytest.mark.parametrize("value", ["false", "0", "FALSE"])
def test_switched_off(run, value):
    result, args = run(DATAROBOT_USE_CASE_ID="uc123", DEV_BUILD_STUDIO=value)
    assert result.returncode == 0
    assert args is None
    assert "off" in result.stdout


def test_a_failing_build_studio_does_not_fail_task_dev(run):
    result, args = run(DATAROBOT_USE_CASE_ID="uc123", FAKE_DR_STATUS="1")
    assert result.returncode == 0
    assert args is not None
    assert "exited with status 1" in result.stdout


def test_task_dev_starts_build_studio():
    tasks = yaml.safe_load((ROOT / "Taskfile.yml").read_text())["tasks"]
    assert "dev:build-studio" in tasks["dev"]["deps"]
    assert tasks["dev:build-studio"]["dotenv"] == [".env"]
    assert tasks["dev:build-studio"]["cmds"] == ["./scripts/dev-build-studio.sh"]
