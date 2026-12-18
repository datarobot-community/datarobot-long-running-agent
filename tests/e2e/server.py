"""A test's own server: a uvicorn app on a free port, returned once its /health answers."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import httpx


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(app: str, port: int, log: Path, env: Mapping[str, str] | None = None) -> subprocess.Popen:
    with log.open("a") as out:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", app, "--port", str(port)],
            stdout=out,
            stderr=subprocess.STDOUT,
            env={**os.environ, **(env or {})},
        )
    try:
        deadline = time.monotonic() + 60
        while True:
            assert proc.poll() is None, f"{app} exited:\n{log.read_text()[-2000:]}"
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                    return proc
            except httpx.TransportError:
                pass
            assert time.monotonic() < deadline, f"{app} did not start in 60s"
            time.sleep(0.5)
    except BaseException:
        stop(proc)
        raise


def stop(proc: subprocess.Popen) -> None:
    # A shutdown first, so the server flushes what it batches (spans); a kill only if it hangs.
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(10)
