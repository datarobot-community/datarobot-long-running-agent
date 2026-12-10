"""Async git runner: per-process auth config, a scrubbed environment, redaction and limits.

The token reaches git only through the child's environment, as ``GIT_CONFIG_COUNT`` /
``GIT_CONFIG_KEY_<n>`` / ``GIT_CONFIG_VALUE_<n>`` entries (an ``http.<base url>.extraHeader``
scoped to the configured host). It is never in argv (``ps``), the remote URL or any config
file, and it is redacted from everything git prints before that reaches logs, traces or the
model. Residual exposure: while git runs, its environment (and that of its
``git-remote-https`` child) is readable by the same uid via ``/proc/<pid>/environ``.

The environment is built from scratch, not inherited: ``GIT_TRACE*``, ``GIT_CURL_VERBOSE``,
``GIT_ASKPASS``, credential helpers, the user's and the system's git config and the app's own
secrets (``DATAROBOT_API_TOKEN``) never reach git.

Every run is bounded: a timeout, and optionally a size watchdog on how much a directory
grows while git runs (polled off the event loop). Either one kills git's whole process group (git runs in its own session),
so ``git-remote-https``, which holds the token in its environment, dies too.

Mechanics: imports only the standard library.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import ipaddress
import logging
import os
import re
import signal
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal
from urllib.parse import quote, urlsplit, urlunsplit

logger = logging.getLogger(__name__)

ErrorKind = Literal[
    "auth", "not_found", "forbidden", "rate_limited", "transient", "timeout", "too_large", "invalid", "failed"
]
# A dropped or refused connection (``RPC failed; curl``: no HTTP status) or a gateway status: the
# failures RetryTransport retries. Output naming another status is judged by it first (``classify``).
_TRANSIENT = (
    "could not resolve host",
    "could not resolve proxy",
    "failed to connect",
    "connect tunnel failed",
    "connection reset",
    "connection timed out",
    "empty reply from server",
    "early eof",
    "rpc failed; curl",
    "returned error: 502",
    "returned error: 503",
    "returned error: 504",
)

_STATUS = re.compile(r"returned error: (\d{3})")

# Proxy and CA settings git needs to reach the host on some networks: the only variables
# passed through from the app's environment (besides PATH).
PASSTHROUGH_ENV = (
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "http_proxy",
    "NO_PROXY",
    "no_proxy",
    "ALL_PROXY",
    "all_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "GIT_SSL_CAINFO",
    "GIT_SSL_CAPATH",
    "TMPDIR",
)
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
MAX_MESSAGE = 2000
POLL_SECONDS = 0.5


class GitError(Exception):
    """A git command failed. ``str()`` is safe to show: redacted, git's own fatal/error lines
    only (never ``remote:`` text, which the server controls), at most ``MAX_MESSAGE`` chars."""

    def __init__(self, kind: ErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.retry_reason = retry_reason(kind, message)


def is_loopback(host: str | None) -> bool:
    """Exactly a loopback name or address (``localhost.evil.com`` and ``127.0.0.1.nip.io`` are not)."""
    if not host:
        return False
    if host.lower() in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def normalize_base_url(url: str) -> str:
    """``https://host[:port][/path]`` (or ``http://`` to a loopback host, for tests), with no
    userinfo, query or fragment, as ``scheme://host[:port]/path/`` (trailing slash), the form
    the per-host ``http.<url>.extraHeader`` key matches on. Raises ``ValueError``."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise ValueError("The git base URL must be https://<host>")
    if parts.scheme == "http" and not is_loopback(parts.hostname):
        raise ValueError("The git base URL must use https (plain http only to a loopback host)")
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        raise ValueError("The git base URL must not carry credentials, a query or a fragment")
    path = parts.path.rstrip("/") + "/"
    return urlunsplit((parts.scheme, parts.netloc.lower(), path, "", ""))


def auth_header(token: str) -> str:
    """GitHub accepts a PAT or an OAuth token as Basic ``x-access-token:<token>``."""
    return "Authorization: Basic " + base64.b64encode(f"x-access-token:{token}".encode()).decode()


def secret_forms(token: str | None) -> list[str]:
    """Every spelling of ``token`` git or a server could print."""
    if not token:
        return []
    basic = f"x-access-token:{token}"
    forms = {
        token,
        basic,
        quote(token, safe=""),
        quote(basic, safe=""),
        base64.b64encode(basic.encode()).decode(),
        base64.b64encode(token.encode()).decode(),
        base64.urlsafe_b64encode(basic.encode()).decode(),
    }
    return sorted((f for f in forms if f), key=len, reverse=True)


_AUTH_VALUE = re.compile(r"(?i)(authorization\s*[:=]\s*)[^\r\n]*")
_SCHEME_VALUE = re.compile(r"(?i)\b(basic|bearer|token)\s+[A-Za-z0-9+/=._~-]{8,}")
REDACTED = "[REDACTED]"
_FATAL_NOT_FOUND = re.compile(r"fatal: repository '[^']*' not found")


def redact(text: str, secrets: Iterable[str] = ()) -> str:
    """``text`` with every form of the secrets and any ``Authorization`` value replaced."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, REDACTED)
    text = _AUTH_VALUE.sub(lambda m: m.group(1) + REDACTED, text)
    return _SCHEME_VALUE.sub(lambda m: f"{m.group(1)} {REDACTED}", text)


def summarize(stderr: str, secrets: Iterable[str] = ()) -> str:
    """git's own ``fatal:``/``error:`` lines, redacted and truncated. ``remote:`` lines (and
    anything else the server sent) are dropped: they are server-controlled text that would
    reach the model."""
    lines = [line.strip() for line in stderr.splitlines()]
    own = [line for line in lines if line.startswith(("fatal:", "error:"))]
    text = redact("\n".join(own), secrets) or "git failed"
    return text if len(text) <= MAX_MESSAGE else text[: MAX_MESSAGE - 3] + "..."


def classify(stderr: str) -> ErrorKind:
    """Which failure ``stderr`` (all of it, ``remote:`` lines included) describes.

    ``auth``: the host refused the credential (401, ``Authentication failed``, ``Invalid
    username or token``, a bare 403 with no ``remote:`` explanation): the caller invalidates it.
    ``rate_limited``: the host's rate limit (a 403 or 429 saying so); the caller still has access.
    ``forbidden``: a 403 the server explains (SAML SSO enforcement, OAuth App access
    restrictions, an org blocking fine-grained PATs, ...), which a fresh token would not fix; never ``auth``, or the caller's grant would be dropped (and with it every
    other tool sharing that provider) on each attempt, with reconnecting no help.
    ``not_found``: GitHub answers a valid token without access to a private repo this way.
    ``transient``: ``_TRANSIENT``, judged last, so a refusal or a non-gateway status in the same output wins.
    """
    text = stderr.lower()
    if "rate limit" in text or "returned error: 429" in text:
        return "rate_limited"
    if "saml" in text:
        return "forbidden"
    if "repository not found" in text or "returned error: 404" in text or _FATAL_NOT_FOUND.search(text):
        return "not_found"
    if any(
        s in text
        for s in (
            "returned error: 401",
            "authentication failed",
            "could not read username",
            "invalid username or",
            "could not read password",
        )
    ):
        return "auth"
    if "returned error: 403" in text:
        explained = any(
            line.strip()[len("remote:") :].strip() for line in text.splitlines() if line.strip().startswith("remote:")
        )
        return "forbidden" if explained else "auth"
    if any(status not in ("502", "503", "504") for status in _STATUS.findall(text)):
        return "failed"
    if any(s in text for s in _TRANSIENT):
        return "transient"
    return "failed"


def retry_reason(kind: ErrorKind, message: str) -> str | None:
    """Why a failure is worth retrying, as RetryTransport would retry it: a transient one (its status,
    else ``connection``) or a 429. None for the rest, a 403 rate limit included: it resets in minutes."""
    if kind == "rate_limited" and "error: 429" in message:
        return "429"
    if kind != "transient":
        return None
    status = _STATUS.search(message)
    reason: str = status[1] if status else "connection"
    return reason


def config_entries(base_url: str, token: str | None) -> list[tuple[str, str]]:
    """The ``-c``-equivalent settings every git call runs with (passed through the environment)."""
    entries = [
        ("credential.helper", ""),
        ("http.followRedirects", "false"),
        ("core.symlinks", "false"),  # a link in the repo is checked out as a file holding its target
        ("core.hooksPath", os.devnull),
        ("core.fsmonitor", "false"),
        ("protocol.allow", "never"),
        ("protocol.https.allow", "always"),
        ("advice.detachedHead", "false"),
        # No background maintenance: a detached child would outlive the call with the token.
        ("gc.auto", "0"),
        ("maintenance.auto", "false"),
        ("fetch.writeCommitGraph", "false"),
    ]
    if urlsplit(base_url).scheme == "http":  # normalize_base_url allowed it: loopback only
        entries.append(("protocol.http.allow", "always"))
    if token:
        entries.append((f"http.{base_url}.extraHeader", auth_header(token)))
    return entries


def git_env(home: Path, base_url: str, token: str | None, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = {k: os.environ[k] for k in PASSTHROUGH_ENV if os.environ.get(k)}
    env |= {
        "PATH": os.environ.get("PATH") or os.defpath,
        "HOME": str(home),
        "LANG": "C",
        "LC_ALL": "C",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_NO_LAZY_FETCH": "1",  # see cache.py: filtered-out files stay out
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
    }
    entries = config_entries(base_url, token)
    env["GIT_CONFIG_COUNT"] = str(len(entries))
    for i, (key, value) in enumerate(entries):
        env[f"GIT_CONFIG_KEY_{i}"] = key
        env[f"GIT_CONFIG_VALUE_{i}"] = value
    env.update(extra or ())
    return env


def dir_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(root, name)).st_size
    return total


def _kill_group(proc: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)


async def _watch_size(path: Path, max_bytes: int) -> None:
    """Return once ``path`` has grown by more than ``max_bytes`` since the watch started."""
    start = await asyncio.to_thread(dir_size, path)
    while True:
        await asyncio.sleep(POLL_SECONDS)
        if await asyncio.to_thread(dir_size, path) - start > max_bytes:
            return


# Git's own progress lines (``--progress``); server ``remote:`` text never matches.
_PROGRESS = re.compile(r"^(Enumerating|Counting|Compressing|Receiving|Resolving|Updating files)\b")
PROGRESS_EVERY = 0.5  # seconds between two progress reports


async def _read_stderr(
    stream: asyncio.StreamReader, on_progress: Callable[[str], Awaitable[None]], secrets: Iterable[str]
) -> bytes:
    """All of git's stderr; the latest progress line goes to ``on_progress`` at most every
    ``PROGRESS_EVERY`` seconds. Git rewrites a progress line with ``\\r``."""
    chunks, pending, last = [], b"", 0.0
    loop = asyncio.get_running_loop()
    while chunk := await stream.read(4096):
        chunks.append(chunk)
        *lines, pending = re.split(rb"[\r\n]", pending + chunk)
        texts = (b.decode(errors="replace").strip() for b in reversed(lines))
        line = next((t for t in texts if _PROGRESS.match(t)), None)
        if line and loop.time() - last >= PROGRESS_EVERY:
            last = loop.time()
            await on_progress(redact(line, secrets))
    return b"".join(chunks)


async def run_git(
    argv: Sequence[str],
    *,
    home: Path,
    base_url: str,
    token: str | None = None,
    timeout: float = 120.0,
    max_bytes: int | None = None,
    watch: Path | None = None,
    env: Mapping[str, str] | None = None,
    git_bin: str = "git",
    stdin: bytes | None = None,
    on_progress: Callable[[str], Awaitable[None]] | None = None,
) -> str:
    """Run ``git <argv>`` (``stdin`` fed to it) and return its stdout; raise ``GitError`` (redacted) on failure.
    With ``on_progress``, git's progress lines go to it while it runs (pass ``--progress`` in ``argv``).

    ``base_url`` must already be normalized (``normalize_base_url``). ``watch`` is the
    directory whose growth while git runs ``max_bytes`` limits.
    """
    secrets = secret_forms(token)
    if any(s in arg for arg in argv for s in secrets):
        raise ValueError("A credential must never be passed in git's argv")
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    proc = await asyncio.create_subprocess_exec(
        git_bin,
        *argv,
        stdin=asyncio.subprocess.DEVNULL if stdin is None else asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=git_env(home, base_url, token, env),
        start_new_session=True,
    )
    if on_progress is None:
        communicate = asyncio.ensure_future(proc.communicate(stdin))
    else:
        stdout, stderr_stream, stdin_stream = proc.stdout, proc.stderr, proc.stdin
        assert stdout is not None and stderr_stream is not None

        async def feed() -> None:
            if stdin_stream is not None and stdin is not None:
                stdin_stream.write(stdin)
                with contextlib.suppress(ConnectionError):
                    await stdin_stream.drain()
                stdin_stream.close()

        async def streamed() -> tuple[bytes, bytes]:
            out, err, _ = await asyncio.gather(stdout.read(), _read_stderr(stderr_stream, on_progress, secrets), feed())
            await proc.wait()
            return out, err

        communicate = asyncio.ensure_future(streamed())
    watchdog = asyncio.ensure_future(_watch_size(watch, max_bytes)) if watch and max_bytes else None
    try:
        done, _ = await asyncio.wait(
            {communicate, *([watchdog] if watchdog else [])}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
        )
        if communicate not in done:
            _kill_group(proc)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(communicate, 10)
            kind: ErrorKind = "too_large" if watchdog in done else "timeout"
            message = (
                "the repository is larger than the size limit"
                if kind == "too_large"
                else f"git timed out after {timeout:g}s"
            )
            logger.info("git %s: %s", argv[0] if argv else "", message)
            raise GitError(kind, message)
    except asyncio.CancelledError:
        _kill_group(proc)
        raise
    finally:
        if watchdog is not None:
            watchdog.cancel()
    out, err = communicate.result()
    stderr = err.decode(errors="replace")
    if proc.returncode != 0:
        kind = classify(stderr)
        message = summarize(stderr, secrets)
        logger.debug("git %s exited %s (%s): %s", argv[0] if argv else "", proc.returncode, kind, message)
        raise GitError(kind, message)
    return out.decode(errors="replace")
