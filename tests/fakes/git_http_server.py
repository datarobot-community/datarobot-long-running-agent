"""A local smart-HTTP git server for the git_repos tests: ``git http-backend`` (CGI) behind a
small Basic-auth handler on ``127.0.0.1:<random port>``.

Only ``x-access-token:<token>`` (the form the plugin sends) is accepted; anything else gets a
401 with ``WWW-Authenticate``. Every request is recorded (path, query, whether it carried
valid auth). ``slow`` delays every response; ``status_override`` answers every request (the
first ``overrides`` when set) with that status and ``override_body`` (a ``remote:``-style
message, like GitHub's).
"""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

import pytest

TOKEN = "ghp_TestToken0123456789abcdefSECRET"
GIT = shutil.which("git")

# A git environment for the test's own setup commands: no user/system config, fixed identity.
SETUP_ENV = {
    "PATH": os.environ.get("PATH", os.defpath),
    "HOME": "/nonexistent",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}


def git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, env=SETUP_ENV, check=True, capture_output=True, text=True).stdout


def http_backend() -> str:
    return str(Path(git("--exec-path").strip()) / "git-http-backend")


@dataclass
class Request:
    method: str
    path: str
    query: str
    authed: bool
    authorization: str | None


@dataclass
class GitServer:
    root: Path
    token: str | None = TOKEN
    public: set[str] = field(default_factory=set)  # owner/name served without a token
    requests: list[Request] = field(default_factory=list)
    slow: float = 0.0
    status_override: int | None = None
    override_body: str = ""
    overrides: int | None = None
    httpd: ThreadingHTTPServer | None = None

    @property
    def url(self) -> str:
        assert self.httpd is not None, "not started"
        host, port = cast(tuple[str, int], self.httpd.server_address[:2])
        return f"http://{host}:{port}"

    def upload_packs(self, *, authed: bool | None = True) -> list[Request]:
        """Requests that fetched (``info/refs?service=git-upload-pack`` or the POST)."""
        return [
            r
            for r in self.requests
            if "git-upload-pack" in (r.path + r.query) and (authed is None or r.authed == authed)
        ]


def _read_body(handler: BaseHTTPRequestHandler) -> bytes:
    if handler.headers.get("Transfer-Encoding", "").lower() == "chunked":
        chunks: list[bytes] = []
        while True:
            size = int(handler.rfile.readline().split(b";")[0].strip() or b"0", 16)
            if size == 0:
                while handler.rfile.readline() not in (b"\r\n", b"\n", b""):  # trailers
                    pass
                return b"".join(chunks)
            chunks.append(handler.rfile.read(size))
            handler.rfile.readline()  # CRLF after the chunk
    length = int(handler.headers.get("Content-Length") or 0)
    return handler.rfile.read(length) if length else b""


def _handler(server: GitServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"  # one response per connection: no Content-Length needed

        def log_message(self, format: str, *args: Any) -> None:  # quiet
            pass

        def _authed(self) -> bool:
            if server.token is None:
                return False
            expected = "Basic " + base64.b64encode(f"x-access-token:{server.token}".encode()).decode()
            return self.headers.get("Authorization") == expected

        def _handle(self) -> None:
            parts = urlsplit(self.path)
            authed = self._authed()
            server.requests.append(
                Request(self.command, parts.path, parts.query, authed, self.headers.get("Authorization"))
            )
            body = _read_body(self) if self.command == "POST" else b""
            if server.slow:
                time.sleep(server.slow)
            if server.status_override is not None and server.overrides != 0:
                if server.overrides is not None:
                    server.overrides -= 1
                self.send_response(server.status_override)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(server.override_body.encode())
                return
            if not authed and not any(parts.path.startswith(f"/{name}") for name in server.public):
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="test"')
                self.end_headers()
                return
            env = {
                "PATH": os.environ.get("PATH", os.defpath),
                "GIT_PROJECT_ROOT": str(server.root),
                "GIT_HTTP_EXPORT_ALL": "1",
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
                "PATH_INFO": parts.path,
                "QUERY_STRING": parts.query,
                "REQUEST_METHOD": self.command,
                "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                "CONTENT_LENGTH": str(len(body)),
                "REMOTE_USER": "x-access-token",
                "REMOTE_ADDR": "127.0.0.1",
            }
            if encoding := self.headers.get("Content-Encoding"):
                env["HTTP_CONTENT_ENCODING"] = encoding
            if protocol := self.headers.get("Git-Protocol"):
                env["HTTP_GIT_PROTOCOL"] = protocol
            proc = subprocess.Popen([http_backend()], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            stdin, stdout = proc.stdin, proc.stdout
            assert stdin is not None and stdout is not None
            writer = threading.Thread(target=lambda: (stdin.write(body), stdin.close()), daemon=True)
            writer.start()
            status, headers = 200, []
            while (line := stdout.readline().rstrip(b"\r\n")) != b"":
                name, _, value = line.decode("latin-1").partition(":")
                if name.lower() == "status":
                    status = int(value.strip().split()[0])
                else:
                    headers.append((name, value.strip()))
            self.send_response(status)
            for name, value in headers:
                self.send_header(name, value)
            self.end_headers()
            while chunk := stdout.read(65536):  # streamed: large packs don't sit in memory
                self.wfile.write(chunk)
            proc.wait()
            writer.join(5)

        do_GET = do_POST = _handle

    return Handler


def make_repo(
    root: Path, full_name: str, files: dict[str, str | bytes] | None = None, *, symlinks: bool = True
) -> Path:
    """A bare repo served at ``<url>/<owner>/<name>.git`` plus its source working copy
    (``root/_src/<owner>/<name>``; ``commit`` adds to it and pushes). The first commit has
    ``README.md`` with "needle", and, with ``symlinks``, links to ``/etc/passwd`` and ``../../x``."""
    src = root / "_src" / full_name
    src.mkdir(parents=True)
    git("init", "-q", "-b", "main", cwd=src)
    git("config", "core.symlinks", "true", cwd=src)
    git("init", "-q", "--bare", "-b", "main", str(root / f"{full_name}.git"))
    git("config", "uploadpack.allowAnySHA1InWant", "true", cwd=root / f"{full_name}.git")
    git("config", "uploadpack.allowFilter", "true", cwd=root / f"{full_name}.git")
    content = {"README.md": "# widgets\nthere is a needle here\n", "src/app.py": "print('hello')\n", **(files or {})}
    if symlinks:
        os.symlink("/etc/passwd", src / "passwd-link")
        os.symlink("../../x", src / "up-link")
    commit(root, full_name, content, "initial")
    return src


def commit(root: Path, full_name: str, files: dict[str, str | bytes], message: str = "change") -> str:
    """Write ``files`` into the source copy, commit, push to the served repo; the new sha."""
    src = root / "_src" / full_name
    for name, data in files.items():
        path = src / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
    git("add", "-A", cwd=src)
    git("commit", "-q", "-m", message, cwd=src)
    git("push", "-q", str(root / f"{full_name}.git"), "HEAD:main", cwd=src)
    return git("rev-parse", "HEAD", cwd=src).strip()


def branch(root: Path, full_name: str, name: str, files: dict[str, str | bytes]) -> str:
    """Commit ``files`` on a new branch ``name`` off ``main`` and push it; the new sha
    (``main`` and the source copy's checkout are unchanged)."""
    src = root / "_src" / full_name
    git("checkout", "-q", "-b", name, cwd=src)
    try:
        for file, data in files.items():
            (src / file).write_bytes(data if isinstance(data, bytes) else data.encode())
        git("add", "-A", cwd=src)
        git("commit", "-q", "-m", name, cwd=src)
        git("push", "-q", str(root / f"{full_name}.git"), f"HEAD:{name}", cwd=src)
        return git("rev-parse", "HEAD", cwd=src).strip()
    finally:
        git("checkout", "-q", "main", cwd=src)


def head(root: Path, full_name: str, ref: str = "main") -> str:
    """The served repo's sha for ``ref``."""
    return git("--git-dir", str(root / f"{full_name}.git"), "rev-parse", ref).strip()


@pytest.fixture
def git_server(tmp_path_factory):
    if GIT is None:
        pytest.skip("git is not installed")
    root = tmp_path_factory.mktemp("served")
    server = GitServer(root)
    server.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _handler(server))
    server.httpd.daemon_threads = True
    thread = threading.Thread(target=server.httpd.serve_forever, daemon=True)
    thread.start()
    make_repo(root, "acme/widgets")
    yield server
    server.httpd.shutdown()
    server.httpd.server_close()
