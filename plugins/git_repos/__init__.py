"""Git repos plugin: a ``clone_repo`` tool and a read-only, per-caller ``/repos/`` route.

``clone_repo("owner/name", ref?)`` makes a shallow clone into ``REPOS_DIR``; the agent and its
declarative subagents then read it with ``ls``/``read_file``/``glob``/``grep`` under
``/repos/<owner>/<name>@<sha12>/`` (one path per commit, so the returned sha pins what is
there). Each caller sees only their own clones; writes are refused.

Configuration:

- ``REPOS_ALLOWED``: comma-separated ``owner/name`` globs (``acme/*``). Required: ``plugin()``
  fails without it.
- ``REPOS_PROVIDER`` (``github``): the credential, ``CredentialSpec("token", provider)``,
  resolved through the chain (``env``: ``GITHUB_ACCESS_TOKEN``; ``platform_oauth`` later).
- ``REPOS_BASE_URL`` (``https://github.com``), ``REPOS_DIR`` (``$TMPDIR/agent-repos``),
  ``REPOS_TIMEOUT`` (120 s per git call), ``REPOS_MAX_MB`` (500 per repo).

Glue only; mechanics are ``gitcmd`` (git runner, token handling, redaction, limits), ``cache``
(per-caller layout, fetch, checkout) and ``tools``.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.config import parse_list
from core.credentials import CredentialSpec
from core.hooks import PluginContext, hookimpl

if TYPE_CHECKING:
    from collections.abc import Callable

    from langchain_core.tools import BaseTool

    from .cache import RepoCache

ROUTE = "/repos/"


class GitReposPlugin:
    name = "git_repos"

    def __init__(
        self,
        *,
        allowed: str | None = None,
        repos_dir: str | os.PathLike[str] | None = None,
        provider: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_mb: float | None = None,
        git_bin: str = "git",
    ) -> None:
        env = os.environ
        self.allowed = parse_list(allowed if allowed is not None else env.get("REPOS_ALLOWED", ""))
        self.repos_dir = Path(repos_dir or env.get("REPOS_DIR") or Path(tempfile.gettempdir()) / "agent-repos")
        self.spec = CredentialSpec("token", provider or env.get("REPOS_PROVIDER") or "github")
        self.base_url = base_url or env.get("REPOS_BASE_URL") or "https://github.com"
        self.timeout = timeout if timeout is not None else float(env.get("REPOS_TIMEOUT") or 120)
        self.max_bytes = int((max_mb if max_mb is not None else float(env.get("REPOS_MAX_MB") or 500)) * 1024 * 1024)
        self.git_bin = git_bin
        self._cache: RepoCache | None = None
        self._backends: dict[str, Any] = {}
        self._read_only: Any = None

    @property
    def cache(self):
        """The repo cache (built once; validates ``REPOS_BASE_URL``)."""
        if self._cache is None:
            from .cache import RepoCache

            self._cache = RepoCache(
                self.repos_dir,
                base_url=self.base_url,
                timeout=self.timeout,
                max_bytes=self.max_bytes,
                git_bin=self.git_bin,
            )
        return self._cache

    @hookimpl
    def agent_tools(self, context: PluginContext) -> list[BaseTool]:
        from .tools import make_clone_repo

        return [make_clone_repo(self.cache, self.spec, self.allowed, ROUTE)]

    @hookimpl
    def agent_backend_routes(self, context: PluginContext) -> dict[str, Callable[[Any], Any]]:
        self.cache  # noqa: B018 - validate the configuration at startup
        self._read_only = context.read_only_backend
        return {ROUTE: self.route}

    def route(self, runtime: Any) -> Any:
        """The caller's clones as a read-only backend, or ``None`` (no runtime, no caller, or
        no clone yet). Never clones, never creates a directory."""
        caller = getattr(getattr(runtime, "context", None), "caller", None) if runtime is not None else None
        if caller is None:
            return None
        root = self.cache.root_for(caller.scope)
        if root is None:
            self._backends.pop(caller.scope, None)  # its clones were removed (a failed fetch)
            return None
        backend = self._backends.get(caller.scope)
        if backend is None or backend.cwd != root.resolve():
            backend = self._backends[caller.scope] = self._read_only(root_dir=root, virtual_mode=True)
        return backend


def plugin() -> GitReposPlugin:
    """The plugin object ``PLUGINS=git_repos`` loads (``backend.extensions.load_plugins``)."""
    plugin = GitReposPlugin()
    if not plugin.allowed:
        raise ValueError("git_repos needs REPOS_ALLOWED, a comma list of owner/name globs such as my-org/*")
    return plugin
