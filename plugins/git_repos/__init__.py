"""Git repos plugin: a ``clone_repo`` tool and a read-only, per-caller ``/repos/`` route.

``clone_repo("owner/name", ref?)`` makes a shallow clone into ``git_repos.dir``; the agent and its
declarative subagents then read it with ``ls``/``read_file``/``glob``/``grep`` under
``/repos/<owner>/<name>@<sha12>/`` (one path per commit, so the returned sha pins what is
there). Each caller sees only their own clones; writes are refused.

Configuration is the ``git_repos`` section of workflow.yaml (``Config``); keys and env vars: README.md.

Glue only; mechanics are ``gitcmd`` (git runner, token handling, redaction, limits), ``cache``
(per-caller layout, fetch, checkout) and ``tools``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from pydantic import Field

from core.config import Section, env
from core.credentials import CredentialSpec
from core.hooks import PluginContext, hookimpl

if TYPE_CHECKING:
    from collections.abc import Callable

    from langchain_core.tools import BaseTool

    from .cache import RepoCache

ROUTE = "/repos/"


class Config(Section):
    """The ``git_repos`` section of workflow.yaml."""

    allowed: list[str] = Field(  # owner/name globs to clone
        ["datarobot-oss/datarobot-agent-skills", "datarobot-oss/cli"],
        min_length=1,
        json_schema_extra=env("REPOS_ALLOWED"),
    )
    # The credential: CredentialSpec("token", provider), resolved through the chain.
    provider: str = Field("github", min_length=1, json_schema_extra=env("REPOS_PROVIDER"))
    base_url: str = Field("https://github.com", json_schema_extra=env("REPOS_BASE_URL"))
    dir: str | None = Field(None, json_schema_extra=env("REPOS_DIR"))  # default: $TMPDIR/agent-repos
    timeout: float = Field(120.0, gt=0, json_schema_extra=env("REPOS_TIMEOUT"))  # seconds per git call
    max_mb: float = Field(500.0, gt=0, json_schema_extra=env("REPOS_MAX_MB"))  # per repo
    max_file_mb: float = Field(1.0, gt=0, json_schema_extra=env("REPOS_MAX_FILE_MB"))  # larger files aren't fetched


class GitReposPlugin:
    name = "git_repos"
    config_model = Config

    def __init__(self) -> None:
        self.spec: CredentialSpec | None = None
        self.repos_dir: Path | None = None
        self._cache: RepoCache | None = None
        self._backends: dict[str, Any] = {}
        self._read_only: Any = None

    def setup(self, section: Config) -> RepoCache:
        """The repo cache and the credential spec, from ``section`` (built once; validates the base
        URL)."""
        if self._cache is None:
            from .cache import RepoCache

            self.spec = self.spec or CredentialSpec("token", section.provider)
            self.repos_dir = Path(section.dir or Path(tempfile.gettempdir()) / "agent-repos")
            self._cache = RepoCache(
                self.repos_dir,
                base_url=section.base_url,
                timeout=section.timeout,
                max_bytes=int(section.max_mb * 1024 * 1024),
                max_file_bytes=int(section.max_file_mb * 1024 * 1024),
            )
        return self._cache

    @property
    def cache(self) -> RepoCache:
        if self._cache is None:
            raise RuntimeError("git_repos: the repo cache is built by the plugin's hooks")
        return self._cache

    @hookimpl
    def agent_tools(self, context: PluginContext) -> list[BaseTool]:
        from .tools import make_clone_repo

        section = context.settings.git_repos
        cache = self.setup(section)
        return [make_clone_repo(cache, cast(CredentialSpec, self.spec), section.allowed, ROUTE)]

    @hookimpl
    def agent_backend_routes(self, context: PluginContext) -> dict[str, Callable[[Any], Any]]:
        self.setup(context.settings.git_repos)  # validates the configuration at startup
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
    return GitReposPlugin()
