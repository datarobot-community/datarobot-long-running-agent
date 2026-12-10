"""``RepoCache``: shallow clones of hosted git repositories, one set per caller, on local disk.

Layout under ``root`` (``git_repos.dir``, created 0700)::

    _home/                                  git's HOME (empty; no user config is read)
    _git/<scope hash>/<owner>/<name>/       the git dir (objects, config with the plain URL)
    _git/<scope hash>/<owner>/<name>.lock   cross-process lock for that repo
    _staging/<scope hash>/...               checkouts being built, and trees being retired
    <scope hash>/<owner>/<name>@<sha12>/    a working tree of one commit: what the route shows

A working tree is keyed by commit, so the sha ``ensure`` returns pins what is at the path it
returns: two refs of one repo (``main`` and a release branch, asked for in parallel) get two
paths, and a later call for another ref never changes a tree an earlier call returned. The
working tree has no ``.git``: the git dir (shared by the repo's refs) lives apart, so the
route never exposes git's config, hooks or objects. ``<scope hash>`` is
``sha256(caller scope)[:32]``, so one caller's route root (``root_for(scope)``) never contains
another's trees.

``ensure`` always fetches, so every call authenticates the caller against the host, even when
the tree is cached (a revoked token fails instead of serving the cache). When the host rejects
the caller (``REVOKING``: auth, not found, forbidden) all of that caller's copies of the repo
are removed. Any other failure (a missing ref, a timeout, a 5xx, a rate limit, the size limit,
cancellation) leaves the trees already returned in place, for readers still using them; it
removes only what this call created (staging dirs, a git dir it began). A commit is checked
out into a staging dir and renamed into place, so a tree path exists only once complete.
Calls for one (caller, repo) are serialized in-process (``asyncio.Lock``) and across processes
on the same disk (``fcntl.flock``).

Each fetch is shallow (depth 1) and filtered (``--filter=blob:limit=<max_file_bytes>``): larger
files are never downloaded and are left out of the checkout, which lists only the files the fetch
brought. ``GIT_NO_LAZY_FETCH`` (gitcmd) keeps git from fetching them later.

The cache is per replica and not durable: a restart or another replica clones again. Each
(caller, repo) keeps its ``max_trees`` most recently ensured commits (older trees are
retired); there is no other quota beyond the per-repo ``max_bytes`` (on what one fetch adds,
then on the unpacked tree size before checkout). A git dir only grows (no gc), so one that has
passed ``max_bytes`` is dropped and fetched afresh rather than failing every later fetch.

Mechanics: imports only the standard library, ``gitcmd`` and ``core.retries``.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import fnmatch
import hashlib
import logging
import os
import re
import shutil
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from core.retries import retrying

from .gitcmd import GitError, dir_size, normalize_base_url, run_git

logger = logging.getLogger(__name__)

# GitHub's rules: owner 1-39 of [a-z0-9-], no leading/trailing '-', no '--'; name 1-100 of
# [A-Za-z0-9._-]. Lower-cased (GitHub names are case-insensitive) so one repo has one path.
_OWNER = re.compile(r"[a-z0-9](?:[a-z0-9]|-(?=[a-z0-9])){0,38}")
_NAME = re.compile(r"[a-z0-9._-]{1,100}")
_SHA = re.compile(r"[0-9a-f]{40}")
_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}")
# Failures that mean the host no longer lets this caller read the repo: drop their copies.
REVOKING = frozenset({"auth", "not_found", "forbidden"})


@dataclass(frozen=True)
class RepoRef:
    owner: str
    name: str

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"

    @classmethod
    def parse(cls, text: str) -> RepoRef:
        """``owner/name`` (``.git`` suffix allowed). Raises ``ValueError`` for anything else:
        extra segments, ``.``/``..``, a leading ``-``, ``.lock``, URLs, absolute paths."""
        value = (text or "").strip().lower()
        if value.endswith(".git"):
            value = value[:-4]
        owner, sep, name = value.partition("/")
        if (
            not sep
            or not _OWNER.fullmatch(owner)
            or not _NAME.fullmatch(name)
            or name in {".", ".."}
            or name.startswith("-")
            or name.endswith(".lock")
        ):
            raise ValueError(f"Expected a repository as owner/name, got {text!r}")
        return cls(owner, name)


def validate_ref(ref: str) -> str:
    """A branch, tag or 40-hex commit sha, checked statically (``check_ref_format`` asks git
    too). Raises ``ValueError``; never starts with ``-`` so it can't become an option."""
    ref = (ref or "").strip()
    if _SHA.fullmatch(ref):
        return ref
    bad = (
        not _REF.fullmatch(ref)
        or ".." in ref
        or "//" in ref
        or ref.endswith(("/", ".", ".lock"))
        or any(part.startswith(".") or part.endswith(".lock") for part in ref.split("/"))
    )
    if bad:
        raise ValueError(f"Not a valid branch, tag or commit: {ref!r}")
    return ref


def allowed(repo: RepoRef, globs: Iterable[str]) -> bool:
    """``owner/name`` matches one of ``globs`` (``acme/*``, ``acme/widgets``; ``*`` matches all)."""
    return any(fnmatch.fnmatchcase(repo.full_name, g.strip().lower()) for g in globs if g.strip())


def scope_key(scope: str) -> str:
    return hashlib.sha256(scope.encode()).hexdigest()[:32]


def _remove(*paths: Path) -> None:
    for path in paths:
        if path.is_symlink() or path.is_file():
            path.unlink(missing_ok=True)
        elif path.exists():
            shutil.rmtree(path, ignore_errors=True)


def _clear_stale(git_dir: Path) -> None:
    """Remove what a killed git (timeout, size limit, cancellation) left in ``git_dir``:
    ``*.lock`` files (``shallow.lock``, ``config.lock``, ref locks), which would fail every
    later fetch, and partial packs (``tmp_pack_*``, ``incoming-*``), which would count against
    the size limit forever. Called under the repo lock, so no other git is using ``git_dir``."""
    stale = [*git_dir.glob("*.lock"), *git_dir.glob("objects/pack/tmp_*"), *git_dir.glob("objects/incoming-*")]
    if (git_dir / "refs").is_dir():
        stale += (git_dir / "refs").rglob("*.lock")
    _remove(*stale)


class RepoCache:
    def __init__(
        self,
        root: str | Path,
        *,
        base_url: str = "https://github.com",
        timeout: float = 120.0,
        max_bytes: int = 500 * 1024 * 1024,
        max_file_bytes: int = 1024 * 1024,
        max_trees: int = 4,
        git_bin: str = "git",
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.root = Path(root)
        self.base_url = normalize_base_url(base_url)  # https, or http to loopback only
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.max_file_bytes = max_file_bytes
        self.max_trees = max(1, max_trees)
        self.git_bin = git_bin
        self._sleep = sleep
        self._locks: dict[tuple[str, RepoRef], asyncio.Lock] = {}

    # ── paths ──
    def root_for(self, scope: str) -> Path | None:
        """The caller's route root, or ``None`` when they have no clone. Creates nothing."""
        path = self.root / scope_key(scope)
        return path if path.is_dir() else None

    def tree(self, scope: str, repo: RepoRef, sha: str) -> Path:
        """The working tree of commit ``sha`` (``<name>@<sha12>``; ``@`` is never in a name)."""
        return self.root / scope_key(scope) / repo.owner / f"{repo.name}@{sha[:12]}"

    def trees(self, scope: str, repo: RepoRef) -> list[Path]:
        """Every working tree of ``repo`` the caller has, newest first."""
        parent = self.root / scope_key(scope) / repo.owner
        if not parent.is_dir():
            return []
        found = [p for p in parent.iterdir() if p.name.startswith(f"{repo.name}@") and p.is_dir()]
        return sorted(found, key=lambda p: p.stat().st_mtime_ns, reverse=True)

    def git_dir(self, scope: str, repo: RepoRef) -> Path:
        return self.root / "_git" / scope_key(scope) / repo.owner / repo.name

    def remote_url(self, repo: RepoRef) -> str:
        return f"{self.base_url}{repo.full_name}.git"

    # ── git ──
    async def git(
        self,
        *argv: str,
        token: str | None = None,
        watch: Path | None = None,
        env=None,
        stdin: bytes | None = None,
        on_progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> str:
        return await run_git(
            argv,
            home=self.root / "_home",
            base_url=self.base_url,
            token=token,
            timeout=self.timeout,
            max_bytes=self.max_bytes if watch else None,
            watch=watch,
            env=env,
            git_bin=self.git_bin,
            stdin=stdin,
            on_progress=on_progress,
        )

    async def check_ref_format(self, ref: str) -> None:
        if _SHA.fullmatch(ref):
            return
        try:
            await self.git("check-ref-format", "--allow-onelevel", ref)
        except GitError:
            raise ValueError(f"Not a valid branch, tag or commit: {ref!r}") from None

    @contextlib.asynccontextmanager
    async def _locked(self, scope: str, repo: RepoRef) -> AsyncGenerator[None]:
        lock = self._locks.setdefault((scope, repo), asyncio.Lock())
        async with lock:
            path = self.git_dir(scope, repo).with_name(f"{repo.name}.lock")
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                await asyncio.to_thread(fcntl.flock, fd, fcntl.LOCK_EX)
                yield
            finally:
                os.close(fd)  # releases the flock

    async def ensure(
        self,
        scope: str,
        repo: RepoRef,
        token: str | None,
        ref: str | None = None,
        on_progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> tuple[Path, str]:
        """Fetch ``ref`` (default: the remote HEAD) of ``repo`` for ``scope`` with ``token`` and
        check it out read-only (no ``token``: anonymously); returns (working tree, commit sha). Raises ``GitError``
        (redacted) or ``ValueError`` (a bad ref). ``on_progress`` gets the fetch's progress lines."""
        if ref is not None:
            ref = validate_ref(ref)
            await self.check_ref_format(ref)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        async with self._locked(scope, repo):
            git_dir = self.git_dir(scope, repo)
            fresh = not (git_dir / "HEAD").exists()
            if not fresh:
                _clear_stale(git_dir)
                if await asyncio.to_thread(dir_size, git_dir) > self.max_bytes:
                    fresh = True  # outgrown: refetch rather than fail every call from now on
            try:
                if fresh:
                    _remove(git_dir)
                    await self._init(git_dir, repo)
                await self._fetch(repo, git_dir, ref or "HEAD", token, on_progress)
                sha = (
                    await self.git("--git-dir", str(git_dir), "rev-parse", "--verify", "FETCH_HEAD^{commit}")
                ).strip()
                tree = self.tree(scope, repo, sha)
                if not tree.is_dir():
                    await self._checkout(scope, git_dir, tree, sha, await self._fetched_files(git_dir, sha))
                os.utime(tree)  # newest first for _retire_old
                self._retire_old(scope, repo)
            except GitError as exc:
                if exc.kind in REVOKING:  # never serve a copy the host just refused this caller
                    _remove(git_dir, *self.trees(scope, repo))
                elif fresh:
                    _remove(git_dir)
                else:
                    _clear_stale(git_dir)
                raise
            except BaseException:  # cancelled, or a local error: keep what was already returned
                if fresh:
                    _remove(git_dir)
                raise
            return tree, sha

    async def _fetch(
        self,
        repo: RepoRef,
        git_dir: Path,
        ref: str,
        token: str | None,
        on_progress: Callable[[str], Awaitable[None]] | None,
    ) -> None:
        """``git fetch`` of ``ref``, retried after a fast transient failure or a 429 (``GitError.retry_reason``;
        the repo lock is held)."""

        @retrying(f"git fetch {repo.full_name}", logger, lambda exc: getattr(exc, "retry_reason", None), self._sleep)
        async def fetch() -> None:
            await self.git(
                "--git-dir",
                str(git_dir),
                "fetch",
                *(["--progress"] if on_progress else []),
                "--depth",
                "1",
                f"--filter=blob:limit={self.max_file_bytes}",
                "--no-tags",
                "--no-recurse-submodules",
                "origin",
                "--",
                ref,
                token=token,
                watch=git_dir,
                on_progress=on_progress,
            )

        await fetch()

    async def _init(self, git_dir: Path, repo: RepoRef) -> None:
        git_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        await self.git("init", "-q", "--bare", str(git_dir))
        await self.git("--git-dir", str(git_dir), "config", "core.bare", "false")
        await self.git("--git-dir", str(git_dir), "remote", "add", "origin", self.remote_url(repo))

    async def _fetched_files(self, git_dir: Path, sha: str) -> list[bytes]:
        """The paths of ``sha``'s files that the fetch brought: files over ``max_file_bytes`` were
        filtered out and stay out of the checkout. Refuses a tree whose fetched files add up to
        more than ``max_bytes`` (a small, well compressed pack can expand far beyond it)."""
        sizes: dict[str, int] = {}
        listing = await self.git(
            "--git-dir",
            str(git_dir),
            "cat-file",
            "--batch-all-objects",
            "--batch-check=%(objectname) %(objecttype) %(objectsize)",
        )
        for line in listing.splitlines():
            oid, kind, size = line.split()
            if kind == "blob":
                sizes[oid] = int(size)
        paths: list[bytes] = []
        total = 0
        for entry in (await self.git("--git-dir", str(git_dir), "ls-tree", "-r", "-z", "--full-tree", sha)).split("\0"):
            meta, _, path = entry.partition("\t")
            parts = meta.split()
            # A path that isn't UTF-8 was mangled by decoding and can't be named back to git: skipped.
            size = sizes.get(parts[2], -1) if len(parts) == 3 and parts[1] == "blob" else -1
            # A server without filter support sends every file: the limit still holds here.
            if 0 <= size <= self.max_file_bytes and "\ufffd" not in path:
                paths.append(path.encode())
                total += size
        if total > self.max_bytes:
            raise GitError("too_large", "the repository is larger than the size limit")
        return paths

    async def _checkout(self, scope: str, git_dir: Path, tree: Path, sha: str, paths: list[bytes]) -> None:
        staging = self.root / "_staging" / scope_key(scope)
        staging.mkdir(mode=0o700, parents=True, exist_ok=True)
        new = staging / f"{uuid.uuid4().hex}"
        index = staging / f"{new.name}.index"
        new.mkdir(mode=0o700)
        env = {"GIT_INDEX_FILE": str(index)}
        work = ("--git-dir", str(git_dir), "--work-tree", str(new))
        try:
            await self.git(*work, "read-tree", sha, env=env)
            if paths:
                await self.git(*work, "checkout-index", "-z", "--stdin", env=env, stdin=b"\0".join(paths) + b"\0")
            tree.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.rename(new, tree)  # under the repo lock, and only when ``tree`` doesn't exist
        finally:
            _remove(new, index)

    def _retire_old(self, scope: str, repo: RepoRef) -> None:
        """Keep the ``max_trees`` newest trees of ``repo``; move older ones out of the route
        (one rename, so a reader never sees a half-deleted tree), then delete them."""
        staging = self.root / "_staging" / scope_key(scope)
        for old in self.trees(scope, repo)[self.max_trees :]:
            staging.mkdir(mode=0o700, parents=True, exist_ok=True)
            gone = staging / f"{uuid.uuid4().hex}.old"
            with contextlib.suppress(OSError):
                os.rename(old, gone)
            _remove(gone)
