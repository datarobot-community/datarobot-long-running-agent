"""``clone_repo``: clone or update a repository read-only under the ``/repos/`` route.

Order matters: the repo name and ref are validated and checked against the allowlist *before*
the credential is resolved or the network is touched, so a refused repo never triggers a
``credential_required`` pause or a request. That is why the tool resolves its credential in
its body (``runtime.context.credential(spec)``) instead of declaring it with
``requires_credential`` (the middleware would resolve a declared spec before the tool runs).
``CredentialNeeded`` / ``CredentialUnavailable`` raised here still reach ``CredentialMiddleware``.

A caller with no credential clones anonymously, so public repos need no token. Only when the
host then refuses (auth or not found) does the credential's own error reach the middleware,
which asks the user or reports it.

An authentication failure raises ``CredentialRejected`` (no detail, so no git output reaches
the exception or spans): the middleware invalidates and retries, then reports or asks the
user. Every other failure is a redacted error string; no raw exception escapes.

Read-only (it writes only to the plugin's own cache): no approval.

Mechanics: imports nothing from ``backend.*`` except the credential seam.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool

from core.credentials import CredentialRejected, CredentialSpec, CredentialUnavailable
from core.progress import report_progress

from .cache import RepoCache, RepoRef, allowed, validate_ref
from .gitcmd import GitError

logger = logging.getLogger(__name__)


def make_clone_repo(cache: RepoCache, spec: CredentialSpec, globs: Sequence[str], route: str = "/repos/") -> BaseTool:
    globs = tuple(globs)
    limit = f"{cache.max_file_bytes / (1024 * 1024):g} MB"

    @tool
    async def clone_repo(repo: str, runtime: ToolRuntime, ref: str | None = None) -> str:
        """Clone (or update) a git repository so you can read its code, then explore it with
        ls, read_file, glob and grep under the path this returns (read-only). The path is
        per commit: each ref you clone gets its own path, so read the one returned for it.

        Args:
            repo: The repository as owner/name, e.g. "acme/widgets".
            ref: Optional branch, tag or 40-character commit sha; default the default branch.
        """
        try:
            target = RepoRef.parse(repo)
            git_ref = validate_ref(ref) if ref else None
        except ValueError as exc:
            return f"Error: {exc}"
        if not allowed(target, globs):
            return f"Error: {target.full_name} is not in the repositories this assistant may clone."
        context = getattr(runtime, "context", None)
        caller = getattr(context, "caller", None)
        if context is None or caller is None:
            return "Error: no caller for this run, so no repository can be cloned."
        missing: CredentialUnavailable | None = None
        try:
            credential = await context.credential(spec)
        except CredentialUnavailable as exc:
            credential, missing = None, exc
        try:
            tree, sha = await cache.ensure(
                caller.scope,
                target,
                credential.token if credential else None,
                git_ref,
                on_progress=lambda text: report_progress(runtime.tool_call_id, text),
            )
        except GitError as exc:
            if missing is not None and exc.kind in ("auth", "not_found"):
                raise missing from None
            if exc.kind == "auth":
                raise CredentialRejected(spec, credential=credential) from None
            logger.info("clone_repo %s failed: %s", target.full_name, exc.kind)
            if exc.kind == "not_found":
                return f"Error: {target.full_name}{f' at {git_ref}' if git_ref else ''} was not found, or this account can't access it."
            if exc.kind == "forbidden":
                return (
                    f"Error: the host refused access to {target.full_name} (organization policy or SSO "
                    "authorization); reconnecting won't help. Tell the user."
                )
            if exc.kind == "rate_limited":
                return f"Error: the host rate-limited cloning {target.full_name}; try again later."
            return f"Error: could not clone {target.full_name}: {exc}"
        except ValueError as exc:
            return f"Error: {exc}"
        path = f"{route}{target.owner}/{tree.name}/"  # keyed by commit: what is there is ``sha``
        return (
            f"Cloned {target.full_name}{f' ({git_ref})' if git_ref else ''} at {sha} -> {path} "
            f"(read-only; this path always holds this commit, without files over {limit}; "
            "use ls, read_file, glob and grep there)"
        )

    clone_repo.description += f"\n\nOnly these repositories (owner/name globs) can be cloned: {', '.join(globs)}."
    return clone_repo
