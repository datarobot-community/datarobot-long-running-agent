"""``CredentialChain``: runs resolvers cheapest-first and returns the first hit; and the
per-run cache (``RunCredentials``) a ``RunContext`` carries."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import override

from langgraph.errors import GraphInterrupt

from core.credentials import (
    DEFAULT_CACHE_SECONDS,
    Credential,
    CredentialError,
    CredentialNeeded,
    CredentialResolver,
    CredentialSpec,
    CredentialUnavailable,
    ResolveContext,
)

logger = logging.getLogger(__name__)


class CredentialChain:
    def __init__(self, resolvers: Sequence[CredentialResolver] = (), max_age: float = DEFAULT_CACHE_SECONDS) -> None:
        self.resolvers = list(resolvers)
        self.max_age = max_age  # credentials.cache_seconds, for each run's cache

    @property
    def names(self) -> list[str]:
        return [r.name for r in self.resolvers]

    @override
    def __repr__(self) -> str:
        return f"CredentialChain({self.names})"

    def resolver(self, name: str) -> CredentialResolver | None:
        """The configured resolver called ``name`` (e.g. a plugin's routes reaching
        ``platform_oauth``), or ``None`` when it is not in the chain."""
        return next((r for r in self.resolvers if r.name == name), None)

    def unservable(self, specs: Mapping[str, CredentialSpec]) -> dict[str, CredentialSpec]:
        """The specs (by owner) no resolver in the chain can ever serve. A resolver without
        ``serves(spec) -> bool`` (e.g. a plugin's) counts as "may serve", so this never
        rejects what it can't see into."""
        return {
            owner: spec
            for owner, spec in specs.items()
            if not any(getattr(r, "serves", lambda _: True)(spec) for r in self.resolvers)
        }

    def check(self, specs: Mapping[str, CredentialSpec]) -> None:
        """Fail at startup when a configured credential can never resolve (IDN-17): one
        ``ValueError`` naming every owner (tool, agent, source) and credential. For logs only:
        it names settings, which a model-facing error never does."""
        if not (missing := self.unservable(specs)):
            return
        lines = [f"  {owner} needs the {spec.name!r} {spec.kind} credential" for owner, spec in missing.items()]
        raise ValueError(
            "No credential resolver can provide these credentials:\n" + "\n".join(lines) + "\n"
            f"Resolvers configured: {', '.join(self.names) or 'none'}. A token comes from <PROVIDER>_ACCESS_TOKEN "
            "(env; not for per-user providers under STRICT_IDENTITY), credentials.header_providers, "
            "EXTERNAL_TOKEN_PROVIDER or oauth.providers (workflow.yaml); other kinds from <NAME>_<FIELD> env variables "
            "(see docs/guides/credentials.md)."
        )

    async def resolve(self, spec: CredentialSpec, ctx: ResolveContext) -> Credential:
        """The first resolver's credential, in order.

        A ``CredentialNeeded`` is held while later resolvers still get their turn (a cheaper
        source may still have it); it is raised only when nothing hits. Any other resolver
        failure (service down, timeout) is logged and skipped the same way; if nothing hits and
        nothing can be acquired, it becomes ``CredentialError`` (temporary). With no failure
        either, raises ``CredentialUnavailable``.
        """
        needed: CredentialNeeded | None = None
        failed: Exception | None = None
        for resolver in self.resolvers:
            try:
                credential = await resolver.resolve(spec, ctx)
            except CredentialNeeded as exc:
                needed = needed or exc
                continue
            except GraphInterrupt:
                raise
            except Exception as exc:
                # The type only: messages of HTTP/store errors are not ours to log.
                logger.warning("Credential resolver %s failed for %s: %s", resolver.name, spec.name, type(exc).__name__)
                failed = failed or exc
                continue
            if credential is not None:
                return credential
        if needed is not None:
            raise needed
        if failed is not None:
            raise CredentialError(spec, tried=tuple(self.names)) from failed
        raise CredentialUnavailable(spec, tried=tuple(self.names))

    async def invalidate(
        self, credential: Credential, spec: CredentialSpec, ctx: ResolveContext, *, repeated: bool = False
    ) -> bool:
        """Ask the resolver that produced ``credential`` to drop it; True when it dropped the
        grant behind it (resolving again asks the user). Best effort: a failure is logged
        (type only) and counts as False, and the retry that follows simply resolves again."""
        for resolver in self.resolvers:
            if resolver.name == credential.source and (invalidate := getattr(resolver, "invalidate", None)):
                try:
                    return bool(await invalidate(spec, ctx, credential, repeated=repeated))
                except Exception as exc:
                    logger.warning(
                        "Credential resolver %s failed to invalidate %s: %s",
                        resolver.name,
                        spec.name,
                        type(exc).__name__,
                    )
        return False

    async def aclose(self) -> None:
        for resolver in self.resolvers:
            if aclose := getattr(resolver, "aclose", None):
                await aclose()


def build_chain(
    order: Sequence[str],
    builtins: Mapping[str, CredentialResolver | None],
    extra: Mapping[str, CredentialResolver] | None = None,
    max_age: float = DEFAULT_CACHE_SECONDS,
) -> CredentialChain:
    """Resolvers in configured ``order``.

    ``builtins`` and ``extra`` (plugin resolvers) are looked up by name. A built-in that is
    ``None`` is not configured and is skipped; plugin resolvers not named in ``order`` are
    appended after it. An unknown name fails at startup.
    """
    extra = dict(extra or {})
    known = {**builtins, **extra}
    resolvers: list[CredentialResolver] = []
    for name in order:
        if name not in known:
            raise ValueError(f"Unknown credential resolver {name!r} (known: {', '.join(known) or 'none'})")
        resolver = known[name]
        if resolver is None:
            logger.info("Credential resolver %r is not configured; skipped", name)
            continue
        resolvers.append(resolver)
    resolvers += [r for name, r in extra.items() if name not in order]
    for name, resolver in known.items():
        if resolver is not None and getattr(resolver, "name", None) != name:
            raise ValueError(f"Credential resolver registered as {name!r} is named {resolver.name!r}")
    return CredentialChain(resolvers, max_age)


# The credentials the current tool call was handed, per spec (set by ``track_used``). Each tool
# call runs in its own task, so parallel calls each see their own.
_used: ContextVar[dict[CredentialSpec, Credential] | None] = ContextVar("credentials_used", default=None)


@contextmanager
def track_used() -> Generator[dict[CredentialSpec, Credential]]:
    """Record which credential ``RunCredentials.get`` hands out for each spec in this block
    (the middleware wraps each tool call attempt, to know which credential a 401 rejected)."""
    used: dict[CredentialSpec, Credential] = {}
    reset = _used.set(used)
    try:
        yield used
    finally:
        _used.reset(reset)


class RunCredentials:
    """One run's view of the chain: a credential resolved for a spec is reused for at most
    ``max_age`` seconds (default: the chain's) and never near its ``expires_at``;
    then the chain is asked again.

    Lives on ``RunContext`` (which LangGraph hands to graph code), so it never shows its
    values: ``repr`` lists only which specs are cached.
    """

    def __init__(
        self,
        chain: CredentialChain | None = None,
        *,
        max_age: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.chain = chain or CredentialChain()
        self.max_age = self.chain.max_age if max_age is None else max_age
        self._clock = clock
        # spec -> (credential, when it was resolved)
        self._cache: dict[CredentialSpec, tuple[Credential, float]] = {}

    @override
    def __repr__(self) -> str:
        return f"RunCredentials({self.chain.names}, cached={[s.name for s in self._cache]})"

    async def get(self, spec: CredentialSpec, ctx: ResolveContext) -> Credential:
        entry = self._cache.get(spec)
        if entry is None or entry[0].expiring() or self._clock() - entry[1] >= self.max_age:
            entry = self._cache[spec] = (await self.chain.resolve(spec, ctx), self._clock())
        cached = entry[0]
        if (used := _used.get()) is not None:
            used[spec] = cached
        return cached

    async def invalidate(
        self, spec: CredentialSpec, ctx: ResolveContext, rejected: Credential | None = None, *, repeated: bool = False
    ) -> bool:
        """Drop ``rejected`` (default: the cached credential) and ask its resolver to invalidate
        it (``repeated``: see ``PlatformOAuth.invalidate``); True when the grant was dropped.

        When the cache no longer holds ``rejected`` (a parallel call already invalidated it and
        maybe resolved a newer one), this does nothing: the caller's retry uses the newer one,
        and a credential nobody rejected is never invalidated.
        """
        cached = entry[0] if (entry := self._cache.get(spec)) else None
        if rejected is not None and cached is not rejected:
            return False
        self._cache.pop(spec, None)
        if cached is None:
            return False
        return await self.chain.invalidate(cached, spec, ctx, repeated=repeated)
