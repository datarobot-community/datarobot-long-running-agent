"""``PlatformOAuth``: per-user OAuth tokens from DataRobot's OAuth providers service.

The agent stores only an authorization id per (user scope, provider) in ``MemoryDocStore``; the
platform holds the tokens and refreshes them (``refresh_access_token``). Writing the
authorization (consent popup, callback) belongs to the OAuth plugin; this is the read side.

``datarobot.auth`` is imported lazily, so an app with no OAuth provider never loads it.

Token cache: ``refresh_access_token`` is a platform round trip, so each process keeps the token
until 60 s before it expires, together with the authorization id it came from. Every resolve
still reads the authorization document (one store read, only for OAuth tools) and uses the
cached token only when the ids match, so a disconnect or a reconnect (any replica, through the
shared store) is seen at once. ``forget(scope, provider)`` drops this process's entry too.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, override

import httpx

from core.credentials import (
    DEFAULT_CACHE_SECONDS,
    EXPIRY_MARGIN,
    Credential,
    CredentialNeeded,
    CredentialSpec,
    ResolveContext,
)
from core.proxies import RetryTransportFactory, transports
from core.storage import DocStore

if TYPE_CHECKING:
    from datarobot.auth.oauth import AsyncOAuthComponent

logger = logging.getLogger(__name__)

NAMESPACE = "oauth"


def _gone(exc: BaseException) -> bool:
    """The authorization was deleted or expired at the platform: the user must consent again."""
    from datarobot.auth.datarobot.exceptions import OAuthAuthorizationExpired, OAuthAuthorizationNotFound

    return isinstance(exc, OAuthAuthorizationNotFound | OAuthAuthorizationExpired)


class PlatformOAuth:
    name = "platform_oauth"
    namespace = NAMESPACE  # where the oauth plugin writes the connections this resolver reads

    def __init__(
        self,
        component: AsyncOAuthComponent,
        providers: Mapping[str, str],
        store: DocStore,
        *,
        max_age: float = DEFAULT_CACHE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.component = component
        self.providers = dict(providers)  # provider name -> platform provider id
        self.store = store
        self.max_age = max_age
        self._clock = clock
        # Per process, keyed by (user scope, provider, provider id): (authorization id, token,
        # monotonic deadline: max_age after the fetch, or EXPIRY_MARGIN before expiry if earlier).
        # Used only while the id still matches.
        self._cache: dict[tuple[str, str, str], tuple[str, str, float]] = {}
        # Authorizations this process dropped but could not delete from the store: treated as
        # absent (and deleted again) until the store agrees or the user reconnects.
        self._dropped: set[tuple[str, str, str]] = set()

    @override
    def __repr__(self) -> str:
        return f"PlatformOAuth({sorted(self.providers)})"

    def _needed(self, spec: CredentialSpec) -> CredentialNeeded:
        return CredentialNeeded(spec, acquire={"method": "oauth", "provider": spec.provider})

    def _key(self, scope: str, provider: str) -> tuple[str, str, str]:
        return (scope, provider, self.providers[provider])

    def forget(self, scope: str, provider: str) -> None:
        """Drop this process's cached token for (user scope, provider). For the OAuth plugin's
        connect and disconnect routes; resolve also notices a changed authorization by itself."""
        if provider in self.providers:
            self._cache.pop(self._key(scope, provider), None)

    def is_dropped(self, scope: str, provider: str, authorization_id: str) -> bool:
        """Whether this process gave up on that authorization (and couldn't delete its doc):
        it counts as disconnected until the user connects again."""
        return (scope, provider, authorization_id) in self._dropped

    async def _drop_authorization(self, scope: str, provider: str, authorization_id: str | None) -> None:
        """Best effort: the user is asked to consent again whether or not the delete worked.
        When it fails, this process remembers the dropped id and treats it as absent."""
        self.forget(scope, provider)
        try:
            await self.store.delete(NAMESPACE, scope, provider)
        except Exception as exc:
            logger.warning("Could not delete the OAuth authorization for %s: %s", provider, type(exc).__name__)
            if authorization_id:
                self._dropped.add((scope, provider, authorization_id))
        else:
            self._dropped = {d for d in self._dropped if d[:2] != (scope, provider)}

    def serves(self, spec: CredentialSpec) -> bool:
        """``spec`` is a token of a configured provider (the user can always be asked for it)."""
        return spec.kind == "token" and spec.provider in self.providers

    async def resolve(self, spec: CredentialSpec, ctx: ResolveContext) -> Credential | None:
        provider = spec.provider
        if not self.serves(spec) or provider is None:
            return None
        scope, provider_id = ctx.caller.scope, self.providers[provider]
        key = self._key(scope, provider)
        doc = await self.store.get(NAMESPACE, scope, provider)
        authorization_id = (doc or {}).get("authorization_id")
        if not authorization_id:
            self._cache.pop(key, None)
            raise self._needed(spec)
        if (scope, provider, authorization_id) in self._dropped:
            await self._drop_authorization(scope, provider, authorization_id)
            raise self._needed(spec)
        cached = self._cache.get(key)
        if cached and cached[0] == authorization_id and cached[2] > self._clock():
            return Credential({"access_token": cached[1]}, source=self.name)
        try:
            token = await self.component.refresh_access_token(provider_id=provider_id, identity_id=authorization_id)
        except Exception as exc:
            if not _gone(exc):
                raise
            logger.info("OAuth authorization for %s is gone at the platform; asking again", spec.provider)
            await self._drop_authorization(scope, provider, authorization_id)
            raise self._needed(spec) from None
        expires_at = token.expires_at
        remaining = (expires_at - datetime.now(UTC)).total_seconds() - EXPIRY_MARGIN if expires_at else 0
        if (keep := min(remaining, self.max_age)) > 0:
            self._cache[key] = (authorization_id, token.access_token, self._clock() + keep)
        else:
            self._cache.pop(key, None)
        return Credential({"access_token": token.access_token}, source=self.name, expires_at=expires_at)

    async def invalidate(
        self, spec: CredentialSpec, ctx: ResolveContext, credential: Credential | None = None, *, repeated: bool = False
    ) -> bool:
        """The target rejected ``credential`` (default: whatever is cached).

        First rejection in a tool call: forget the token only (unless the cache already holds a
        newer one); the retry refreshes it from the still-valid authorization (an expired or
        revoked access token is not a revoked grant), so this returns False.

        ``repeated``: the middleware's retry, with the token resolved after the first
        rejection, was rejected too. The refresh did not help, so drop the authorization and
        return True: resolving again raises ``CredentialNeeded`` and the user consents again.
        Rejections in different tool calls or runs never count towards each other. (An
        authorization the platform reports gone is dropped by ``resolve``.)
        """
        if spec.provider not in self.providers:
            return False
        scope = ctx.caller.scope
        key = self._key(scope, spec.provider)
        cached = self._cache.get(key)
        if cached and (credential is None or credential.values.get("access_token") == cached[1]):
            del self._cache[key]
        if not repeated:
            return False
        logger.info("Refreshed OAuth token for %s was rejected too; asking again", spec.provider)
        await self._drop_authorization(scope, spec.provider, cached[0] if cached else None)
        return True

    async def aclose(self) -> None:
        if close := getattr(self.component, "close", None):
            await close()


def oauth_component(
    provider_ids: list[str],
    endpoint: str,
    api_token: str,
    *,
    retry_transport: RetryTransportFactory | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Any:
    """``AsyncOAuth`` over a client whose transport ``retry_transport`` wraps, with the SDK's own client's
    Bearer header and redirects but not its User-Agent. ``transport`` is for tests."""
    from datarobot.auth.datarobot.oauth import AsyncOAuth

    http = httpx.AsyncClient(
        **transports(retry_transport, test_transport=transport),
        headers={"Authorization": f"Bearer {api_token}"},
        follow_redirects=True,
    )
    return AsyncOAuth(provider_ids, datarobot_endpoint=endpoint, datarobot_api_token=api_token, http_client=http)
