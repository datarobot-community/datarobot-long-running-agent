"""PlatformOAuth (read side) over a fake OAuth component and the in-memory Memory Service."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import pytest
from datarobot.auth.datarobot.exceptions import (
    OAuthAuthorizationExpired,
    OAuthAuthorizationNotFound,
    OAuthServiceUnavailable,
)
from datarobot.auth.oauth import OAuthToken

from backend.platform.credentials import CredentialNeeded, CredentialSpec, PlatformOAuth
from backend.platform.credentials.platform_oauth import NAMESPACE
from backend.platform.doc_store import MemoryDocStore
from backend.platform.identity import Caller

GITHUB = CredentialSpec("token", "github")


class Ctx:
    def __init__(self, scope: str):
        self.caller = Caller(scope, scope)


class FakeOAuthComponent:
    """refresh_access_token as the platform answers it: a token per authorization id."""

    def __init__(self, lifetime: timedelta | None = timedelta(hours=1)):
        self.tokens: dict[str, str] = {}
        self.gone: dict[
            str, type[OAuthAuthorizationNotFound | OAuthAuthorizationExpired | OAuthServiceUnavailable]
        ] = {}
        self.calls: list[tuple[str, str]] = []
        self.lifetime = lifetime
        self.closed = False

    async def refresh_access_token(self, provider_id=None, identity_id=None, scope=None, refresh_token=None):
        self.calls.append((provider_id, identity_id))
        if identity_id in self.gone:
            raise self.gone[identity_id]("gone", provider_id=provider_id, authorization_id=identity_id)
        expires = datetime.now(UTC) + self.lifetime if self.lifetime else None
        return OAuthToken(access_token=self.tokens[identity_id], expires_at=expires)

    async def close(self):
        self.closed = True


@pytest.fixture
async def oauth(memory):
    store = MemoryDocStore(memory)
    component = FakeOAuthComponent()
    component.tokens = {"auth-a": "tok-a", "auth-b": "tok-b"}
    return PlatformOAuth(component, {"github": "prov-gh"}, store), component, store


async def test_authorization_resolves_through_the_providers_service(oauth):
    resolver, component, store = oauth
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    credential = await resolver.resolve(GITHUB, Ctx("user:a"))
    assert (credential.token, credential.source) == ("tok-a", "platform_oauth")
    assert component.calls == [("prov-gh", "auth-a")]
    # Only the authorization id is stored, never the token.
    assert await store.get(NAMESPACE, "user:a", "github") == {"authorization_id": "auth-a"}


async def test_no_authorization_asks_for_oauth(oauth):
    resolver, *_ = oauth
    with pytest.raises(CredentialNeeded) as info:
        await resolver.resolve(GITHUB, Ctx("user:a"))
    assert info.value.acquire == {"method": "oauth", "provider": "github"}


async def test_first_rejection_refreshes_and_keeps_the_authorization(oauth):
    """An expired or revoked access token is not a revoked grant: refresh, don't re-consent."""
    resolver, component, store = oauth
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    first = await resolver.resolve(GITHUB, Ctx("user:a"))
    assert await resolver.invalidate(GITHUB, Ctx("user:a"), first) is False
    assert await store.get(NAMESPACE, "user:a", "github") == {"authorization_id": "auth-a"}
    component.tokens["auth-a"] = "tok-a2"
    assert (await resolver.resolve(GITHUB, Ctx("user:a"))).token == "tok-a2"
    assert len(component.calls) == 2  # the process cache was dropped: a real refresh


async def test_refreshed_token_rejected_too_drops_the_authorization(oauth):
    """The middleware's retry (with the refreshed token) was rejected too: re-consent."""
    resolver, component, store = oauth
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    await resolver.invalidate(GITHUB, Ctx("user:a"), await resolver.resolve(GITHUB, Ctx("user:a")))
    component.tokens["auth-a"] = "tok-a2"
    refreshed = await resolver.resolve(GITHUB, Ctx("user:a"))
    assert await resolver.invalidate(GITHUB, Ctx("user:a"), refreshed, repeated=True) is True
    assert await store.get(NAMESPACE, "user:a", "github") is None
    with pytest.raises(CredentialNeeded):
        await resolver.resolve(GITHUB, Ctx("user:a"))


async def test_independent_rejections_never_drop_the_authorization(oauth):
    """Rejections in different tool calls, runs or tabs (each a first rejection) only refresh,
    however close together: run 1 is rejected and its refresh works; run 2 is rejected once."""
    resolver, component, store = oauth
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    for token in ("tok-a2", "tok-a3", "tok-a4"):
        await resolver.invalidate(GITHUB, Ctx("user:a"), await resolver.resolve(GITHUB, Ctx("user:a")))
        component.tokens["auth-a"] = token
    assert await store.get(NAMESPACE, "user:a", "github") == {"authorization_id": "auth-a"}
    assert (await resolver.resolve(GITHUB, Ctx("user:a"))).token == "tok-a4"


async def test_rejection_of_an_older_token_keeps_the_newer_one(oauth):
    """Another run already refreshed: a 401 for the token it replaced must not discard the new one."""
    resolver, component, store = oauth
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    old = await resolver.resolve(GITHUB, Ctx("user:a"))
    await resolver.invalidate(GITHUB, Ctx("user:a"), old)
    component.tokens["auth-a"] = "tok-a2"
    await resolver.resolve(GITHUB, Ctx("user:a"))
    await resolver.invalidate(GITHUB, Ctx("user:a"), old)
    assert (await resolver.resolve(GITHUB, Ctx("user:a"))).token == "tok-a2"
    assert len(component.calls) == 2


@pytest.mark.parametrize("error", [OAuthAuthorizationNotFound, OAuthAuthorizationExpired])
async def test_authorization_gone_at_the_platform_asks_again(oauth, error):
    resolver, component, store = oauth
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    component.gone["auth-a"] = error
    with pytest.raises(CredentialNeeded):
        await resolver.resolve(GITHUB, Ctx("user:a"))
    assert await store.get(NAMESPACE, "user:a", "github") is None


async def test_other_platform_errors_propagate(oauth):
    resolver, component, store = oauth
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    component.gone["auth-a"] = OAuthServiceUnavailable
    with pytest.raises(OAuthServiceUnavailable):
        await resolver.resolve(GITHUB, Ctx("user:a"))
    assert await store.get(NAMESPACE, "user:a", "github") is not None


async def test_users_are_isolated(oauth):
    resolver, *_ = oauth
    store = resolver.store
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    assert (await resolver.resolve(GITHUB, Ctx("user:a"))).token == "tok-a"  # now cached for user:a
    with pytest.raises(CredentialNeeded):
        await resolver.resolve(GITHUB, Ctx("user:b"))


async def test_token_cached_until_near_expiry(oauth, fake):
    resolver, component, store = oauth
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    await resolver.resolve(GITHUB, Ctx("user:a"))
    fake.reset_calls()
    await resolver.resolve(GITHUB, Ctx("user:a"))
    # No refresh; one store read to check the authorization is still the cached one.
    assert len(component.calls) == 1 and sum(fake.calls.values()) == 1
    # A token that is about to expire (or has no expiry) is fetched every time.
    component.lifetime = timedelta(seconds=30)
    await resolver.invalidate(GITHUB, Ctx("user:a"))
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    await resolver.resolve(GITHUB, Ctx("user:a"))
    await resolver.resolve(GITHUB, Ctx("user:a"))
    assert len(component.calls) == 3


async def test_token_reused_for_at_most_max_age(memory):
    """IDN-7: an hour-long token is reused for ``max_age`` seconds after the fetch, not its life."""
    now = [100.0]
    store = MemoryDocStore(memory)
    component = FakeOAuthComponent()
    component.tokens = {"auth-a": "tok-a"}
    resolver = PlatformOAuth(component, {"github": "prov-gh"}, store, max_age=60, clock=lambda: now[0])
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    await resolver.resolve(GITHUB, Ctx("user:a"))
    now[0] += 59
    await resolver.resolve(GITHUB, Ctx("user:a"))
    assert len(component.calls) == 1
    now[0] += 2
    await resolver.resolve(GITHUB, Ctx("user:a"))
    assert len(component.calls) == 2
    off = PlatformOAuth(component, {"github": "prov-gh"}, store, max_age=0)
    await off.resolve(GITHUB, Ctx("user:a"))
    await off.resolve(GITHUB, Ctx("user:a"))
    assert len(component.calls) == 4 and off._cache == {}


async def test_unconfigured_provider_or_kind_is_not_mine(oauth):
    resolver, component, _ = oauth
    assert await resolver.resolve(CredentialSpec("token", "gitlab"), Ctx("user:a")) is None
    assert await resolver.resolve(CredentialSpec("basic", "github"), Ctx("user:a")) is None
    assert component.calls == []
    await resolver.aclose()
    assert component.closed


async def test_reconnect_with_another_authorization_is_seen_at_once(oauth):
    """The cache holds the authorization id: a reconnect (any replica writes the shared store)
    refreshes with the new authorization instead of serving the old account's token."""
    resolver, component, store = oauth
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    assert (await resolver.resolve(GITHUB, Ctx("user:a"))).token == "tok-a"
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-b"})
    assert (await resolver.resolve(GITHUB, Ctx("user:a"))).token == "tok-b"
    assert component.calls == [("prov-gh", "auth-a"), ("prov-gh", "auth-b")]


async def test_disconnect_is_seen_at_once(oauth):
    resolver, component, store = oauth
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    await resolver.resolve(GITHUB, Ctx("user:a"))
    await store.delete(NAMESPACE, "user:a", "github")
    with pytest.raises(CredentialNeeded):
        await resolver.resolve(GITHUB, Ctx("user:a"))
    # Reconnecting the same authorization id later refreshes rather than reuse the old token.
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    await resolver.resolve(GITHUB, Ctx("user:a"))
    assert len(component.calls) == 2


async def test_forget_drops_the_cached_token(oauth):
    resolver, component, store = oauth
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    await store.put(NAMESPACE, "user:b", "github", {"authorization_id": "auth-b"})
    await resolver.resolve(GITHUB, Ctx("user:a"))
    await resolver.resolve(GITHUB, Ctx("user:b"))
    resolver.forget("user:a", "github")
    resolver.forget("user:a", "gitlab")  # not configured: a no-op
    await resolver.resolve(GITHUB, Ctx("user:a"))
    await resolver.resolve(GITHUB, Ctx("user:b"))
    assert component.calls == [("prov-gh", "auth-a"), ("prov-gh", "auth-b"), ("prov-gh", "auth-a")]


class DeleteFails(MemoryDocStore):
    def __init__(self, memory, *, fail: bool = True):
        super().__init__(memory)
        self.fail = fail
        self.deletes = 0

    async def delete(self, namespace, scope, doc_id):
        self.deletes += 1
        if self.fail:
            raise RuntimeError("memory service 503 s3cret-detail")
        return await super().delete(namespace, scope, doc_id)


@pytest.fixture
async def failing(memory):
    store = DeleteFails(memory)
    component = FakeOAuthComponent()
    component.tokens = {"auth-a": "tok-a", "auth-b": "tok-b"}
    return PlatformOAuth(component, {"github": "prov-gh"}, store), component, store


@pytest.mark.parametrize("error", [OAuthAuthorizationNotFound, OAuthAuthorizationExpired])
async def test_gone_authorization_asks_again_even_if_the_delete_fails(failing, error, caplog):
    """404/410 from the platform: a failing delete must not turn re-consent into a "temporary
    error". Only the exception type is logged."""
    resolver, component, store = failing
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    component.gone["auth-a"] = error
    with caplog.at_level(logging.WARNING, logger="backend.platform.credentials"):
        with pytest.raises(CredentialNeeded):
            await resolver.resolve(GITHUB, Ctx("user:a"))
    assert "RuntimeError" in caplog.text and "s3cret" not in caplog.text and "503" not in caplog.text
    # The stale document is treated as absent (no second refresh) and deleted again.
    with pytest.raises(CredentialNeeded):
        await resolver.resolve(GITHUB, Ctx("user:a"))
    assert len(component.calls) == 1 and store.deletes == 2
    # Once the delete works, the marker goes; a new authorization resolves.
    store.fail = False
    with pytest.raises(CredentialNeeded):
        await resolver.resolve(GITHUB, Ctx("user:a"))
    assert await store.get(NAMESPACE, "user:a", "github") is None
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-b"})
    assert (await resolver.resolve(GITHUB, Ctx("user:a"))).token == "tok-b"


async def test_repeated_rejection_drops_the_grant_even_if_the_delete_fails(failing, caplog):
    """invalidate(repeated) still returns True, and the retry asks the user instead of
    refreshing the dropped authorization again."""
    resolver, component, store = failing
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-a"})
    await resolver.invalidate(GITHUB, Ctx("user:a"), await resolver.resolve(GITHUB, Ctx("user:a")))
    refreshed = await resolver.resolve(GITHUB, Ctx("user:a"))
    with caplog.at_level(logging.WARNING, logger="backend.platform.credentials"):
        assert await resolver.invalidate(GITHUB, Ctx("user:a"), refreshed, repeated=True) is True
    assert "RuntimeError" in caplog.text and "s3cret" not in caplog.text
    with pytest.raises(CredentialNeeded):
        await resolver.resolve(GITHUB, Ctx("user:a"))
    assert len(component.calls) == 2
    # A reconnect with a new authorization works.
    await store.put(NAMESPACE, "user:a", "github", {"authorization_id": "auth-b"})
    assert (await resolver.resolve(GITHUB, Ctx("user:a"))).token == "tok-b"
