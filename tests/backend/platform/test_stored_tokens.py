"""``StoredTokens``: request tokens kept with the thread, encrypted, for later requests without them."""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass

import pytest

from backend.platform.credentials import CredentialSpec, ForwardedHeaders, StoredTokens
from backend.platform.credentials.stored import DEFAULT_TTL, NAMESPACE
from backend.platform.doc_store import MemoryDocStore
from core.credentials import EXTERNAL_HEADER, Caller

KEY = "k" * 32
EXTERNAL = CredentialSpec("token", "external")


@dataclass
class Ctx:
    caller: Caller
    thread_id: str


def ada(headers: dict[str, str] | None = None) -> Caller:
    return Caller("ada", "user:ada", headers=headers or {})


@pytest.fixture
async def store(memory):
    return MemoryDocStore(memory)


def stored(store, secret: str = KEY, previous: str | None = None) -> StoredTokens:
    return StoredTokens(store, ForwardedHeaders("external", ["github"]), secret, previous)


async def token_of(tokens: StoredTokens, ctx: Ctx, spec: CredentialSpec = EXTERNAL) -> str | None:
    credential = await tokens.resolve(spec, ctx)
    return None if credential is None else credential.token


def _b64(claims: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()


def idp(exp: float) -> str:
    """A JWT with a fake signature: StoredTokens reads its ``exp`` and never checks the signature."""
    return f"{_b64({'alg': 'HS256'})}.{_b64({'sub': 'ada', 'exp': int(exp)})}.sig"


async def test_a_later_request_without_the_token_gets_it(store):
    tokens = stored(store)
    token = idp(time.time() + 600)
    await tokens.remember(ada({EXTERNAL_HEADER: token, "x-datarobot-github-access-token": "gh-1"}), "t1")
    credential = await tokens.resolve(EXTERNAL, Ctx(ada(), "t1"))
    assert credential is not None and credential.token == token and credential.source == "stored"
    assert credential.expires_at is not None
    assert await token_of(tokens, Ctx(ada(), "t1"), CredentialSpec("token", "github")) == "gh-1"
    assert await tokens.resolve(CredentialSpec("token", "other"), Ctx(ada(), "t1")) is None  # not a request token
    raw = str(await store.get(NAMESPACE, "user:ada", "t1"))
    assert token not in raw and "gh-1" not in raw  # ciphertext only


async def test_bound_to_user_thread_and_provider(store):
    tokens = stored(store)
    await tokens.remember(ada({EXTERNAL_HEADER: "tok"}), "t1")
    assert await tokens.resolve(EXTERNAL, Ctx(ada(), "t2")) is None
    assert await tokens.resolve(EXTERNAL, Ctx(Caller("bob", "user:bob"), "t1")) is None
    doc = await store.get(NAMESPACE, "user:ada", "t1")
    await store.put(NAMESPACE, "user:bob", "t1", doc)  # moved to another user: doesn't decrypt
    await store.put(NAMESPACE, "user:ada", "t2", doc)  # or another thread
    assert await tokens.resolve(EXTERNAL, Ctx(Caller("bob", "user:bob"), "t1")) is None
    assert await tokens.resolve(EXTERNAL, Ctx(ada(), "t2")) is None


async def test_expiry(store):
    tokens = stored(store)
    await tokens.remember(ada({EXTERNAL_HEADER: idp(time.time() - 1)}), "expired")
    assert await tokens.resolve(EXTERNAL, Ctx(ada(), "expired")) is None
    before = time.time()
    await tokens.remember(ada({EXTERNAL_HEADER: "opaque"}), "opaque")
    exp = (await store.get(NAMESPACE, "user:ada", "opaque"))["external"]["exp"]
    assert before + DEFAULT_TTL <= exp <= time.time() + DEFAULT_TTL


async def test_a_request_without_tokens_keeps_the_stored_ones(store):
    tokens = stored(store)
    await tokens.remember(ada({EXTERNAL_HEADER: "first"}), "t1")
    await tokens.remember(ada(), "t1")
    assert await token_of(tokens, Ctx(ada(), "t1")) == "first"
    await tokens.remember(ada({EXTERNAL_HEADER: "fresh"}), "t1")
    assert await token_of(tokens, Ctx(ada(), "t1")) == "fresh"
    await tokens.forget("user:ada", "t1")
    assert await tokens.resolve(EXTERNAL, Ctx(ada(), "t1")) is None


async def test_key_rotation(store, caplog):
    await stored(store, "old-" * 8).remember(ada({EXTERNAL_HEADER: "tok-value"}), "t1")
    rotated = stored(store, "new-" * 8, previous="old-" * 8)
    assert await token_of(rotated, Ctx(ada(), "t1")) == "tok-value"
    assert await stored(store, "new-" * 8).resolve(EXTERNAL, Ctx(ada(), "t1")) is None
    assert "doesn't decrypt" in caplog.text and "tok-value" not in caplog.text


def test_short_or_missing_key(store, monkeypatch):
    with pytest.raises(ValueError, match="at least 32 bytes"):
        stored(store, "short")
    assert StoredTokens.from_secret(store, ForwardedHeaders(), "") is None
