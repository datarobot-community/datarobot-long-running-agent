"""``StoredTokens``: the request's tokens kept with its thread, encrypted, for later requests
that don't carry them.

Request tokens (what ``ForwardedHeaders`` serves: the caller's IdP token and the opted-in
provider headers) exist only while their request does. A run started over A2A with the user's
IdP token, then resumed by an approval from the browser, would otherwise lose it. The runner
calls ``remember`` when a run starts and ``forget`` when it ends (completed, error, cancelled; a
paused or interrupted run keeps them).

- One document per caller and thread (``request_tokens`` namespace): per provider, the
  ciphertext and an expiry (the token's JWT ``exp``, else ``DEFAULT_TTL``).
- AES-GCM with a key derived from ``SESSION_SECRET_KEY`` (HKDF-SHA256, info
  ``run-token-encryption``), so it is separate from the cookie and signing keys. The caller's
  scope, the thread id and the provider are the associated data: a ciphertext moved to another
  user, thread or provider doesn't decrypt.
- ``SESSION_SECRET_KEY_PREVIOUS`` still decrypts during a key rotation; new tokens use the new key.
- Each decrypt is logged at INFO (provider and thread, never the value). An expired or
  undecryptable token is not served, so the chain moves on.

Bound to the thread, not the run: a resume is a new run on the same thread.
"""

from __future__ import annotations

import base64
import logging
import os
import time
from datetime import UTC, datetime
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from core.credentials import Caller, Credential, CredentialSpec, ResolveContext
from core.storage import DocStore
from core.xaa import unverified_claims

from .chain import CredentialChain
from .headers import ForwardedHeaders

logger = logging.getLogger(__name__)

NAMESPACE = "request_tokens"
INFO = b"run-token-encryption"
MIN_KEY_BYTES = 32
# ponytail: one lifetime for opaque (non-JWT) tokens; make it a setting if a provider needs another
DEFAULT_TTL = 3600.0


def derive_key(secret: str) -> AESGCM:
    if len(secret.encode()) < MIN_KEY_BYTES:
        raise ValueError(f"SESSION_SECRET_KEY must be at least {MIN_KEY_BYTES} bytes to store request tokens")
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=INFO).derive(secret.encode())
    return AESGCM(key)


def _expiry(token: str, now: float) -> float:
    try:
        exp = unverified_claims(token).get("exp")
    except ValueError:
        return now + DEFAULT_TTL
    return float(exp) if isinstance(exp, int | float) else now + DEFAULT_TTL


class StoredTokens:
    name = "stored"

    def __init__(self, store: DocStore, headers: ForwardedHeaders, secret: str, previous: str | None = None) -> None:
        self.store = store
        self.headers = headers
        self.keys = [derive_key(secret), *([derive_key(previous)] if previous else [])]

    @classmethod
    def from_env(cls, store: DocStore, headers: ForwardedHeaders) -> StoredTokens | None:
        """None without ``SESSION_SECRET_KEY`` (nothing is stored); a short key fails at startup."""
        if not (secret := os.getenv("SESSION_SECRET_KEY")):
            return None
        return cls(store, headers, secret, os.getenv("SESSION_SECRET_KEY_PREVIOUS") or None)

    @staticmethod
    def _aad(scope: str, thread_id: str, provider: str) -> bytes:
        return f"{scope}\n{thread_id}\n{provider}".encode()

    def serves(self, spec: CredentialSpec) -> bool:
        return self.headers.serves(spec)

    async def remember(self, caller: Caller, thread_id: str) -> None:
        """Store the request's tokens for this thread; a request without any changes nothing."""
        tokens = self.headers.tokens(caller.headers)
        if not tokens:
            return
        now = time.time()
        stored: dict[str, Any] = dict(await self.store.get(NAMESPACE, caller.scope, thread_id) or {})
        for provider, token in tokens.items():
            nonce = os.urandom(12)
            sealed = self.keys[0].encrypt(nonce, token.encode(), self._aad(caller.scope, thread_id, provider))
            stored[provider] = {"c": base64.b64encode(nonce + sealed).decode(), "exp": _expiry(token, now)}
        stored = {p: v for p, v in stored.items() if v["exp"] > now}
        await self.store.put(NAMESPACE, caller.scope, thread_id, stored)

    async def forget(self, scope: str, thread_id: str) -> None:
        await self.store.delete(NAMESPACE, scope, thread_id)

    async def resolve(self, spec: CredentialSpec, ctx: ResolveContext) -> Credential | None:
        thread_id = getattr(ctx, "thread_id", None)
        if not thread_id or not self.headers.serves(spec) or spec.provider is None:
            return None
        scope = ctx.caller.scope
        entry = (await self.store.get(NAMESPACE, scope, thread_id) or {}).get(spec.provider)
        if not entry or entry["exp"] <= time.time():
            return None
        token = self._open(entry["c"], self._aad(scope, thread_id, spec.provider))
        if token is None:
            logger.warning("Stored %s token for thread %s doesn't decrypt; not used", spec.provider, thread_id)
            return None
        logger.info("Using the stored %s token for thread %s", spec.provider, thread_id)
        expires = datetime.fromtimestamp(entry["exp"], UTC)
        return Credential({"access_token": token}, source=self.name, expires_at=expires)

    def _open(self, sealed: str, aad: bytes) -> str | None:
        raw = base64.b64decode(sealed)
        for key in self.keys:
            try:
                return key.decrypt(raw[:12], raw[12:], aad).decode()
            except InvalidTag:
                continue
        return None


def stored_of(chain: CredentialChain) -> StoredTokens | None:
    """The chain's ``StoredTokens``, if configured (the runner's handle on it)."""
    resolver = chain.resolver(StoredTokens.name)
    return resolver if isinstance(resolver, StoredTokens) else None
