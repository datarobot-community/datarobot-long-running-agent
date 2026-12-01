"""``X-DataRobot-Authorization-Context``: the caller's identity as a JWT the agent signs itself.

Header-compatible with datarobot-genai's ``drmcputils`` ``AuthContextHeaderHandler`` (HS256,
claims shaped like ``datarobot.auth.session.AuthCtx``: ``user{id, email, name}``,
``identities``, ``metadata``), so Global MCP and drtools read it unchanged. The gateway signs
nothing and the edge drops client copies, so the agent has to mint it.

Decisions: no secret means no header (drmcputils would sign with a placeholder key); the
caller's DR token is never put in ``metadata.api_key`` (HS256 signs, it does not encrypt, and
the ``Authorization`` header already carries the token); ``exp`` is set (``ttl`` seconds).

Mechanics: imports only pyjwt; the caller is a Protocol.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import Any, Protocol

import jwt

logger = logging.getLogger(__name__)

HEADER = "X-DataRobot-Authorization-Context"
ALGORITHM = "HS256"
MIN_KEY_BYTES = 32  # RFC 7518 3.2: an HS256 key at least as long as the hash


class Caller(Protocol):
    @property
    def user(self) -> str: ...

    @property
    def headers(self) -> Mapping[str, str]: ...


def claims(caller: Caller, ttl: int = 300, now: float | None = None) -> dict[str, Any]:
    """The caller's identity from the gateway's identity headers (or the resolved user)."""
    h = {k.lower(): v for k, v in (caller.headers or {}).items()}
    user_id = h.get("x-datarobot-user-id") or caller.user
    email = next(
        (v for v in (h.get("x-datarobot-user-email"), h.get("x-user-email"), h.get("x-forwarded-email")) if v),
        caller.user if "@" in caller.user else "",
    )
    issued = int(now if now is not None else time.time())
    user: dict[str, Any] = {"id": user_id, "email": email}
    if name := h.get("x-datarobot-username"):
        user["name"] = name
    return {"user": user, "identities": [], "metadata": {"email": email}, "iat": issued, "exp": issued + ttl}


class AuthContextSigner:
    def __init__(self, secret: str | None, ttl: int = 300) -> None:
        self.secret = secret or None
        self.ttl = ttl
        if self.secret is None:
            logger.warning("SESSION_SECRET_KEY unset: %s is not sent to MCP servers", HEADER)
        elif len(self.secret.encode()) < MIN_KEY_BYTES:
            logger.warning("SESSION_SECRET_KEY is shorter than %d bytes; use a longer secret", MIN_KEY_BYTES)

    def header(self, caller: Caller) -> dict[str, str]:
        if self.secret is None:
            return {}
        return {HEADER: jwt.encode(claims(caller, self.ttl), self.secret, algorithm=ALGORITHM)}
