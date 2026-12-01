"""Caller identity and request-header discovery.

This module logs each new set of request header names and resolves the user. The identity
rule (stated here and in docs/concepts/architecture.md, "User isolation"):

1. ``x-datarobot-user-id`` (stable; the DataRobot edge sets it on every request and overwrites a
   client's value) is the key when present. The mutable headers are then ignored.
2. Otherwise the mutable headers (email or login) are used. If they disagree, the request is
   refused with 403 and logged as a security event (``identity_mismatch``), never retried. If
   they agree, their value is the key, with a once-per-process warning that the key is mutable.
   Under ``STRICT_IDENTITY`` a mutable-only identity is refused with 401 (``mutable_identity``).
3. No identity header: ``DEFAULT_USER``.
"""

from __future__ import annotations

import hashlib
import logging
from contextvars import ContextVar
from typing import Any

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from core.credentials import STABLE_IDENTITY_HEADER, Caller

from ..config import get_settings

logger = logging.getLogger(__name__)

# Email or login: used only without the stable header, and only if they all agree.
MUTABLE_IDENTITY_HEADERS = (
    "x-user-email",
    "x-datarobot-user-email",
    "x-forwarded-email",
    "x-forwarded-user",
)
_REDACT = {
    "authorization",
    "cookie",
    "x-datarobot-api-key",
    "x-datarobot-identity-token",
    "x-csrftoken",
    # The caller's external IdP JWT and the OBO authorization context (see backend.platform.credentials).
    "x-datarobot-external-access-token",
    "x-datarobot-authorization-context",
}

_current_headers: ContextVar[dict[str, str]] = ContextVar("current_headers", default={})
_seen_header_sets: set[frozenset[str]] = set()
_warned_mutable = False


class IdentityError(Exception):
    """The request's identity headers can't be turned into a user key; the request is refused."""

    def __init__(self, status: int, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.status, self.reason, self.detail = status, reason, detail


def resolve_identity(headers: dict[str, str], *, strict: bool = False) -> tuple[str | None, str | None]:
    """Apply the identity rule (module docstring) to lower-cased headers.

    Returns ``(user, source_header)``, or ``(None, None)`` when no identity header is present.
    Raises ``IdentityError`` when the mutable headers disagree, or (``strict``) when only
    mutable headers are present.
    """
    global _warned_mutable
    if stable := headers.get(STABLE_IDENTITY_HEADER, "").strip():
        return stable, STABLE_IDENTITY_HEADER
    present = [(n, v) for n in MUTABLE_IDENTITY_HEADERS if (v := headers.get(n, "").strip())]
    if not present:
        return None, None
    if len({v.casefold() for _, v in present}) > 1:
        raise IdentityError(403, "identity_mismatch", "Identity headers disagree: " + ", ".join(n for n, _ in present))
    if strict:
        raise IdentityError(
            401,
            "mutable_identity",
            f"Strict identity needs {STABLE_IDENTITY_HEADER}; got only " + ", ".join(n for n, _ in present),
        )
    if not _warned_mutable:
        _warned_mutable = True
        logger.warning(
            "User key taken from mutable header %s (no %s): a changed email or login changes the user's scope",
            present[0][0],
            STABLE_IDENTITY_HEADER,
        )
    return present[0][1], present[0][0]


def _secret(name: str) -> bool:
    name = name.lower()
    # Per-provider tokens forwarded as drtools does: x-datarobot-<provider>-access-token.
    return name in _REDACT or (name.startswith("x-datarobot-") and name.endswith("-access-token"))


def redacted_headers(headers: dict[str, str]) -> dict[str, str]:
    return {k: ("<redacted>" if _secret(k) else v) for k, v in headers.items()}


class IdentityMiddleware:
    """Pure ASGI middleware (keeps SSE streaming intact) that captures request headers and
    refuses requests the identity rule rejects (``strict``: ``STRICT_IDENTITY``)."""

    def __init__(self, app: ASGIApp, *, strict: bool = False) -> None:
        self.app = app
        self.strict = strict

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(Headers(scope=scope))
        names = frozenset(headers)
        if names not in _seen_header_sets:
            _seen_header_sets.add(names)
            logger.info("New request header set on %s: %s", scope.get("path"), redacted_headers(headers))
        try:
            resolve_identity(headers, strict=self.strict)
        except IdentityError as e:
            # A security event, not a retryable error: header names only, never values.
            logger.warning("Refused request on %s: %s (security_event=%s)", scope.get("path"), e.detail, e.reason)
            await JSONResponse({"detail": e.detail, "reason": e.reason}, status_code=e.status)(scope, receive, send)
            return
        token = _current_headers.set(headers)
        try:
            await self.app(scope, receive, send)
        finally:
            _current_headers.reset(token)


def scope_for(user: str) -> str:
    return "user:" + hashlib.sha256(user.encode()).hexdigest()[:32]


def current_user() -> tuple[str, str | None]:
    """Return ``(user, source_header)`` for the in-flight request."""
    user, source = resolve_identity(_current_headers.get())
    return (user, source) if user else (get_settings().default_user, None)


def current_scope() -> str:
    """User scope (the authorization boundary for threads) for the in-flight request."""
    user, _ = current_user()
    return scope_for(user)


def current_caller() -> Caller:
    """The caller of the in-flight request; transports hand this to the run function."""
    user, source = current_user()
    return Caller(user=user, scope=scope_for(user), source_header=source, headers=_current_headers.get())


def whoami() -> dict[str, Any]:
    user, source = current_user()
    headers = _current_headers.get()
    return {
        "user": user,
        "source_header": source,
        "scope": current_scope(),
        "headers": redacted_headers(headers),
    }
