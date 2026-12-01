"""Per-call MCP request headers, resolved through the credential seam for the run's caller.

Order follows drmcputils (``MCPConfig._build_authenticated_headers``): forwarded per-provider
tokens, then ``Authorization: Bearer <DR token>``, then ``X-DataRobot-Authorization-Context``.

The Bearer token is the caller's (``ctx.credential(token_spec)``) when the chain has one, else
the plugin's private ``fallback`` resolver (the app token, ``DATAROBOT_API_TOKEN``). The fallback
is deliberately not a chain resolver: in the chain it would hand the app owner's token to every
tool that asks for the same spec and silence their ``credential_required``. Under
``STRICT_IDENTITY`` there is no fallback.

Forwarded providers are opt-in (``forward``); one the chain can't resolve is left out, and
never prompts the user.

Mechanics: imports nothing from ``backend.*``; the run context and resolver are Protocols, and the
spec and the "unavailable" exception types come from the glue.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Protocol

from core.credentials import Credential

from .auth_context import AuthContextSigner, Caller

logger = logging.getLogger(__name__)


class RunCtx(Protocol):
    @property
    def caller(self) -> Caller: ...

    async def credential(self, spec: Any) -> Credential: ...


class Resolver(Protocol):
    async def resolve(self, spec: Any, ctx: Any) -> Credential | None: ...


async def bearer(ctx: RunCtx, spec: Any, fallback: Resolver | None, skip: tuple[type[BaseException], ...]) -> str:
    try:
        return (await ctx.credential(spec)).token
    except skip:
        if fallback is None or (credential := await fallback.resolve(spec, ctx)) is None:
            raise
        return credential.token


async def call_headers(
    ctx: RunCtx,
    *,
    token_spec: Any,
    fallback: Resolver | None,
    forward: Mapping[str, Any],
    skip: tuple[type[BaseException], ...],
    signer: AuthContextSigner,
) -> dict[str, str]:
    """``forward`` maps a header name to the spec whose token it carries."""
    headers: dict[str, str] = {}
    for name, spec in forward.items():
        try:
            headers[name] = (await ctx.credential(spec)).token
        except skip:
            continue
    headers["Authorization"] = f"Bearer {await bearer(ctx, token_spec, fallback, skip)}"
    headers.update(signer.header(ctx.caller))
    logger.debug("MCP call headers: %s", header_names(headers))
    return headers


def header_names(headers: Mapping[str, str]) -> list[str]:
    """For logs: names only, never values."""
    return sorted(headers)
