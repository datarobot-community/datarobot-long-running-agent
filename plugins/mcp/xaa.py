"""Cross-application access (XAA) for MCP servers with ``auth: xaa``: each call's
``Authorization`` is the caller's IdP token exchanged (``core.xaa``) for one scoped to the server.
With ``forward_inbound_headers`` it also carries the caller's ``x-datarobot-*`` request headers
(``inbound_headers``), as v1's ``forward_inbound_headers`` does.

The exchange settings are the server's ``xaa`` when set, else its protected-resource metadata
(RFC 9728, ``<server>/.well-known/oauth-protected-resource``, ``/mcp`` dropped), fetched on first
use and kept (``lazy_params``): its ``cross_application_access`` block plus ``scopes_supported`` as
the scopes.
``scopes_supported`` is what the server publishes for this: the scopes the exchange's second step
needs and the ones its tools require. Asking for the block's ``token_request.scopes`` alone gets a
token that opens no tool.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit

import httpx

from core.credentials import EXTERNAL_HEADER, CredentialSpec
from core.xaa import PRIVATE_KEY_JWT, AgentKey, FlowParams, RunTokens, exchange

logger = logging.getLogger(__name__)

METADATA_KEY = "cross_application_access"
RETRY_AFTER = 60.0  # seconds a failed metadata fetch is remembered before the next try


def metadata_url(server_url: str) -> str:
    parts = urlsplit(server_url)
    path = parts.path.rstrip("/")
    path = path.removesuffix("/mcp")
    return f"{parts.scheme}://{parts.netloc}{path}/.well-known/oauth-protected-resource"


def params_from_metadata(doc: dict[str, Any]) -> FlowParams:
    if not (block := doc.get(METADATA_KEY)):
        raise ValueError(
            f"The MCP server's metadata has no {METADATA_KEY!r} block; set the server's xaa in workflow.yaml instead"
        )
    if missing := [k for k in ("token_exchange", "token_request") if k not in block]:
        raise ValueError(f"The MCP server's {METADATA_KEY!r} block is missing {', '.join(missing)}")
    exchange_, request = block["token_exchange"], block["token_request"]
    published = doc.get("scopes_supported") or []  # none: ask for none, the IdP decides
    return FlowParams(
        trusted_issuer=exchange_["trusted_issuer"],
        exchange_audience=exchange_["audience"],
        token_url=request["token_url"],
        target_audience=request.get("audience"),
        scopes=[s for s in published if isinstance(s, str) and s.strip()],
        token_endpoint_auth_method=block.get("token_endpoint_auth_method", PRIVATE_KEY_JWT),
    )


async def fetch_params(server_url: str, client: httpx.AsyncClient, *, timeout: float) -> FlowParams:
    response = await client.get(metadata_url(server_url), timeout=timeout)
    response.raise_for_status()
    return params_from_metadata(response.json())


def lazy_params(
    name: str,
    server_url: str,
    client: httpx.AsyncClient,
    *,
    timeout: float,
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[], Awaitable[FlowParams]]:
    """The server's settings, fetched on first use and kept once read. A failure is kept for
    ``RETRY_AFTER`` seconds: runs in that window skip the server, the next one tries again."""
    lock = asyncio.Lock()
    got: list[FlowParams] = []
    failed: list[tuple[float, Exception]] = []

    async def load() -> FlowParams:
        async with lock:
            if got:
                return got[0]
            if failed and clock() - failed[0][0] < RETRY_AFTER:
                raise failed[0][1]
            try:
                got.append(await fetch_params(server_url, client, timeout=timeout))
            except Exception as exc:
                why = exc if isinstance(exc, ValueError) else type(exc).__name__  # an HTTP error may echo headers
                logger.warning("MCP server %s: no XAA settings (%s); retried after %gs", name, why, RETRY_AFTER)
                failed[:] = [(clock(), exc)]
                raise
            return got[0]

    return load


def inbound_headers(headers: dict[str, str]) -> dict[str, str]:
    """The caller's ``x-datarobot-*`` request headers, without the IdP token: the server gets the
    exchanged one."""
    return {k: v for k, v in headers.items() if k.lower().startswith("x-datarobot-") and k.lower() != EXTERNAL_HEADER}


def header_source(
    params: Callable[[], Awaitable[FlowParams]],
    key: AgentKey,
    subject: CredentialSpec,
    client: httpx.AsyncClient,
    *,
    forward_inbound: bool = False,
):
    """A ``client.HeaderSource`` sending the exchanged token, with the settings ``params()`` gives,
    and with ``forward_inbound`` the caller's ``inbound_headers``. The caller's IdP token is the
    chain's ``subject``; without one, ``CredentialUnavailable``."""

    tokens = RunTokens()

    async def make(token: str) -> str:
        return await exchange(await params(), token, key, client)

    async def source(ctx: Any) -> dict[str, str]:
        token = (await ctx.credential(subject)).token
        headers = inbound_headers(ctx.caller.headers) if forward_inbound else {}
        return headers | {"Authorization": f"Bearer {await tokens.get(ctx, '', token, lambda: make(token))}"}

    source.forget = lambda ctx: tokens.drop(ctx, "")  # ty: ignore[missing-attribute]  # the server rejected it

    return source
