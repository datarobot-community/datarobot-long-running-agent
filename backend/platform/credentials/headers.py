"""``ForwardedHeaders``: tokens that arrived on the request.

``X-DataRobot-External-Access-Token`` is the caller's IdP JWT, set by the gateway (the
predictions gateway, or Envoy on enclaves) when the caller sent it as ``Authorization: Bearer``
(clients cannot send the header itself; the gateway drops it). It is
served as the token of one configured provider (default ``external``).

``x-datarobot-<provider>-access-token`` are the per-provider headers drtools reads. The gateway
does not denylist them, so any caller can send one: it is their own token (no escalation),
but it would shadow later resolvers (PlatformOAuth) for that provider, so each provider must
be opted in.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime

from core.credentials import (
    EXTERNAL_HEADER,
    Credential,
    CredentialNeeded,
    CredentialSpec,
    ResolveContext,
    provider_header,
)
from core.xaa import unverified_claims


class ForwardedHeaders:
    name = "headers"

    def __init__(self, external_provider: str | None = "external", providers: Iterable[str] = ()) -> None:
        self.external_provider = external_provider
        self.providers = frozenset(providers)

    def _header(self, spec: CredentialSpec) -> str | None:
        if spec.kind != "token" or not spec.provider:
            return None
        if spec.provider == self.external_provider:
            return EXTERNAL_HEADER
        return provider_header(spec.provider) if spec.provider in self.providers else None

    def tokens(self, headers: Mapping[str, str]) -> dict[str, str]:
        """The request's tokens, by provider (what ``StoredTokens.remember`` keeps)."""
        lowered = {k.lower(): v.strip() for k, v in (headers or {}).items()}
        providers = [*([self.external_provider] if self.external_provider else []), *self.providers]
        found = {p: lowered.get(self._header(CredentialSpec("token", p)) or "", "") for p in providers}
        return {p: v for p, v in found.items() if v}

    def serves(self, spec: CredentialSpec) -> bool:
        """A request may carry ``spec``'s token (whether a given one does is up to the caller)."""
        return self._header(spec) is not None

    async def resolve(self, spec: CredentialSpec, ctx: ResolveContext) -> Credential | None:
        if (header := self._header(spec)) is None:
            return None
        headers = {k.lower(): v for k, v in (ctx.caller.headers or {}).items()}
        if not (value := headers.get(header, "").strip()):
            return None
        exp = _exp(value)
        if exp is not None and exp <= time.time():
            return None  # expired: a later resolver (stored, then signin) gets its turn
        expires = datetime.fromtimestamp(exp, UTC) if exp is not None else None
        return Credential({"access_token": value}, source=self.name, expires_at=expires)


def _exp(token: str) -> float | None:
    """A JWT's ``exp``; None for other tokens."""
    try:
        exp = unverified_claims(token).get("exp")
    except ValueError:
        return None
    return float(exp) if isinstance(exp, int | float) else None


class SignIn:
    """The last rung for the caller's IdP token (``EXTERNAL_TOKEN_PROVIDER``): when neither this
    request (``headers``) nor an earlier one (``stored``) has it, nor ``platform_oauth``, the run
    pauses with ``credential_required`` (``acquire.method: signin``). The answer is a new request,
    and ``headers`` serves the token when that request carries it. The gateway sets it only for a
    caller that sent the IdP token as ``Authorization: Bearer`` (an API or A2A client), never for
    a browser session, so a browser's answer brings none and the call ends with an error."""

    name = "signin"

    def __init__(self, external_provider: str | None = "external") -> None:
        self.external_provider = external_provider

    def serves(self, spec: CredentialSpec) -> bool:
        return spec.kind == "token" and spec.provider is not None and spec.provider == self.external_provider

    async def resolve(self, spec: CredentialSpec, ctx: ResolveContext) -> Credential | None:
        if not self.serves(spec):
            return None
        raise CredentialNeeded(
            spec,
            {"method": "signin", "provider": spec.provider},
            "This needs your identity provider token, which this request didn't carry. "
            "Answer from a client that sends it to continue.",
        )
