"""Who a run is for (``Caller``) and the credential vocabulary: what a tool needs
(``CredentialSpec``), what it gets (``Credential``), the resolver protocol and the errors that
drive the ``credential_required`` interrupt. The chain and the middleware are in
``backend/platform/credentials``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol, override, runtime_checkable

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool

Kind = Literal["token", "basic", "fields", "datarobot_credential"]

# A credential this close to its expiry is treated as already expired (fetched again).
EXPIRY_MARGIN = 60.0


def cache_seconds() -> float:
    """``CREDENTIAL_CACHE_SECONDS`` (default 60): how long an in-memory token cache reuses a token
    after obtaining it, measured on a monotonic clock; 0 turns reuse off. A token within
    ``EXPIRY_MARGIN`` of its expiry is not reused either. Read by ``RunCredentials``,
    ``PlatformOAuth`` and ``core.xaa.RunTokens``."""
    raw = os.getenv("CREDENTIAL_CACHE_SECONDS", "").strip()
    try:
        seconds = float(raw) if raw else 60.0
    except ValueError:
        raise ValueError(f"CREDENTIAL_CACHE_SECONDS must be a number of seconds, got {raw!r}") from None
    if seconds < 0:
        raise ValueError(f"CREDENTIAL_CACHE_SECONDS must not be negative, got {raw!r}")
    return seconds


METADATA_KEY = "credential_spec"
# The caller's IdP token, set by the predictions gateway (clients cannot send it).
EXTERNAL_HEADER = "x-datarobot-external-access-token"


def provider_header(provider: str) -> str:
    """The request header that carries the caller's token for ``provider``."""
    return f"x-datarobot-{re.sub(r'[^a-z0-9]', '-', provider.lower())}-access-token"


# The stable user id the DataRobot edge sets; the other identity headers are mutable.
STABLE_IDENTITY_HEADER = "x-datarobot-user-id"


@dataclass(frozen=True)
class Caller:
    """The end user a request (and so a run) acts for."""

    user: str
    # Authorization boundary for threads and per-user storage, e.g. "user:<hash>".
    scope: str
    source_header: str | None = None
    headers: dict[str, str] = field(default_factory=dict, repr=False, compare=False)

    @property
    def stable(self) -> bool:
        """The user came from ``STABLE_IDENTITY_HEADER``, not an email or login header."""
        return self.source_header == STABLE_IDENTITY_HEADER


@dataclass(frozen=True)
class CredentialSpec:
    """What a tool needs, never where it comes from."""

    kind: Kind = "token"
    # OAuth provider type or name for "token"; the credential's name otherwise.
    provider: str | None = None
    scopes: tuple[str, ...] = ()
    # For "fields" and "datarobot_credential", e.g. ("user", "password").
    fields: tuple[str, ...] = ()
    # What the credential is for (datastore id, audience, ...), shown as the interrupt's source.
    target: str | None = None

    def field_names(self) -> tuple[str, ...]:
        return {"token": ("access_token",), "basic": ("user", "password")}.get(self.kind, self.fields)

    @property
    def name(self) -> str:
        return self.provider or self.target or self.kind


@dataclass(frozen=True, repr=False)
class Credential:
    """Secret values plus where they came from. ``repr``/``str`` show field names only."""

    values: Mapping[str, str] = field(compare=False)
    # Name of the resolver that produced it (the chain asks that one to invalidate it).
    source: str = ""
    expires_at: datetime | None = None

    @property
    def token(self) -> str:
        return self.values["access_token"]

    def expiring(self, margin: float = EXPIRY_MARGIN) -> bool:
        """True when ``expires_at`` is within ``margin`` seconds (or past). No expiry: never."""
        return self.expires_at is not None and (self.expires_at - datetime.now(UTC)).total_seconds() <= margin

    @override
    def __repr__(self) -> str:
        return f"Credential(source={self.source!r}, fields={sorted(self.values)})"

    __str__ = __repr__


def _spec(spec: CredentialSpec | str) -> CredentialSpec:
    return CredentialSpec("token", spec) if isinstance(spec, str) else spec


class CredentialUnavailable(Exception):
    """No resolver has a credential for ``spec``, and none can get one with the user's help.
    The message never names env vars or headers: it may reach the model."""

    def __init__(self, spec: CredentialSpec | str, tried: tuple[str, ...] = ()) -> None:
        self.spec = _spec(spec)
        super().__init__(f"No {self.spec.name} credential for this user")
        self.tried = tuple(tried)

    @property
    def name(self) -> str:
        return self.spec.name


class CredentialNeeded(CredentialUnavailable):
    """The user can supply it: ``acquire`` tells the browser how (``{"method": "oauth", ...}``).
    Becomes a ``credential_required`` interrupt."""

    def __init__(self, spec: CredentialSpec | str, acquire: Mapping[str, Any], message: str | None = None) -> None:
        super().__init__(spec)
        self.acquire = dict(acquire)
        self.message = message


class CredentialError(CredentialUnavailable):
    """A resolver failed (service down, timeout) and no other had it: probably temporary. The
    cause is chained, never put in the message."""

    def __init__(self, spec: CredentialSpec | str, tried: tuple[str, ...] = ()) -> None:
        super().__init__(spec, tried)
        self.args = (f"Could not get the {self.spec.name} credential right now (temporary error)",)


class CredentialRejected(Exception):
    """Raised by a tool when the target refused the credential (401/403). The middleware
    invalidates it and resolves once more, then asks the user. Pass the rejected
    ``credential`` when the tool has it."""

    def __init__(
        self, spec: CredentialSpec | str, detail: str | None = None, *, credential: Credential | None = None
    ) -> None:
        self.spec = _spec(spec)
        super().__init__(detail or f"The {self.spec.name} credential was rejected")
        self.credential = credential


# ── the ``credential_required`` interrupt (contract: docs/guides/credentials.md) ──
REASON = "credential_required"
IDENTITY_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string"},
        "provider": {"type": ["string", "null"]},
        "target": {"type": ["string", "null"]},
        "scopes": {"type": "array", "items": {"type": "string"}},
        "fields": {"type": "array", "items": {"type": "string"}},
    },
}
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"acquired": {"type": "boolean"}, "credential": IDENTITY_SCHEMA},
    "required": ["acquired", "credential"],
}


def spec_identity(spec: CredentialSpec) -> dict[str, Any]:
    """Which credential an interrupt asks for; the answer echoes it back (no secret in it)."""
    return {
        "kind": spec.kind,
        "provider": spec.provider,
        "target": spec.target,
        "scopes": list(spec.scopes),
        "fields": list(spec.fields),
    }


def names_credential(answer: Any) -> bool:
    """A ``credential_required`` answer (it echoes the identity it was asked for)."""
    return isinstance(answer, dict) and isinstance(answer.get("credential"), dict)


def answer_acquired(answer: Any) -> bool:
    return isinstance(answer, dict) and answer.get("acquired") is True


def answer_matches(answer: Any, spec: CredentialSpec) -> bool:
    """The answer is for ``spec``: it echoes the identity of the interrupt that asked for it."""
    return isinstance(answer, dict) and bool(answer.get("credential") == spec_identity(spec))


def interrupt_payload(exc: CredentialNeeded, call: Mapping[str, Any]) -> dict[str, Any]:
    """The interrupt for ``exc``; ``call`` names the tool call that needs it (``name``, ``id``)."""
    spec = exc.spec
    provider = spec.provider or spec.name
    return {
        "reason": REASON,
        "credential": spec_identity(spec),
        "source": spec.target or provider,
        "provider": provider,
        "acquire": dict(exc.acquire),
        "tool": call.get("name"),
        "tool_call": call.get("id"),
        # ag-ui-langgraph reads only this spelling into the AG-UI interrupt's toolCallId.
        "tool_call_id": call.get("id"),
        "message": exc.message or f"Connect your {provider} account to continue.",
        "response_schema": RESPONSE_SCHEMA,
    }


def requires_credential(spec: CredentialSpec) -> Callable[[BaseTool], BaseTool]:
    """Declare the credential a tool needs (put it above ``@tool``). It is resolved before the
    tool runs, so the run pauses before any side effect; the tool reads it with
    ``await runtime.context.credential(spec)``. Catch ``CredentialUnavailable`` only to
    degrade, and let ``CredentialNeeded`` propagate, or the run never asks the user."""

    def decorate(tool: BaseTool) -> BaseTool:
        tool.metadata = {**(tool.metadata or {}), METADATA_KEY: spec}
        return tool

    return decorate


@runtime_checkable
class RunContext(Protocol):
    """``runtime.context`` in tools and middleware: who the run is for, their credentials, and
    each tool call's idempotency key. A tool passes ``runtime.tool_call_id`` and gets the same key
    on every replay of that call, and a different one for any other call while the provider's tool
    call ids are unique within the thread. ``backend.server.context.RunContext`` implements it; see
    there for what the key is made of."""

    caller: Caller
    thread_id: str

    async def credential(self, spec: CredentialSpec) -> Credential: ...
    async def token(self, name: str) -> str: ...
    def idempotency_key(self, tool_call_id: str | None) -> str: ...


@runtime_checkable
class ResolveContext(Protocol):
    """What a resolver may read about the run."""

    @property
    def caller(self) -> Caller: ...


class CredentialResolver(Protocol):
    """One rung of the chain. ``resolve`` returns a ``Credential``, ``None`` (not mine, or
    nothing yet), or raises ``CredentialNeeded``. Optional: ``async invalidate(spec, ctx,
    credential, *, repeated) -> bool`` (True: the grant was dropped, so resolving again asks the
    user), ``async aclose()``, and ``serves(spec) -> bool`` for the startup check."""

    name: str

    async def resolve(self, spec: CredentialSpec, ctx: ResolveContext) -> Credential | None: ...
