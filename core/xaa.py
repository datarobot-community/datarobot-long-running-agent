"""Cross-application access (XAA) token exchange, shared by the a2a and mcp plugins. How it works:
``docs/concepts/xaa.md``. pyjwt, httpx and okta-client-python are imported on the first exchange."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast, override
from weakref import WeakKeyDictionary

from core.config import parse_list
from core.credentials import EXPIRY_MARGIN, EXTERNAL_HEADER, cache_seconds

if TYPE_CHECKING:
    import httpx

logger = logging.getLogger(__name__)

JWT_BEARER_GRANT = "urn:ietf:params:oauth:grant-type:jwt-bearer"
TOKEN_EXCHANGE_GRANT = "urn:ietf:params:oauth:grant-type:token-exchange"
ID_JAG_TOKEN_TYPE = "urn:ietf:params:oauth:token-type:id-jag"
ACCESS_TOKEN_TYPE = "urn:ietf:params:oauth:token-type:access_token"
CLIENT_ASSERTION_TYPE = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
PRIVATE_KEY_JWT = "private_key_jwt"
TIMEOUT = 30.0  # seconds per token request
IMPLS = ("okta_sdk", "http")  # XAA_TOKEN_EXCHANGE_IMPL values; the first is the default
ENV_FIELDS = ("TRUSTED_ISSUER", "EXCHANGE_AUDIENCE", "TOKEN_URL")  # required; the rest are optional
EXPIRY_LEEWAY = 30  # seconds past a caller token's exp still sent to the IdP


class XAAError(RuntimeError):
    """The exchange failed. The message names the step and the IdP's reason, never a token."""


class SubjectTokenExpired(XAAError):
    """The caller's IdP token is past its ``exp``: the user has to sign in again. Nothing was sent."""


@dataclass(frozen=True)
class FlowParams:
    """One target's XAA settings: what the agent card's ``oauth2`` scheme and XAA extension, or
    an MCP server's protected-resource metadata, publish."""

    trusted_issuer: str  # org AS issuer; step 1's token endpoint is under it
    exchange_audience: str  # custom AS issuer: the ID-JAG's audience
    token_url: str  # custom AS token endpoint (step 2)
    target_audience: str | None = None  # sent as `resource` in step 1 when set
    scopes: list[str] = field(default_factory=lambda: ["read_data"])
    token_endpoint_auth_method: str = PRIVATE_KEY_JWT

    @classmethod
    def from_env(cls, prefix: str) -> FlowParams | None:
        """The ``<prefix>*`` settings. None when unset; partly set is a startup error.
        ``TRUSTED_ISSUER`` alone is not partly set: it is also ``AgentKey.issuer``."""
        values = {name: os.getenv(prefix + name, "").strip() for name in ENV_FIELDS}
        if not any(value for name, value in values.items() if name != "TRUSTED_ISSUER"):
            return None
        if missing := [prefix + name for name, value in values.items() if not value]:
            raise ValueError(f"XAA is partly configured; set {', '.join(missing)}")
        method = os.getenv(prefix + "TOKEN_ENDPOINT_AUTH_METHOD", "").strip() or PRIVATE_KEY_JWT
        if method != PRIVATE_KEY_JWT:
            raise ValueError(f"{prefix}TOKEN_ENDPOINT_AUTH_METHOD: only {PRIVATE_KEY_JWT} is supported")
        scopes = os.getenv(prefix + "SCOPES")
        return cls(
            trusted_issuer=values["TRUSTED_ISSUER"],
            exchange_audience=values["EXCHANGE_AUDIENCE"],
            token_url=values["TOKEN_URL"],
            target_audience=os.getenv(prefix + "TOKEN_AUDIENCE", "").strip() or None,
            scopes=parse_list(scopes) if scopes is not None else ["read_data"],
            token_endpoint_auth_method=method,
        )


def _env(name: str) -> str:
    return os.getenv(name, "").strip()


@dataclass(frozen=True, repr=False)
class AgentKey:
    """The agent's Okta workload principal and private JWK. ``repr`` hides the key."""

    principal_id: str
    jwk: dict[str, Any]
    impl: str = IMPLS[0]  # XAA_TOKEN_EXCHANGE_IMPL
    issuer: str = ""  # XAA_TRUSTED_ISSUER: the only org AS ``exchange`` sends a caller's token to

    @classmethod
    def from_env(cls) -> AgentKey:
        """Stripped: a secret file's trailing newline would end up in the assertion's ``iss``."""
        principal, raw = _env("IDP_AGENT_ID"), _env("IDP_AGENT_PRIVATE_KEY_JWK")
        if not principal or not raw:
            raise ValueError("XAA needs IDP_AGENT_ID and IDP_AGENT_PRIVATE_KEY_JWK")
        if not (issuer := _env("XAA_TRUSTED_ISSUER")):
            raise ValueError("XAA needs XAA_TRUSTED_ISSUER, the Okta org the agent sends users' tokens to")
        impl = (os.getenv("XAA_TOKEN_EXCHANGE_IMPL") or IMPLS[0]).strip().lower()
        if impl not in IMPLS:
            raise ValueError(f"XAA_TOKEN_EXCHANGE_IMPL must be one of {', '.join(IMPLS)}, got {impl!r}")
        return cls(principal, parse_jwk(raw), impl, issuer)

    @override
    def __repr__(self) -> str:
        return f"AgentKey(principal_id={self.principal_id!r}, impl={self.impl!r})"

    def assertion(self, audience: str) -> str:
        """A ``private_key_jwt`` client assertion for ``audience`` (a token URL), valid 60s.
        Errors are raised ``from None`` so key material never reaches a traceback."""
        import jwt
        from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey
        from jwt.algorithms import RSAAlgorithm

        try:
            key = cast(RSAPrivateKey, RSAAlgorithm.from_jwk(json.dumps(self.jwk)))
        except Exception:  # noqa: BLE001
            raise ValueError("IDP_AGENT_PRIVATE_KEY_JWK is not an RSA private JWK") from None
        now = int(time.time())
        claims = {
            "iss": self.principal_id,
            "sub": self.principal_id,
            "aud": audience,
            "iat": now,
            "exp": now + 60,
            "jti": str(uuid.uuid4()),
        }
        try:
            return jwt.encode(claims, key, algorithm="RS256", headers={"kid": self.jwk.get("kid"), "typ": "JWT"})
        except Exception:  # noqa: BLE001
            raise ValueError("Could not sign the client assertion") from None


def parse_jwk(raw: str) -> dict[str, Any]:
    """A JWK given as base64-encoded JSON or as raw JSON."""
    for decode in (lambda s: base64.b64decode(s).decode(), lambda s: s):
        try:
            value = json.loads(decode(raw))
        except Exception:  # noqa: BLE001, S112 - try the next format
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("IDP_AGENT_PRIVATE_KEY_JWK must be base64-encoded JSON or raw JSON")


def idp_token(headers: Mapping[str, str]) -> str | None:
    """The caller's IdP token from ``EXTERNAL_HEADER`` (bare, or ``Bearer <token>``), else None."""
    lowered = {k.lower(): v for k, v in headers.items()}
    raw = (lowered.get(EXTERNAL_HEADER) or "").strip()
    scheme, _, rest = raw.partition(" ")
    return (rest.strip() if scheme.lower() == "bearer" else raw) or None


def unverified_claims(token: str) -> dict[str, Any]:
    """A JWT's claims, decoded without checking the signature (the gateway checked it). Raises
    ``ValueError`` when ``token`` isn't a JWT."""
    try:
        payload = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except Exception:  # noqa: BLE001
        raise ValueError("not a JWT") from None
    if not isinstance(claims, dict):
        raise ValueError("not a JWT")
    return claims


def audiences(claims: Mapping[str, Any]) -> list[str]:
    """``aud`` as a list of strings. Callers compare entries for equality, never substrings."""
    raw = claims.get("aud")
    values = [raw] if isinstance(raw, str) else raw if isinstance(raw, list) else []
    return [v for v in values if isinstance(v, str)]


def step1_payload(params: FlowParams, subject_token: str, assertion: str) -> dict[str, str]:
    payload = {
        "grant_type": TOKEN_EXCHANGE_GRANT,
        "subject_token": subject_token,
        "subject_token_type": ACCESS_TOKEN_TYPE,
        "requested_token_type": ID_JAG_TOKEN_TYPE,
        "audience": params.exchange_audience,
        "scope": " ".join(params.scopes),
        "client_assertion_type": CLIENT_ASSERTION_TYPE,
        "client_assertion": assertion,
    }
    if params.target_audience:
        payload["resource"] = params.target_audience
    return payload


def _token(response: httpx.Response, step: int, url: str) -> str:
    if response.is_error:
        try:
            body = response.json()
            detail = body.get("error_description") or body.get("error") or response.text
        except Exception:  # noqa: BLE001
            detail = response.text
        raise XAAError(f"Token exchange step {step} failed at {url}: HTTP {response.status_code}: {detail}")
    return str(response.json()["access_token"])


class RunTokens:
    """Exchanged tokens per run and target: ``docs/concepts/xaa.md#limitations``. Keyed weakly on the
    run's credentials object, so they go with the run."""

    def __init__(self, *, max_age: float | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_age = cache_seconds() if max_age is None else max_age
        self._clock = clock
        # run -> target -> (token, its exp, when it was exchanged)
        self._runs: WeakKeyDictionary[Any, dict[str, tuple[str, float, float]]] = WeakKeyDictionary()

    async def get(self, ctx: Any, target: str, subject_token: str, make: Callable[[], Awaitable[str]]) -> str:
        _check_not_expired(subject_token)  # before reuse: an expired caller gets no cached token
        run = self._runs.setdefault(getattr(ctx, "credentials", ctx), {})  # one object per run
        token, exp, obtained = run.get(target, ("", 0.0, 0.0))
        if exp - EXPIRY_MARGIN <= time.time() or self._clock() - obtained >= self.max_age:
            token, obtained = await make(), self._clock()
            try:
                exp = float(unverified_claims(token).get("exp") or 0)
            except (ValueError, TypeError):
                exp = 0.0
            run[target] = (token, exp, obtained)
        return token

    def drop(self, ctx: Any, target: str) -> bool:
        """Forget the run's token for ``target``; True when there was one."""
        return self._runs.get(getattr(ctx, "credentials", ctx), {}).pop(target, None) is not None


def rejected(exc: BaseException) -> bool:
    """``exc``, or anything it was raised from, is an HTTP 401 or 403."""
    seen: BaseException | None = exc
    while seen is not None:
        status = getattr(seen, "status_code", None) or getattr(getattr(seen, "response", None), "status_code", None)
        if status in (401, 403):
            return True
        seen = seen.__cause__ or seen.__context__
    return False


async def exchange(
    params: FlowParams,
    subject_token: str,
    key: AgentKey,
    client: httpx.AsyncClient | None = None,
    *,
    network: Any = None,
) -> str:
    """Both steps with ``key.impl``; returns the final access token. ``client`` sends every request
    of either implementation, so its transport (retries) applies to both; ``network`` replaces it
    for the SDK (tests)."""
    if params.trusted_issuer.rstrip("/") != key.issuer.rstrip("/"):
        raise XAAError(f"Token exchange refused: issuer {params.trusted_issuer} is not XAA_TRUSTED_ISSUER")
    _check_not_expired(subject_token)
    if key.impl == "http":
        return await _exchange_http(params, subject_token, key, client)
    if network is None and client is not None:
        network = _ClientNetwork(client, asyncio.get_running_loop())
    return await _exchange_okta(params, subject_token, key, network)


class _ClientNetwork:
    """okta-client-python's ``NetworkInterface`` over an ``httpx.AsyncClient``. The SDK calls
    ``send`` in a worker thread; the request runs on ``loop``, the event loop that owns ``client``."""

    def __init__(self, client: httpx.AsyncClient, loop: asyncio.AbstractEventLoop) -> None:
        self.client, self.loop = client, loop

    def send(self, request: Any) -> Any:
        from okta_client.authfoundation.networking import RawResponse

        call = self.client.request(
            getattr(request.method, "value", str(request.method)),
            request.url,
            headers=request.headers,
            content=request.body,
            timeout=request.timeout,
        )
        response = asyncio.run_coroutine_threadsafe(call, self.loop).result()
        return RawResponse(status_code=response.status_code, headers=dict(response.headers), body=response.content)


def _check_not_expired(subject_token: str) -> None:
    try:
        exp = unverified_claims(subject_token).get("exp")
    except ValueError:
        return  # not a JWT: the IdP decides
    if isinstance(exp, int | float) and (late := time.time() - exp) > EXPIRY_LEEWAY:
        logger.warning("XAA: the caller's IdP token expired %d s ago", late)
        raise SubjectTokenExpired(f"The caller's IdP token expired {late:.0f} s ago; the caller must send a fresh one")


async def _exchange_okta(params: FlowParams, subject_token: str, key: AgentKey, network: Any = None) -> str:
    """okta-client-python's ``CrossAppAccessFlow``. The SDK finds both token endpoints by
    discovery; ``params.token_url`` is not used here."""
    from okta_client.authfoundation import LocalKeyProvider, OAuth2Client, OAuth2ClientConfiguration
    from okta_client.authfoundation.oauth2.client_authorization import ClientAssertionAuthorization
    from okta_client.authfoundation.oauth2.jwt_bearer_claims import JWTBearerClaims
    from okta_client.oauth2auth import CrossAppAccessFlow, CrossAppAccessTarget

    org_url = params.trusted_issuer.rstrip("/") + "/oauth2/v1/token"
    claims = JWTBearerClaims(issuer=key.principal_id, subject=key.principal_id, audience=org_url, expires_in=300)
    provider = LocalKeyProvider(key=key.jwk, algorithm=key.jwk.get("alg", "RS256"), key_id=key.jwk.get("kid"))
    configuration = OAuth2ClientConfiguration(
        issuer=params.trusted_issuer,
        timeout=TIMEOUT,  # the SDK's default is none: a stuck IdP would hang the call
        additional_parameters={"resource": params.target_audience} if params.target_audience else {},
        client_authorization=ClientAssertionAuthorization(assertion_claims=claims, key_provider=provider),
    )
    client = OAuth2Client(configuration=configuration, network=network)
    flow = CrossAppAccessFlow(client=client, target=CrossAppAccessTarget(issuer=params.exchange_audience))
    logger.info("XAA (okta_sdk): ID-JAG from %s for %s", params.trusted_issuer, params.exchange_audience)
    await flow.start(
        token=subject_token, token_type="access_token", audience=params.exchange_audience, scope=params.scopes
    )
    return (await flow.resume()).access_token


async def _exchange_http(
    params: FlowParams, subject_token: str, key: AgentKey, client: httpx.AsyncClient | None = None
) -> str:
    """Both steps as form posts."""
    import httpx

    org_url = params.trusted_issuer.rstrip("/") + "/oauth2/v1/token"
    owned = client is None
    http = client or httpx.AsyncClient()
    try:
        logger.info("XAA step 1: ID-JAG from %s for %s", org_url, params.exchange_audience)
        response = await http.post(
            org_url, data=step1_payload(params, subject_token, key.assertion(org_url)), timeout=TIMEOUT
        )
        id_jag = _token(response, 1, org_url)
        logger.info("XAA step 2: access token from %s", params.token_url)
        response = await http.post(
            params.token_url,
            data={
                "grant_type": JWT_BEARER_GRANT,
                "assertion": id_jag,
                "client_assertion_type": CLIENT_ASSERTION_TYPE,
                "client_assertion": key.assertion(params.token_url),
            },
            timeout=TIMEOUT,
        )
        return _token(response, 2, params.token_url)
    finally:
        if owned:
            await http.aclose()
