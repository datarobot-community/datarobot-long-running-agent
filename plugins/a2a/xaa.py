"""Cross-application access (XAA) for A2A: what the agent card publishes (the ``xaa`` section's
own flow), and reading a remote card's XAA settings. The exchange is ``core.xaa``; the inbound
audience check is ``backend.platform.audience``.

The card's auth blocks:

* XAA configured: ``securitySchemes.oauth2`` with a ``clientCredentials`` flow (``tokenUrl``,
  ``scopes``), ``security: [{oauth2: scopes}]``, and the XAA extension (uri ``JWT_BEARER_GRANT``)
  in ``capabilities.extensions`` with everything else. Clients read both halves.
* Otherwise: ``securitySchemes.bearerAuth`` (a DataRobot API token) and ``security: [{bearerAuth: []}]``.
* The internal identity extension (``workload_id``, ``Settings.workload_id``) when deployed, and the
  external identity extension when ``a2a.external_id`` is set.
"""

from __future__ import annotations

import logging
from typing import Any

from google.protobuf import json_format, struct_pb2

from a2a.types import (
    AgentCard,
    AgentExtension,
    ClientCredentialsOAuthFlow,
    HTTPAuthSecurityScheme,
    OAuth2SecurityScheme,
    OAuthFlows,
    SecurityRequirement,
    SecurityScheme,
)
from core.xaa import (
    ID_JAG_TOKEN_TYPE,
    JWT_BEARER_GRANT,
    PRIVATE_KEY_JWT,
    TOKEN_EXCHANGE_GRANT,
    FlowParams,
)

logger = logging.getLogger(__name__)

OAUTH2 = "oauth2"
OAUTH2_DESCRIPTION = (
    "OAuth 2.0 authorization utilizing RFC 7523 JWT Bearer Grant. Requires a prerequisite "
    "identity assertion via RFC 8693 Token Exchange. Refer to the capabilities.extensions "
    "block for strict execution parameters and routing."
)
BEARER = "bearerAuth"
BEARER_DESCRIPTION = "DataRobot API token supplied as an Authorization Bearer header."
XAA_DESCRIPTION = (
    "Two-Step Cross-Application Access execution parameters. "
    "Step 1: RFC 8693 Token Exchange prerequisite. "
    "Step 2: RFC 7523 JWT Bearer Grant."
)
INTERNAL_IDENTITY_URI = "urn:datarobot:agent:identity:internal"
INTERNAL_IDENTITY_DESCRIPTION = "Internal DataRobot routing and system identifiers."
EXTERNAL_IDENTITY_URI = "urn:datarobot:agent:identity:external"
EXTERNAL_IDENTITY_DESCRIPTION = "Customer-provided external agent identifiers for catalog discovery."


def _extension(uri: str, description: str, params: dict[str, Any], required: bool | None = None) -> AgentExtension:
    struct = struct_pb2.Struct()  # ty: ignore[missing-attribute]  # protobuf generates Struct at runtime
    struct.update(params)
    ext = AgentExtension(uri=uri, description=description, params=struct)
    if required is not None:
        ext.required = required
    return ext


def add_auth(
    card: AgentCard, xaa: FlowParams | None, external_id: str | None = None, workload_id: str | None = None
) -> AgentCard:
    """Add the security schemes and extensions (module docstring) to ``card``, in place."""
    requirement = SecurityRequirement()
    if xaa is None:
        scheme = SecurityScheme(
            http_auth_security_scheme=HTTPAuthSecurityScheme(scheme="bearer", description=BEARER_DESCRIPTION)
        )
        card.security_schemes[BEARER].CopyFrom(scheme)
        requirement.schemes[BEARER].SetInParent()
    else:
        flow = ClientCredentialsOAuthFlow(token_url=xaa.token_url, scopes={s: f"Permission: {s}" for s in xaa.scopes})
        scheme = SecurityScheme(
            oauth2_security_scheme=OAuth2SecurityScheme(
                description=OAUTH2_DESCRIPTION, flows=OAuthFlows(client_credentials=flow)
            )
        )
        card.security_schemes[OAUTH2].CopyFrom(scheme)
        requirement.schemes[OAUTH2].list.extend(xaa.scopes)
        params = {
            "ref": {"scheme": OAUTH2, "flow": "clientCredentials"},
            "tokenEndpointAuthMethod": xaa.token_endpoint_auth_method,
            "tokenExchange": {
                "grantType": TOKEN_EXCHANGE_GRANT,
                "requestedTokenType": ID_JAG_TOKEN_TYPE,
                "trustedIssuer": xaa.trusted_issuer,
                "audience": xaa.exchange_audience,
            },
            "tokenRequest": {"grantType": JWT_BEARER_GRANT, "audience": xaa.target_audience},
        }
        card.capabilities.extensions.append(_extension(JWT_BEARER_GRANT, XAA_DESCRIPTION, params))
    card.security_requirements.append(requirement)
    if workload_id:
        card.capabilities.extensions.append(
            _extension(
                INTERNAL_IDENTITY_URI, INTERNAL_IDENTITY_DESCRIPTION, {"workload_id": workload_id}, required=True
            )
        )
    if external_id:
        card.capabilities.extensions.append(
            _extension(EXTERNAL_IDENTITY_URI, EXTERNAL_IDENTITY_DESCRIPTION, {"id": external_id}, required=False)
        )
    return card


def redact(card: AgentCard, *, skills: bool = False) -> AgentCard:
    """The card for a caller with no user identity, in place: no identity extensions, and no
    skills unless ``skills``. The auth blocks stay, so a client still learns how to authenticate."""
    if not skills:
        del card.skills[:]
    kept = [e for e in card.capabilities.extensions if e.uri not in (INTERNAL_IDENTITY_URI, EXTERNAL_IDENTITY_URI)]
    del card.capabilities.extensions[:]
    card.capabilities.extensions.extend(kept)
    return card


def _pick(data: dict[str, Any], camel: str, snake: str) -> Any:
    return data.get(camel, data.get(snake))


def _scopes(card: AgentCard, granted: set[str]) -> list[str]:
    """The flow's scopes (protobuf keeps no map order), ordered as the card's ``security`` lists them."""
    listed = [s for r in card.security_requirements if OAUTH2 in r.schemes for s in r.schemes[OAUTH2].list]
    ordered = list(dict.fromkeys(s for s in listed if s in granted))
    return ordered + sorted(granted - set(ordered))


def card_params(card: AgentCard) -> FlowParams:
    """A remote card's XAA settings: ``tokenUrl`` and scopes from its ``oauth2`` client
    credentials flow, the rest from its XAA extension (camelCase or snake_case keys). Raises
    ``ValueError`` naming what is missing."""
    scheme = card.security_schemes.get(OAUTH2)
    if scheme is None or not scheme.HasField("oauth2_security_scheme"):
        raise ValueError("The agent card has no 'oauth2' security scheme")
    flows = scheme.oauth2_security_scheme.flows
    if not flows.HasField("client_credentials") or not flows.client_credentials.token_url:
        raise ValueError("The agent card's oauth2 scheme has no clientCredentials flow")
    ext = next((e for e in card.capabilities.extensions if e.uri == JWT_BEARER_GRANT), None)
    if ext is None:
        raise ValueError(f"The agent card has no XAA extension ({JWT_BEARER_GRANT})")
    params = json_format.MessageToDict(ext.params)
    exchange = _pick(params, "tokenExchange", "token_exchange") or {}
    request = _pick(params, "tokenRequest", "token_request") or {}
    method = _pick(params, "tokenEndpointAuthMethod", "token_endpoint_auth_method")
    issuer = _pick(exchange, "trustedIssuer", "trusted_issuer")
    missing = [
        name
        for name, value in (
            ("tokenEndpointAuthMethod", method),
            ("tokenExchange.trustedIssuer", issuer),
            ("tokenExchange.audience", exchange.get("audience")),
            ("tokenRequest.grantType", _pick(request, "grantType", "grant_type")),
        )
        if not value
    ]
    if missing:
        raise ValueError(f"The agent card's XAA extension is missing {', '.join(missing)}")
    return FlowParams(
        trusted_issuer=issuer,
        exchange_audience=exchange["audience"],
        token_url=flows.client_credentials.token_url,
        target_audience=request.get("audience") or None,
        scopes=_scopes(card, set(flows.client_credentials.scopes)),
        token_endpoint_auth_method=method or PRIVATE_KEY_JWT,
    )
