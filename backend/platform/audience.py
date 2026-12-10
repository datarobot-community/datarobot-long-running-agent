"""``AudienceCheck``: rejects a request whose IdP token was issued for another agent.

The gateway has already checked the token's signature, issuer and expiry, and forwards it in
``X-DataRobot-External-Access-Token`` (``core.xaa.idp_token``). This checks only that its ``aud``
names this agent (``xaa.token_audience`` in workflow.yaml), on every route: any run, whatever API started it,
can exchange the token. A request without one passes: it carries a DataRobot API token, and
whether a caller is authenticated is the gateway's job. On with ``xaa.claim_validation: true``.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from starlette.datastructures import Headers

from core.xaa import audiences, idp_token, unverified_claims

logger = logging.getLogger(__name__)


class AudienceCheck:
    """ASGI middleware: 401 for another ``aud``, 422 for a token that isn't a JWT."""

    def __init__(self, app: Any, audience: str) -> None:
        self.app = app
        self.audience = audience

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http" and (rejected := self._reject(scope)):
            code, detail = rejected
            body = json.dumps({"detail": detail}).encode()
            headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
            await send({"type": "http.response.start", "status": code, "headers": headers})
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send)

    def _reject(self, scope: dict[str, Any]) -> tuple[int, str] | None:
        if (token := idp_token(dict(Headers(scope=scope)))) is None:
            return None
        try:
            claims = unverified_claims(token)
        except ValueError:
            logger.warning("Inbound token rejected: not a JWT")
            return 422, "Malformed authorization token"
        if self.audience not in (aud := audiences(claims)):
            logger.warning(
                "Inbound token rejected: audience mismatch (expected %s, token aud %s, iss %s)",
                self.audience,
                aud,
                claims.get("iss"),
            )
            return 401, "Authorization audience claim validation failed"
        return None
