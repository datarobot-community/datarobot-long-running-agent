"""A fake Okta for XAA tests: the org and custom authorization servers' token endpoints on
``https://idp.test``, recording each form post; plus the agent's RSA key in the env."""

from __future__ import annotations

import base64
import json
import time
from typing import Any
from urllib.parse import parse_qsl

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from core.xaa import FlowParams

ISSUER = "https://idp.test"
CUSTOM_AS = f"{ISSUER}/oauth2/aus1"
PARAMS = FlowParams(
    trusted_issuer=ISSUER,
    exchange_audience=CUSTOM_AS,
    token_url=f"{CUSTOM_AS}/v1/token",
    target_audience="https://agent.test/aud",
    scopes=["read_data", "dr.impersonation"],
)
PRINCIPAL = "wlp-agent-1"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
JWK = {**json.loads(RSAAlgorithm.to_jwk(KEY)), "kid": "kid-1"}


# The xaa section (workflow.yaml) the fakes serve: the agent's org and the ``http`` exchange.
XAA_SECTION = {"trusted_issuer": ISSUER, "token_exchange_impl": "http"}


# The agent's key as settings (``fake_settings(**AGENT_KEY, xaa=XAA_SECTION)``).
AGENT_KEY = {
    "idp_agent_id": PRINCIPAL,
    "idp_agent_private_key_jwk": base64.b64encode(json.dumps(JWK).encode()).decode(),
}


def use_agent_key(monkeypatch) -> None:
    """``AGENT_KEY`` in env, for settings read from env (``tests.conftest.env_settings``)."""
    monkeypatch.setenv("IDP_AGENT_ID", PRINCIPAL)
    monkeypatch.setenv("IDP_AGENT_PRIVATE_KEY_JWK", base64.b64encode(json.dumps(JWK).encode()).decode())


def user_token(aud: Any = "https://agent.test/aud", **claims: Any) -> str:
    """An IdP access token as the gateway forwards it (claims are read, never verified)."""
    return jwt.encode({"sub": "ada@corp", "iss": ISSUER, "aud": aud, **claims}, "not-checked-" * 4, algorithm="HS256")


def assertion_claims(form: dict[str, str]) -> dict[str, Any]:
    """A client assertion's claims, verified with the agent's public key."""
    return jwt.decode(form["client_assertion"], KEY.public_key(), algorithms=["RS256"], options={"verify_aud": False})


class FakeIdP:
    def __init__(self, *, fail_step: int | None = None, fail_after: int = 0) -> None:
        """``fail_step`` fails that step, once ``fail_after`` exchanges have succeeded."""
        self.posts: list[tuple[str, dict[str, str]]] = []
        self.fail_step = fail_step
        self.fail_after = fail_after
        self.expires_in = 0  # > 0: final tokens are JWTs with this lifetime (cacheable)
        self.issued = 0

    def app(self) -> Starlette:
        async def token(request: Request) -> JSONResponse:
            form = dict(parse_qsl((await request.body()).decode()))
            self.posts.append((str(request.url), form))
            step = 1 if request.url.path == "/oauth2/v1/token" else 2
            if step == self.fail_step and self.issued >= 2 * self.fail_after:
                return JSONResponse({"error": "invalid_grant", "error_description": f"step {step} says no"}, 400)
            self.issued += 1
            token = f"id-jag-{self.issued}" if step == 1 else f"final-for-{form['assertion']}"
            if step == 2 and self.expires_in:
                claims = {"n": self.issued, "exp": int(time.time()) + self.expires_in}
                token = jwt.encode(claims, "not-checked-" * 4, algorithm="HS256")
            return JSONResponse({"access_token": token, "token_type": "Bearer"})

        return Starlette(
            routes=[
                Route("/oauth2/v1/token", token, methods=["POST"]),
                Route("/oauth2/aus1/v1/token", token, methods=["POST"]),
            ]
        )
