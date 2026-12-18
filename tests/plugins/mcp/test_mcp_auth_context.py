"""The agent-signed X-DataRobot-Authorization-Context: HS256, AuthCtx-shaped claims, readable
by drmcputils' AuthContextHeaderHandler with the same secret."""

from __future__ import annotations

import logging
import warnings

import jwt
import pytest
from datarobot.auth.session import AuthCtx

from backend.platform.identity import Caller
from plugins.mcp.auth_context import HEADER, AuthContextSigner, claims

SECRET = "test-secret-0123456789abcdef-0123456789"  # gitleaks:allow; >= 32 bytes: no pyjwt key-length warning
ALICE = Caller(
    "alice@example.com",
    "user:a",
    "x-user-email",
    headers={"x-datarobot-user-id": "u-alice", "x-datarobot-username": "Alice A", "x-user-email": "alice@example.com"},
)


def decode(token: str, secret: str = SECRET) -> dict:
    return jwt.decode(token, secret, algorithms=["HS256"])


def test_signs_hs256_with_the_callers_identity():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no InsecureKeyLengthWarning, no other warning
        headers = AuthContextSigner(SECRET).header(ALICE)
    assert list(headers) == [HEADER]
    token = headers[HEADER]
    assert jwt.get_unverified_header(token)["alg"] == "HS256"
    decoded = decode(token)
    assert decoded["user"] == {"id": "u-alice", "email": "alice@example.com", "name": "Alice A"}
    assert decoded["identities"] == [] and decoded["exp"] - decoded["iat"] == 300
    ctx = AuthCtx(**decoded)
    assert (ctx.user.id, ctx.user.email) == ("u-alice", "alice@example.com")
    with pytest.raises(jwt.InvalidSignatureError):
        decode(token, "another-secret-0123456789abcdef-0123")


def test_never_carries_a_token():
    decoded = decode(AuthContextSigner(SECRET).header(ALICE)[HEADER])
    assert "api_key" not in decoded["metadata"] and "api_key" not in str(decoded)


def test_identity_without_gateway_headers():
    assert claims(Caller("local-dev", "user:l"), now=0)["user"] == {"id": "local-dev", "email": ""}
    assert claims(Caller("bob@example.com", "user:b"), now=0)["user"] == {
        "id": "bob@example.com",
        "email": "bob@example.com",
    }


def test_expired_context_is_rejected():
    token = jwt.encode(claims(ALICE, ttl=1, now=0), SECRET, algorithm="HS256")
    with pytest.raises(jwt.ExpiredSignatureError):
        decode(token)


def test_no_secret_omits_the_header_and_warns_once(caplog):
    caplog.set_level(logging.WARNING, logger="plugins.mcp.auth_context")
    signer = AuthContextSigner(None)
    assert signer.header(ALICE) == {} and signer.header(ALICE) == {}
    assert [r.getMessage() for r in caplog.records] == [
        f"SESSION_SECRET_KEY unset: {HEADER} is not sent to MCP servers"
    ]


def test_short_secret_warns_but_signs(caplog):
    caplog.set_level(logging.WARNING, logger="plugins.mcp.auth_context")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pyjwt's own InsecureKeyLengthWarning
        headers = AuthContextSigner("short").header(ALICE)
    assert HEADER in headers and "shorter than 32 bytes" in caplog.text
    assert "short" not in caplog.text.replace("shorter", "")


def test_drmcputils_handler_reads_it():
    """Optional (datarobot-genai is not a dependency): run with
    ``uv run --with datarobot-genai==0.29.54 --with aiohttp pytest tests/plugins/mcp/test_mcp_auth_context.py``."""
    auth = pytest.importorskip("datarobot_genai.core.utils.auth")
    token = AuthContextSigner(SECRET).header(ALICE)[HEADER]
    ctx = auth.AuthContextHeaderHandler(secret_key=SECRET).get_context({HEADER: token})
    assert ctx is not None and (ctx.user.id, ctx.user.email) == ("u-alice", "alice@example.com")
    wrong = "wrong-secret-0123456789abcdef-01"  # gitleaks:allow
    assert auth.AuthContextHeaderHandler(secret_key=wrong).get_context({HEADER: token}) is None
