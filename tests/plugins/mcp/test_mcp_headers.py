"""Per-call MCP headers over the credential seam: order, caller token vs app-token fallback,
opt-in forwarding, and no prompt from a forwarded provider."""

from __future__ import annotations

import jwt

from backend.platform.credentials import (
    CredentialNeeded,
    CredentialSpec,
    CredentialUnavailable,
    EnvCredentials,
    ForwardedHeaders,
    RunCredentials,
    build_chain,
)
from backend.platform.identity import Caller
from backend.server.context import RunContext
from plugins.mcp.auth_context import HEADER, AuthContextSigner
from plugins.mcp.headers import call_headers, header_names
from tests.plugins.mcp.test_mcp_auth_context import SECRET

DR = CredentialSpec("token", "datarobot")
PROBE = CredentialSpec("token", "probe")
APP = EnvCredentials({"datarobot": "DATAROBOT_API_TOKEN"}, environ={"DATAROBOT_API_TOKEN": "app-token"})


class Asks:
    """A resolver that can only ask the user (as PlatformOAuth does for an unconnected provider)."""

    name = "asks"

    async def resolve(self, spec, ctx):
        raise CredentialNeeded(spec, {"method": "oauth", "provider": spec.provider})


def ctx(caller: Caller, *resolvers) -> RunContext:
    return RunContext(caller, "t", RunCredentials(build_chain([], {}, {r.name: r for r in resolvers})))


async def headers(context, forward=None, fallback=APP, secret=SECRET):
    return await call_headers(
        context,
        token_spec=DR,
        fallback=fallback,
        forward=forward or {},
        skip=(CredentialUnavailable,),
        signer=AuthContextSigner(secret),
    )


async def test_order_and_app_token_fallback():
    caller = Caller("u", "user:u", headers={"x-datarobot-probe-access-token": "probe-tok"})
    got = await headers(ctx(caller, ForwardedHeaders(None, ["probe"])), {"x-datarobot-probe-access-token": PROBE})
    assert list(got) == ["x-datarobot-probe-access-token", "Authorization", HEADER]
    assert got["x-datarobot-probe-access-token"] == "probe-tok"
    assert got["Authorization"] == "Bearer app-token"
    assert jwt.decode(got[HEADER], SECRET, algorithms=["HS256"])["user"]["id"] == "u"
    assert header_names(got) == sorted(got) and "probe-tok" not in str(header_names(got))


async def test_callers_token_wins_over_the_fallback():
    caller = Caller("alice", "user:a", headers={"x-datarobot-datarobot-access-token": "tok-alice"})
    got = await headers(ctx(caller, ForwardedHeaders(None, ["datarobot"])))
    assert got["Authorization"] == "Bearer tok-alice"


async def test_no_token_anywhere_raises_unavailable():
    try:
        await headers(ctx(Caller("u", "user:u")), fallback=None)
    except CredentialUnavailable as exc:
        assert not isinstance(exc, CredentialNeeded)
    else:
        raise AssertionError("expected CredentialUnavailable")


async def test_forwarding_is_opt_in():
    caller = Caller("u", "user:u", headers={"x-datarobot-probe-access-token": "probe-tok"})
    # The chain does not read the probe header (not opted in): nothing is forwarded.
    got = await headers(ctx(caller, ForwardedHeaders(None, [])), {"x-datarobot-probe-access-token": PROBE})
    assert "x-datarobot-probe-access-token" not in got
    # Opted in at the chain but not in `forward`: not forwarded either.
    got = await headers(ctx(caller, ForwardedHeaders(None, ["probe"])))
    assert "x-datarobot-probe-access-token" not in got


async def test_forwarded_provider_that_needs_the_user_is_skipped_silently():
    got = await headers(ctx(Caller("u", "user:u"), Asks()), {"x-datarobot-probe-access-token": PROBE})
    assert list(got) == ["Authorization", HEADER] and got["Authorization"] == "Bearer app-token"


async def test_no_secret_no_context_header():
    got = await headers(ctx(Caller("u", "user:u")), secret=None)
    assert list(got) == ["Authorization"]
