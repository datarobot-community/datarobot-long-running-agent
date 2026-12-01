"""The credential seam's mechanics: chain order, built-in resolvers, RunContext sugar."""

from __future__ import annotations

import ast
import base64
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from backend.platform.credentials import (
    Credential,
    CredentialChain,
    CredentialError,
    CredentialNeeded,
    CredentialSpec,
    CredentialUnavailable,
    EnvCredentials,
    ForwardedHeaders,
    RunCredentials,
    SignIn,
    build_chain,
    build_default_chain,
    parse_mapping,
)
from backend.platform.identity import Caller
from backend.server.context import RunContext, TokenUnavailable
from core.credentials import EXTERNAL_HEADER

CALLER = Caller("ada", "user:ada")
GITHUB = CredentialSpec("token", "github")


class Ctx:
    def __init__(self, headers=None):
        self.caller = Caller("ada", "user:ada", headers=headers or {})


class Fixed:
    """A resolver that returns ``value`` (or None), or raises CredentialNeeded."""

    def __init__(self, name, value=None, *, needs=False):
        self.name, self.value, self.needs = name, value, needs
        self.calls = 0
        self.invalidated = 0

    async def resolve(self, spec, ctx):
        self.calls += 1
        if self.needs:
            raise CredentialNeeded(spec, acquire={"method": self.name, "provider": spec.provider})
        return Credential({"access_token": self.value}, source=self.name) if self.value else None

    async def invalidate(self, spec, ctx, credential=None, *, repeated=False):
        self.invalidated += 1


# ── chain ──


async def test_chain_returns_first_hit_in_order():
    a, b, c = Fixed("a"), Fixed("b", "from-b"), Fixed("c", "from-c")
    credential = await CredentialChain([a, b, c]).resolve(GITHUB, Ctx())
    assert (credential.token, credential.source) == ("from-b", "b")
    assert (a.calls, b.calls, c.calls) == (1, 1, 0)


async def test_needed_is_held_while_a_later_resolver_hits():
    credential = await CredentialChain([Fixed("oauth", needs=True), Fixed("late", "x")]).resolve(GITHUB, Ctx())
    assert credential.source == "late"


async def test_first_needed_propagates_when_nothing_hits():
    with pytest.raises(CredentialNeeded) as info:
        await CredentialChain([Fixed("a"), Fixed("one", needs=True), Fixed("two", needs=True)]).resolve(GITHUB, Ctx())
    assert info.value.acquire == {"method": "one", "provider": "github"}


async def test_nothing_matches_is_a_clear_error():
    with pytest.raises(CredentialUnavailable) as info:
        await CredentialChain([Fixed("env"), Fixed("headers")]).resolve(GITHUB, Ctx())
    assert not isinstance(info.value, CredentialNeeded)
    assert str(info.value) == "No github credential for this user"
    assert info.value.tried == ("env", "headers")


class Broken(Fixed):
    async def resolve(self, spec, ctx):
        self.calls += 1
        raise TimeoutError("timed out talking to https://dr/oauth")

    async def invalidate(self, spec, ctx, credential=None, *, repeated=False):
        self.invalidated += 1
        raise RuntimeError("store down")


async def test_a_failing_resolver_does_not_stop_the_chain():
    broken, late = Broken("oauth"), Fixed("late", "x")
    assert (await CredentialChain([broken, late]).resolve(GITHUB, Ctx())).source == "late"
    assert broken.calls == 1


async def test_failure_with_nothing_else_is_a_temporary_credential_error(caplog):
    with pytest.raises(CredentialError) as info:
        await CredentialChain([Fixed("env"), Broken("oauth")]).resolve(GITHUB, Ctx())
    assert isinstance(info.value, CredentialUnavailable) and not isinstance(info.value, CredentialNeeded)
    assert str(info.value) == "Could not get the github credential right now (temporary error)"
    assert isinstance(info.value.__cause__, TimeoutError)
    assert "TimeoutError" in caplog.text and "https://dr" not in caplog.text


async def test_needed_wins_over_a_failure():
    with pytest.raises(CredentialNeeded):
        await CredentialChain([Broken("oauth"), Fixed("broker", needs=True)]).resolve(GITHUB, Ctx())


async def test_invalidate_failure_is_logged_not_raised(caplog):
    broken = Broken("oauth")
    await CredentialChain([broken]).invalidate(Credential({"access_token": "y"}, source="oauth"), GITHUB, Ctx())
    assert broken.invalidated == 1 and "RuntimeError" in caplog.text


async def test_invalidate_reaches_only_the_producing_resolver():
    a, b = Fixed("a", "x"), Fixed("b", "y")
    chain = CredentialChain([a, b])
    await chain.invalidate(Credential({"access_token": "y"}, source="b"), GITHUB, Ctx())
    assert (a.invalidated, b.invalidated) == (0, 1)


def test_build_chain_order_skip_and_plugins():
    env, headers, plugin = Fixed("env"), Fixed("headers"), Fixed("broker")
    chain = build_chain(
        ["headers", "platform_oauth", "env"],
        {"env": env, "headers": headers, "platform_oauth": None},
        {"broker": plugin},
    )
    assert chain.names == ["headers", "env", "broker"]
    chain = build_chain(["broker", "env"], {"env": env, "headers": headers}, {"broker": plugin})
    assert chain.names == ["broker", "env"]


def test_build_chain_rejects_unknown_and_misnamed():
    with pytest.raises(ValueError, match="Unknown credential resolver 'vault'"):
        build_chain(["env", "vault"], {"env": Fixed("env")})
    with pytest.raises(ValueError, match="named 'other'"):
        build_chain([], {}, {"broker": Fixed("other")})


def test_default_chain_has_no_oauth_and_no_datarobot_auth(monkeypatch):
    import sys

    for name in [m for m in sys.modules if m.startswith("datarobot.auth")]:
        monkeypatch.delitem(sys.modules, name)
    chain = build_default_chain()
    assert chain.names == ["env", "headers", "signin"]
    assert not [m for m in sys.modules if m.startswith("datarobot.auth")]


def test_default_chain_builds_platform_oauth_when_configured():
    made = []
    chain = build_default_chain(
        oauth_providers="github=prov-1",
        datarobot_endpoint="https://dr",
        datarobot_api_token="t",
        store=object(),
        oauth_factory=lambda ids, endpoint, token: made.append((ids, endpoint)) or object(),
    )
    assert chain.names == ["env", "headers", "platform_oauth", "signin"]
    assert made == [(["prov-1"], "https://dr")]


def test_parse_mapping():
    assert parse_mapping(" github=GH_TOKEN, sf.user = SF_USER ,") == {"github": "GH_TOKEN", "sf.user": "SF_USER"}
    with pytest.raises(ValueError):
        parse_mapping("github")


# ── EnvCredentials ──


async def test_env_default_name_and_mapping(caplog):
    caplog.set_level(logging.DEBUG)
    environ = {"GITHUB_ACCESS_TOKEN": "gh-s3cret", "GH_TOKEN": "mapped-s3cret", "MY_API_ACCESS_TOKEN": "x"}
    credential = await EnvCredentials(environ=environ).resolve(GITHUB, Ctx())
    assert credential is not None and (credential.token, credential.source) == ("gh-s3cret", "env")
    mapped = await EnvCredentials({"github": "GH_TOKEN"}, environ).resolve(GITHUB, Ctx())
    assert mapped is not None and mapped.token == "mapped-s3cret"
    my_api = await EnvCredentials(environ=environ).resolve(CredentialSpec("token", "my-api"), Ctx())
    assert my_api is not None and my_api.token == "x"
    for shown in (repr(credential), str(credential), repr(mapped), caplog.text):
        assert "s3cret" not in shown
    assert repr(credential) == "Credential(source='env', fields=['access_token'])"


async def test_env_dr_injected_basic_credential():
    # A DR basic credential injected with source: dr-credential: one env var per key.
    environ = {"WAREHOUSE_USER": "svc", "WAREHOUSE_PASSWORD": "pw-s3cret"}
    spec = CredentialSpec("basic", "warehouse")
    credential = await EnvCredentials(environ=environ).resolve(spec, Ctx())
    assert credential is not None and dict(credential.values) == {"user": "svc", "password": "pw-s3cret"}
    fields = CredentialSpec("datarobot_credential", "sf", fields=("apiToken",))
    sf = await EnvCredentials({"sf.apiToken": "SF_KEY"}, {"SF_KEY": "k"}).resolve(fields, Ctx())
    assert sf is not None and sf.values == {"apiToken": "k"}


async def test_env_unset_or_partial_is_none():
    env = EnvCredentials(environ={"WAREHOUSE_USER": "svc"})
    assert await env.resolve(GITHUB, Ctx()) is None
    assert await env.resolve(CredentialSpec("basic", "warehouse"), Ctx()) is None


# ── ForwardedHeaders ──


async def test_external_token_maps_to_the_external_provider():
    ctx = Ctx({"X-DataRobot-External-Access-Token": "jwt"})
    credential = await ForwardedHeaders().resolve(CredentialSpec("token", "external"), ctx)
    assert credential is not None and (credential.token, credential.source) == ("jwt", "headers")
    assert await ForwardedHeaders().resolve(GITHUB, ctx) is None  # not every provider
    okta = await ForwardedHeaders(external_provider="okta").resolve(CredentialSpec("token", "okta"), ctx)
    assert okta is not None and okta.token == "jwt"


async def test_per_provider_header_is_opt_in_and_case_insensitive():
    ctx = Ctx({"X-DataRobot-GitHub-Access-Token": "gh"})
    assert await ForwardedHeaders().resolve(GITHUB, ctx) is None
    credential = await ForwardedHeaders(providers=["github"]).resolve(GITHUB, ctx)
    assert credential is not None and credential.token == "gh"
    spaced = await ForwardedHeaders(providers=["google drive"]).resolve(
        CredentialSpec("token", "google drive"), Ctx({"x-datarobot-google-drive-access-token": "gd"})
    )
    assert spaced is not None and spaced.token == "gd"


async def test_headers_absent_or_wrong_kind_is_none():
    headers = ForwardedHeaders(providers=["github"])
    assert await headers.resolve(GITHUB, Ctx()) is None
    assert (
        await headers.resolve(CredentialSpec("basic", "github"), Ctx({"x-datarobot-github-access-token": "gh"})) is None
    )


async def test_expired_header_jwt_goes_to_signin():
    """An expired IdP JWT on the request isn't served: the chain falls through to ``signin``."""

    def jwt_(exp: float) -> str:
        body = base64.urlsafe_b64encode(json.dumps({"exp": exp}).encode()).decode().rstrip("=")
        return f"e30.{body}.sig"

    spec = CredentialSpec("token", "external")
    fresh = await ForwardedHeaders().resolve(spec, Ctx({EXTERNAL_HEADER: jwt_(time.time() + 600)}))
    assert fresh is not None and fresh.expires_at is not None and not fresh.expiring(60)
    expired = Ctx({EXTERNAL_HEADER: jwt_(time.time() - 1)})
    assert await ForwardedHeaders().resolve(spec, expired) is None
    with pytest.raises(CredentialNeeded):
        await CredentialChain([ForwardedHeaders(), SignIn("external")]).resolve(spec, expired)


# ── RunContext glue ──


def run_context(*resolvers) -> RunContext:
    return RunContext(CALLER, "t1", credentials=RunCredentials(CredentialChain(resolvers)))


async def test_token_is_sugar_over_the_chain():
    resolver = Fixed("p", "tok")
    ctx = run_context(resolver)
    assert await ctx.token("github") == "tok"
    assert (await ctx.credential(GITHUB)).token == "tok"
    assert resolver.calls == 1  # cached for the rest of the run


async def test_token_unavailable_keeps_its_shape():
    with pytest.raises(TokenUnavailable) as info:
        await RunContext(CALLER, "t1").token("github")
    assert info.value.name == "github"
    assert str(info.value) == "No github credential for this user"
    # The pre-chain constructor still works.
    assert TokenUnavailable("github").name == "github"


async def test_except_token_unavailable_also_catches_needed():
    """Pinned on purpose: a tool that catches TokenUnavailable swallows CredentialNeeded, so
    its run never pauses for the user. Catch it only to degrade (see requires_credential)."""
    ctx = run_context(Fixed("oauth", needs=True))
    with pytest.raises(TokenUnavailable) as info:
        await ctx.token("github")
    assert isinstance(info.value, CredentialNeeded)


async def test_invalidate_drops_the_cache_and_asks_the_source():
    resolver = Fixed("p", "tok")
    ctx = run_context(resolver)
    await ctx.credential(GITHUB)
    await ctx.invalidate(GITHUB)
    await ctx.credential(GITHUB)
    assert (resolver.calls, resolver.invalidated) == (2, 1)


class Counter(Fixed):
    """Hands out tok-1, tok-2, ... (a new token after each invalidate)."""

    async def resolve(self, spec, ctx):
        self.calls += 1
        return Credential({"access_token": f"tok-{self.calls}"}, source=self.name)


async def test_invalidate_of_a_replaced_credential_is_a_no_op():
    """Parallel calls A and B both got tok-1. A's 401 invalidates it and A's retry caches tok-2;
    B's 401 for tok-1 must not invalidate tok-2, which B never used."""
    resolver = Counter("p")
    ctx = run_context(resolver)
    a = await ctx.credential(GITHUB)
    b = await ctx.credential(GITHUB)
    assert a is b
    await ctx.invalidate(GITHUB, a)
    assert (await ctx.credential(GITHUB)).token == "tok-2"
    await ctx.invalidate(GITHUB, b)
    assert resolver.invalidated == 1
    assert (await ctx.credential(GITHUB)).token == "tok-2" and resolver.calls == 2


class Expiring(Fixed):
    """Hands out a fresh token per call that expires ``lifetime`` from now."""

    def __init__(self, lifetime):
        super().__init__("p")
        self.lifetime = lifetime

    async def resolve(self, spec, ctx):
        self.calls += 1
        expires = datetime.now(UTC) + self.lifetime
        return Credential({"access_token": f"tok-{self.calls}"}, source=self.name, expires_at=expires)


async def test_run_cache_keeps_a_credential_with_time_left():
    resolver = Expiring(timedelta(hours=1))
    ctx = run_context(resolver)
    assert (await ctx.token("github"), await ctx.token("github")) == ("tok-1", "tok-1")
    assert resolver.calls == 1


async def test_run_cache_resolves_again_near_expiry():
    """A long run must not reuse a token that expired mid-run (the 401 would cost the user
    their authorization): within the margin it is a cache miss, without an invalidate."""
    resolver = Expiring(timedelta(seconds=30))
    ctx = run_context(resolver)
    assert (await ctx.token("github"), await ctx.token("github")) == ("tok-1", "tok-2")
    assert (resolver.calls, resolver.invalidated) == (2, 0)
    assert Credential({}, expires_at=datetime.now(UTC) - timedelta(seconds=1)).expiring()
    assert not Credential({}).expiring()


async def test_run_cache_reuses_a_token_for_at_most_max_age():
    """IDN-7: a token is not kept for its whole lifetime, only ``max_age`` seconds after it was
    resolved (``CREDENTIAL_CACHE_SECONDS``)."""
    now = [100.0]
    resolver = Expiring(timedelta(hours=1))
    credentials = RunCredentials(CredentialChain([resolver]), max_age=60, clock=lambda: now[0])
    ctx = RunContext(CALLER, "t1", credentials=credentials)
    now[0] += 59
    assert (await ctx.token("github"), await ctx.token("github")) == ("tok-1", "tok-1")
    now[0] += 60
    assert await ctx.token("github") == "tok-2"
    assert resolver.calls == 2


async def test_run_cache_off_resolves_every_time():
    resolver = Expiring(timedelta(hours=1))
    ctx = RunContext(CALLER, "t1", credentials=RunCredentials(CredentialChain([resolver]), max_age=0))
    assert (await ctx.token("github"), await ctx.token("github")) == ("tok-1", "tok-2")


def test_cache_seconds_setting(monkeypatch):
    from core.credentials import cache_seconds

    monkeypatch.delenv("CREDENTIAL_CACHE_SECONDS", raising=False)
    assert cache_seconds() == 60
    monkeypatch.setenv("CREDENTIAL_CACHE_SECONDS", "0")
    assert cache_seconds() == 0
    assert RunCredentials().max_age == 0
    for bad in ("-1", "soon"):
        monkeypatch.setenv("CREDENTIAL_CACHE_SECONDS", bad)
        with pytest.raises(ValueError, match="CREDENTIAL_CACHE_SECONDS"):
            cache_seconds()


async def test_run_context_repr_shows_no_secret():
    ctx = run_context(Fixed("p", "tok-s3cret"))
    await ctx.credential(GITHUB)
    assert "s3cret" not in repr(ctx) and "s3cret" not in repr(ctx.credentials)


def test_runs_get_their_own_cache():
    from backend.server.runs import AgentRunner

    runner = AgentRunner(None, None, None, CredentialChain([Fixed("p", "x")]))
    first, second = runner.context(CALLER, "t1"), runner.context(CALLER, "t1")
    assert first.credentials is not second.credentials
    assert first.credentials.chain is second.credentials.chain is runner.credentials


# ── mechanics import nothing from backend.* ──

CREDENTIALS_DIR = Path(__file__).resolve().parents[3] / "backend" / "platform" / "credentials"


def test_mechanics_import_nothing_from_the_app():
    """Not even for typing: their vocabulary is in ``core/credentials.py``."""
    paths = sorted(CREDENTIALS_DIR.glob("*.py"))
    assert paths, CREDENTIALS_DIR
    for path in paths:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("backend"), (path.name, node.module)
                assert not (node.level and node.level > 1), (path.name, node.module)
            elif isinstance(node, ast.Import):
                assert not any(a.name.startswith("backend") for a in node.names), path.name


def test_memory_doc_store_satisfies_the_doc_store_protocol(memory):
    from backend.platform.doc_store import MemoryDocStore

    store = MemoryDocStore(memory)
    assert all(callable(getattr(store, name)) for name in ("get", "put", "delete"))


def test_chain_resolver_lookup_by_name():
    first, second = Fixed("env"), Fixed("platform_oauth")
    chain = CredentialChain([first, second])
    assert chain.resolver("platform_oauth") is second
    assert chain.resolver("nope") is None


def test_oauth_endpoint_points_platform_oauth_elsewhere(monkeypatch):
    """OAUTH_ENDPOINT (e.g. the local mock or the broker) replaces DATAROBOT_ENDPOINT for
    AsyncOAuth only; unset, AsyncOAuth uses DATAROBOT_ENDPOINT."""
    import backend.server.factory
    from backend.platform.credentials import defaults
    from tests.conftest import fake_settings

    made: list[str] = []

    def factory(ids, endpoint, token):
        made.append(endpoint)
        return object()

    real = defaults.build_default_chain
    monkeypatch.setattr(
        backend.server.factory, "build_default_chain", lambda *a, **k: real(*a, **k, oauth_factory=factory)
    )
    backend.server.factory.build_services(
        fake_settings(oauth_providers="github=prov-gh", oauth_endpoint="http://mock:8766/api/v2")
    )
    backend.server.factory.build_services(fake_settings(oauth_providers="github=prov-gh"))
    assert made == ["http://mock:8766/api/v2", fake_settings().datarobot_endpoint]
