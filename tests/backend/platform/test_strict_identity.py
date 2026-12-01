"""STRICT_IDENTITY (IDN-6): no shared token stands in for a per-user one, and a mutable-only
identity is refused. Off (the default), behavior is unchanged."""

from __future__ import annotations

import json

import pytest

from backend.config import Settings
from backend.platform import identity
from backend.platform.credentials import (
    CredentialNeeded,
    CredentialSpec,
    CredentialUnavailable,
    EnvCredentials,
    build_default_chain,
)
from backend.platform.identity import Caller, IdentityError, resolve_identity

ENVIRON = {
    "DATAROBOT_ACCESS_TOKEN": "shared-dr",
    "EXTERNAL_ACCESS_TOKEN": "shared-ext",
    "GITHUB_ACCESS_TOKEN": "shared-gh",
    "WAREHOUSE_ACCESS_TOKEN": "svc-wh",
    "WAREHOUSE_USER": "svc",
    "WAREHOUSE_PASSWORD": "pw",
}


class Ctx:
    caller = Caller("u", "user:u")


class Asks:
    """Stands in for PlatformOAuth on an unconnected provider: the user can supply it."""

    name = "asks"

    async def resolve(self, spec, ctx):
        raise CredentialNeeded(spec, {"method": "oauth", "provider": spec.provider})


def chain(strict: bool, monkeypatch):
    for name, value in ENVIRON.items():
        monkeypatch.setenv(name, value)
    return build_default_chain(header_providers="github", strict=strict, extra={"asks": Asks()})


def test_setting_defaults_off(monkeypatch):
    monkeypatch.delenv("STRICT_IDENTITY", raising=False)
    assert Settings(datarobot_endpoint="e", datarobot_api_token="t").strict_identity is False
    monkeypatch.setenv("STRICT_IDENTITY", "True")
    assert Settings(datarobot_endpoint="e", datarobot_api_token="t").strict_identity is True


async def test_env_exclude_skips_only_listed_token_providers():
    env = EnvCredentials(environ=ENVIRON, exclude={"github", "warehouse"})
    assert await env.resolve(CredentialSpec("token", "github"), Ctx()) is None
    datarobot = await env.resolve(CredentialSpec("token", "datarobot"), Ctx())
    assert datarobot is not None and datarobot.token == "shared-dr"
    # A non-token credential with the same name is app-scoped by declaration: still served.
    warehouse = await env.resolve(CredentialSpec("basic", "warehouse"), Ctx())
    assert warehouse is not None and warehouse.values["user"] == "svc"


@pytest.mark.parametrize("provider", ["github", "datarobot", "external"])
async def test_off_env_serves_shared_tokens(provider, monkeypatch):
    credential = await chain(False, monkeypatch).resolve(CredentialSpec("token", provider), Ctx())
    assert credential.source == "env"


@pytest.mark.parametrize("provider", ["github", "datarobot", "external"])
async def test_strict_parks_instead_of_using_a_shared_token(provider, monkeypatch):
    with pytest.raises(CredentialNeeded):
        await chain(True, monkeypatch).resolve(CredentialSpec("token", provider), Ctx())


async def test_strict_with_no_user_source_is_unavailable_not_shared(monkeypatch):
    for name, value in ENVIRON.items():
        monkeypatch.setenv(name, value)
    strict = build_default_chain(strict=True)
    with pytest.raises(CredentialUnavailable):
        await strict.resolve(CredentialSpec("token", "datarobot"), Ctx())


async def test_strict_still_serves_app_scoped_providers(monkeypatch):
    strict = chain(True, monkeypatch)
    assert (await strict.resolve(CredentialSpec("token", "warehouse"), Ctx())).token == "svc-wh"
    assert (await strict.resolve(CredentialSpec("basic", "warehouse"), Ctx())).values["password"] == "pw"


# ── identity ──


def test_strict_refuses_mutable_only_identity():
    with pytest.raises(IdentityError) as e:
        resolve_identity({"x-user-email": "a@x.com"}, strict=True)
    assert (e.value.status, e.value.reason) == (401, "mutable_identity")
    assert "@" not in e.value.detail
    # A mismatch is still the 403 security event, strict or not.
    with pytest.raises(IdentityError) as e:
        resolve_identity({"x-user-email": "a@x.com", "x-forwarded-email": "b@x.com"}, strict=True)
    assert e.value.status == 403


def test_strict_accepts_stable_id_and_no_identity():
    assert resolve_identity({"x-datarobot-user-id": "u-1", "x-user-email": "a@x.com"}, strict=True) == (
        "u-1",
        "x-datarobot-user-id",
    )
    assert resolve_identity({}, strict=True) == (None, None)


@pytest.mark.parametrize(("strict", "status"), [(False, None), (True, 401)])
async def test_middleware_strict_on_and_off(strict, status):
    reached, sent = [], []

    async def app(scope, receive, send):
        reached.append(identity.current_caller())

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/generate/stream", "headers": [(b"x-forwarded-user", b"ada")]}
    await identity.IdentityMiddleware(app, strict=strict)(scope, None, send)
    if status is None:
        assert sent == [] and reached[0].user == "ada"
    else:
        assert reached == [] and sent[0]["status"] == status
        assert json.loads(sent[1]["body"])["reason"] == "mutable_identity"
