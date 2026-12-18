"""core.workload_token against a fake IdP: discovery, the signed assertion, renewal, failures."""

from __future__ import annotations

from urllib.parse import parse_qs

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from core import workload_token
from core.workload_token import WorkloadToken, WorkloadTokenError

KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PEM = KEY.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
ENV = {
    "DATAROBOT_CLIENT_ID": "w1",
    "DATAROBOT_CLIENT_PRIVATE_KEY": PEM.decode(),
    "DATAROBOT_CLIENT_KEY_ID": "k1",
    "DATAROBOT_PUBLIC_API_ENDPOINT": "https://dr.test/api/v2",
}


class IdP:
    def __init__(self) -> None:
        self.forms: list[dict[str, str]] = []
        self.status = 200

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/.well-known/openid-configuration":
            return httpx.Response(200, json={"token_endpoint": "https://dr.test/oauth2/token"})
        self.forms.append({k: v[0] for k, v in parse_qs(request.content.decode()).items()})
        if self.status != 200:
            return httpx.Response(self.status, json={"error": "invalid_client"})
        return httpx.Response(200, json={"access_token": f"t{len(self.forms)}", "expires_in": 604800})


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(workload_token.time, "monotonic", lambda: now[0])
    return now


def test_gets_a_token_with_a_signed_assertion_from_the_discovered_endpoint(clock):
    idp = IdP()
    assert WorkloadToken(ENV, transport=httpx.MockTransport(idp)).get() == "t1"
    (form,) = idp.forms
    assert (form["grant_type"], form["client_id"], form["audience"]) == (
        "client_credentials",
        "w1",
        ENV["DATAROBOT_PUBLIC_API_ENDPOINT"],
    )
    assert jwt.get_unverified_header(form["client_assertion"])["kid"] == "k1"
    claims = jwt.decode(
        form["client_assertion"], KEY.public_key(), algorithms=["RS256"], audience="https://dr.test/oauth2/token"
    )
    assert claims["iss"] == claims["sub"] == "w1"


def test_without_a_public_endpoint_it_uses_datarobot_endpoint(clock):
    idp = IdP()
    env = {k: v for k, v in ENV.items() if k != "DATAROBOT_PUBLIC_API_ENDPOINT"}
    WorkloadToken(env | {"DATAROBOT_ENDPOINT": "https://dr.test/api/v2"}, transport=httpx.MockTransport(idp)).get()
    assert idp.forms[0]["audience"] == "https://dr.test/api/v2"


def test_overrides_skip_discovery_and_set_the_assertion_audience(clock):
    idp = IdP()
    env = ENV | {
        "DATAROBOT_OAUTH_TOKEN_ENDPOINT": "http://idp.local/oauth2/token",
        "DATAROBOT_OAUTH_CLIENT_ASSERTION_AUDIENCE": "https://issuer.test",
    }
    WorkloadToken(env, transport=httpx.MockTransport(idp)).get()
    assert jwt.decode(
        idp.forms[0]["client_assertion"], KEY.public_key(), algorithms=["RS256"], audience="https://issuer.test"
    )


def renewed(source: WorkloadToken) -> None:
    if source._renewer:
        source._renewer.join()


def test_renews_after_an_hour_in_the_background_and_keeps_the_token_while_renewal_fails(clock):
    idp = IdP()
    source = WorkloadToken(ENV, transport=httpx.MockTransport(idp))
    assert source.get() == "t1"
    clock[0] += 3599
    assert source.get() == "t1" and len(idp.forms) == 1
    clock[0] += 1
    assert source.get() == "t1"  # renewal started, the held token returned
    renewed(source)
    assert source.get() == "t2"
    idp.status = 401
    clock[0] += 3600
    source.get()
    renewed(source)
    assert source.get() == "t2"  # renewal failed, the token is still valid
    clock[0] += 10
    assert source.get() == "t2" and len(idp.forms) == 3  # no retry within 30 s


def test_an_expired_token_is_never_returned(clock):
    idp = IdP()
    source = WorkloadToken(ENV, transport=httpx.MockTransport(idp))
    source.get()
    idp.status = 401
    clock[0] += 604800
    with pytest.raises(WorkloadTokenError, match="401"):
        source.get()
    clock[0] += 10
    with pytest.raises(WorkloadTokenError, match="401"):
        source.get()  # within the retry wait: raises without a request
    assert len(idp.forms) == 2
    idp.status = 200
    clock[0] += 30
    assert source.get() == "t3"


def test_no_token_yet_and_the_idp_fails_raises(clock):
    idp = IdP()
    idp.status = 401
    with pytest.raises(WorkloadTokenError, match="401"):
        WorkloadToken(ENV, transport=httpx.MockTransport(idp)).get()


def test_no_identity_is_none(monkeypatch):
    workload_token._source.cache_clear()
    monkeypatch.delenv("DATAROBOT_CLIENT_ID", raising=False)
    assert workload_token.workload_token() is None
    workload_token._source.cache_clear()
