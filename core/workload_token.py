"""The workload's own DataRobot token, for an agent deployed without an API key.

With workload identity on, the Workload API gives every container ``DATAROBOT_CLIENT_ID`` (the
workload's OAuth client), ``DATAROBOT_CLIENT_PRIVATE_KEY`` (PKCS#8 PEM), ``DATAROBOT_CLIENT_KEY_ID``
and ``DATAROBOT_CLIENT_KEY_ALG``. ``WorkloadToken`` signs a ``private_key_jwt`` client assertion with
that key and gets a ``client_credentials`` token for ``DATAROBOT_PUBLIC_API_ENDPOINT`` (else
``DATAROBOT_ENDPOINT``). The token
endpoint comes from OIDC discovery at that endpoint's host, unless ``DATAROBOT_OAUTH_TOKEN_ENDPOINT``
names it; the assertion's ``aud`` is that endpoint, unless ``DATAROBOT_OAUTH_CLIENT_ASSERTION_AUDIENCE``
names another. Keys and tokens are never logged.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections.abc import Mapping
from functools import cache
from typing import Any

import httpx

from core.proxies import transports

logger = logging.getLogger(__name__)

CLIENT_ASSERTION_TYPE = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
REFRESH_SECONDS = 3600.0
RETRY_SECONDS = 30.0  # after a failed renewal
TIMEOUT = 10.0


class WorkloadTokenError(RuntimeError):
    pass


class WorkloadToken:
    """The workload's current token. ``get()`` renews it once it is an hour old.

    While the held token is valid, ``get()`` never blocks: it returns that token and renews in a
    background thread. Only a caller with no valid token (the first one, or after the token
    expired) waits for the HTTP call. A failed renewal is retried after 30 seconds; once the token
    has expired, ``get()`` raises until a renewal succeeds.
    """

    def __init__(self, env: Mapping[str, str], *, transport: httpx.BaseTransport | None = None) -> None:
        self.client_id = env["DATAROBOT_CLIENT_ID"]
        self._key = env["DATAROBOT_CLIENT_PRIVATE_KEY"]
        self._kid = env.get("DATAROBOT_CLIENT_KEY_ID", "")
        self._alg = env.get("DATAROBOT_CLIENT_KEY_ALG") or "RS256"
        # Workload API leaves DATAROBOT_PUBLIC_API_ENDPOINT out where no external URL is configured.
        self._api = (env.get("DATAROBOT_PUBLIC_API_ENDPOINT") or env.get("DATAROBOT_ENDPOINT", "")).rstrip("/")
        self._token_url = env.get("DATAROBOT_OAUTH_TOKEN_ENDPOINT", "")
        self._aud = env.get("DATAROBOT_OAUTH_CLIENT_ASSERTION_AUDIENCE", "")
        # One request an hour: a failure is retried by get() (RETRY_SECONDS), not by a RetryTransport.
        self._http = httpx.Client(timeout=TIMEOUT, **transports(test_transport=transport, sync=True))
        self._renewal = threading.Lock()  # held while a renewal runs
        self._renewer: threading.Thread | None = None
        self._token = ""
        self._expires_at = 0.0
        self._renew_at = 0.0
        self._failure: Exception | None = None

    def get(self) -> str:
        now = time.monotonic()
        if now < self._expires_at:
            if now >= self._renew_at and self._renewal.acquire(blocking=False):
                self._renewer = threading.Thread(target=self._renew_and_release, daemon=True)
                self._renewer.start()
            return self._token
        with self._renewal:
            now = time.monotonic()
            if now >= self._expires_at and now >= self._renew_at:
                self._renew()
        if time.monotonic() >= self._expires_at:
            raise WorkloadTokenError(f"No workload token: {self._failure}")
        return self._token

    def _renew_and_release(self) -> None:
        try:
            self._renew()
        finally:
            self._renewal.release()

    def _renew(self) -> None:
        """Call with ``_renewal`` held. Sets the token before its expiry, so a reader that sees the
        new expiry also sees the new token."""
        now = time.monotonic()
        try:
            token, lifetime = self._request()
        except Exception as e:  # noqa: BLE001
            self._failure, self._renew_at = e, now + RETRY_SECONDS
            logger.warning("Workload token renewal failed: %s", e)
            return
        self._token, self._failure = token, None
        self._expires_at = now + lifetime
        self._renew_at = now + min(REFRESH_SECONDS, lifetime * 0.8)

    def _request(self) -> tuple[str, float]:
        token_url = self._token_url or self._discover()
        form = {
            "grant_type": "client_credentials",
            "client_id": self.client_id,
            "audience": self._api,
            "client_assertion_type": CLIENT_ASSERTION_TYPE,
            "client_assertion": self._assertion(self._aud or token_url),
        }
        response = self._http.post(token_url, data=form)
        if response.status_code != 200:
            raise WorkloadTokenError(f"{token_url} answered {response.status_code}: {_error(response)}")
        body = response.json()
        return str(body["access_token"]), float(body.get("expires_in") or REFRESH_SECONDS)

    def _discover(self) -> str:
        url = f"{self._api.removesuffix('/api/v2')}/.well-known/openid-configuration"
        response = self._http.get(url)
        response.raise_for_status()
        return str(response.json()["token_endpoint"])

    def _assertion(self, audience: str) -> str:
        """Raises ``from None`` so key material never reaches a traceback."""
        import jwt

        now = int(time.time())
        claims = {"iss": self.client_id, "sub": self.client_id, "aud": audience, "jti": str(uuid.uuid4())}
        try:
            return jwt.encode(
                claims | {"iat": now, "exp": now + 300}, self._key, algorithm=self._alg, headers={"kid": self._kid}
            )
        except Exception:  # noqa: BLE001
            raise WorkloadTokenError("Could not sign the client assertion with DATAROBOT_CLIENT_PRIVATE_KEY") from None


def _error(response: httpx.Response) -> Any:
    try:
        return response.json().get("error")
    except ValueError:
        return response.text[:200]


@cache
def _source() -> WorkloadToken | None:
    env = os.environ
    return WorkloadToken(env) if env.get("DATAROBOT_CLIENT_ID") and env.get("DATAROBOT_CLIENT_PRIVATE_KEY") else None


def workload_token() -> str | None:
    """The process's workload token, or None when the workload has no identity (no
    ``DATAROBOT_CLIENT_ID`` or ``DATAROBOT_CLIENT_PRIVATE_KEY``)."""
    source = _source()
    return source.get() if source else None
