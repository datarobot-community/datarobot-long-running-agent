"""The identity rule (IDN-11): stable id first, mutable headers only if they agree, else refused."""

from __future__ import annotations

import json
import logging
from typing import Any, cast

import pytest

from backend.platform import identity
from backend.platform.identity import IdentityError, resolve_identity, scope_for
from tests.conftest import fake_settings


def test_stable_id_wins_over_mutable_headers():
    headers = {"x-datarobot-user-id": " u-1 ", "x-user-email": "a@x.com", "x-forwarded-email": "b@x.com"}
    # Disagreeing mutable headers don't matter when the stable id is present: deployed keys are unchanged.
    assert resolve_identity(headers) == ("u-1", "x-datarobot-user-id")


def test_agreeing_mutable_headers_keep_todays_key(monkeypatch, caplog):
    monkeypatch.setattr(identity, "_warned_mutable", False)
    caplog.set_level(logging.WARNING, logger="backend.platform.identity")
    headers = {"x-user-email": "Ada@X.com", "x-forwarded-email": " ada@x.com "}
    assert resolve_identity(headers) == ("Ada@X.com", "x-user-email")
    assert resolve_identity(headers) == ("Ada@X.com", "x-user-email")
    assert caplog.text.count("mutable header x-user-email") == 1


@pytest.mark.parametrize(
    "headers",
    [
        {"x-user-email": "a@x.com", "x-forwarded-email": "b@x.com"},
        {"x-datarobot-user-email": "a@x.com", "x-forwarded-user": "a"},
        {"x-datarobot-user-id": "  ", "x-user-email": "a@x.com", "x-forwarded-user": "b@x.com"},
    ],
)
def test_disagreeing_mutable_headers_are_refused(headers):
    with pytest.raises(IdentityError) as e:
        resolve_identity(headers)
    assert (e.value.status, e.value.reason) == (403, "identity_mismatch")
    assert "@" not in e.value.detail  # header names only


def test_no_identity_header_is_default_user(monkeypatch):
    assert resolve_identity({"accept": "*/*"}) == (None, None)
    monkeypatch.setattr(identity, "get_settings", lambda: fake_settings(default_user="local-dev"))
    token = identity._current_headers.set({})
    try:
        user, source = identity.current_user()
    finally:
        identity._current_headers.reset(token)
    assert (user, source) == ("local-dev", None)


def test_key_is_unchanged_for_single_headers():
    # The rule keeps every pre-existing single-header key, so no thread moves.
    for name in (
        "x-datarobot-user-id",
        "x-user-email",
        "x-datarobot-user-email",
        "x-forwarded-email",
        "x-forwarded-user",
    ):
        assert resolve_identity({name: "someone"}) == ("someone", name)
    assert scope_for("someone") == scope_for(resolve_identity({"x-forwarded-user": "someone"})[0])


async def _call(headers: list[tuple[bytes, bytes]]):
    reached, sent = [], []

    async def app(scope, receive, send):
        reached.append(identity.current_caller())

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/generate/stream", "headers": headers}
    await identity.IdentityMiddleware(app)(scope, cast(Any, None), send)
    return reached, sent


async def test_middleware_refuses_mismatch_and_logs_security_event(caplog):
    caplog.set_level(logging.WARNING, logger="backend.platform.identity")
    reached, sent = await _call([(b"x-user-email", b"alice@x.com"), (b"x-forwarded-email", b"mallory@x.com")])
    assert reached == []
    assert sent[0]["status"] == 403
    body = json.loads(sent[1]["body"])
    assert body["reason"] == "identity_mismatch"
    assert "security_event=identity_mismatch" in caplog.text
    assert "mallory" not in caplog.text and "mallory" not in sent[1]["body"].decode()


async def test_middleware_passes_stable_identity():
    reached, sent = await _call([(b"x-datarobot-user-id", b"u-9"), (b"x-user-email", b"other@x.com")])
    assert sent == []
    assert reached[0].user == "u-9" and reached[0].source_header == "x-datarobot-user-id"
