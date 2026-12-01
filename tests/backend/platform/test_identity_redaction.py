"""Header redaction for the header-set log and /api/whoami: credentials never appear."""

from __future__ import annotations

from backend.platform.identity import redacted_headers


def test_credential_headers_are_redacted():
    headers = {
        "x-datarobot-external-access-token": "jwt-secret",
        "x-datarobot-authorization-context": "ctx-secret",
        "x-datarobot-github-access-token": "gh-secret",
        "X-DataRobot-Snowflake-Access-Token": "sf-secret",
        "x-datarobot-identity-token": "id-secret",
        "authorization": "Bearer secret",
        "x-datarobot-user-id": "u1",
        "x-datarobot-username": "ada",
        "accept": "text/event-stream",
    }
    out = redacted_headers(headers)
    assert "secret" not in repr(out)
    assert out["x-datarobot-user-id"] == "u1"
    assert out["x-datarobot-username"] == "ada"
    assert out["accept"] == "text/event-stream"
    assert out["x-datarobot-github-access-token"] == "<redacted>"


async def test_header_set_log_redacts_forwarded_tokens(caplog):
    import logging

    from backend.platform import identity

    caplog.set_level(logging.INFO, logger="backend.platform.identity")
    seen = []

    async def app(scope, receive, send):
        seen.append(identity.current_caller().headers)

    headers = [
        (b"x-datarobot-external-access-token", b"jwt-s3cret"),
        (b"x-datarobot-probe-access-token", b"probe-s3cret"),
        (b"x-datarobot-user-id", b"u-redaction-test"),
    ]
    await identity.IdentityMiddleware(app)({"type": "http", "path": "/generate/stream", "headers": headers}, None, None)
    assert "New request header set" in caplog.text and "u-redaction-test" in caplog.text
    assert "s3cret" not in caplog.text
    # The run still gets the real values (ForwardedHeaders reads them from Caller.headers).
    assert seen[0]["x-datarobot-probe-access-token"] == "probe-s3cret"
