"""JdbcHttpBackend against a mock of /jdbcDataPreview/ and /jdbcExecution/ (tests/fakes/jdbc.py)."""

from __future__ import annotations

import logging

import httpx
import pytest

from backend.platform.credentials import Credential
from backend.server.factory import build_services
from plugins.jdbc import JdbcPlugin
from plugins.jdbc.backends import JdbcAuthRejected, JdbcError, build_backends
from plugins.jdbc.http_backend import JdbcHttpBackend
from plugins.jdbc.sources import apply_mapping, parse_sources
from tests.conftest import fake_settings
from tests.fakes.flaky import FailFirst
from tests.fakes.jdbc import AUTH_403, EXECUTE, GRANT_403, PREVIEW, FakeJdbcRoutes

PASSWORD, DR_TOKEN = "s3cret-db-password", "dr-app-token-xyz"
SOURCE = parse_sources(
    {
        "sales": {
            "url": "jdbc:postgresql://db.example:5432/sales",
            "credentials": {"kind": "static"},
            "parameters": {"user": "{credential.user}", "password": "{credential.password}", "sslmode": "require"},
        }
    }
)["sales"]
CONN = apply_mapping(SOURCE, Credential({"user": "bob", "password": PASSWORD}))


@pytest.fixture
async def routes():
    fake = FakeJdbcRoutes()
    fake.backend = JdbcHttpBackend("https://dr.example/api/v2/", DR_TOKEN, transport=fake.transport)
    yield fake
    await fake.backend.aclose()


async def test_preview_request_body_and_parsed_result(routes):
    result = await routes.backend.query(CONN, "SELECT id, name, active FROM users WHERE id > ?;", [0], 50)
    (call,) = routes.calls(PREVIEW)
    assert call["headers"]["authorization"] == f"Bearer {DR_TOKEN}"
    assert call["body"] == {
        "jdbcUrl": "jdbc:postgresql://db.example:5432/sales",
        "sql": "SELECT id, name, active FROM users WHERE id > ?\n",
        "maxRows": 50,
        "parameters": {"user": "bob", "password": PASSWORD, "sslmode": "require"},
        "bindParams": [0],
    }
    assert [(c.name, c.type) for c in result.columns] == [("id", "INTEGER"), ("name", "VARCHAR"), ("active", "BOOLEAN")]
    assert result.rows == [["1", "name-1", "True"], ["2", "name-2", "False"], ["3", "name-3", "True"]]
    assert not result.truncated


async def test_no_binds_means_no_bindParams_key(routes):
    await routes.backend.query(CONN, "SELECT 1 AS a", None, 5)
    assert "bindParams" not in routes.calls(PREVIEW)[0]["body"]


async def test_truncation_when_records_reach_max_rows_and_cap_at_10000(routes):
    routes.rows = 10
    assert (await routes.backend.query(CONN, "SELECT * FROM users", None, 10)).truncated
    assert not (await routes.backend.query(CONN, "SELECT * FROM users", None, 11)).truncated
    await routes.backend.query(CONN, "SELECT * FROM users", None, 50_000)
    assert routes.calls(PREVIEW)[-1]["body"]["maxRows"] == 10_000


async def test_auth_403_is_a_rejected_login_naming_source_and_keys_only(routes):
    routes.accept = lambda parameters: False
    with pytest.raises(JdbcAuthRejected) as err:
        await routes.backend.query(CONN, "SELECT 1 AS a", None, 5)
    assert (
        str(err.value)
        == "The database rejected the login for source sales (mapped properties: password, sslmode, user)"
    )
    assert PASSWORD not in repr(err.value) and err.value.__cause__ is None and err.value.__context__ is None


async def test_privilege_403_is_a_readable_error_not_a_rejected_login(routes):
    routes.script(PREVIEW, httpx.Response(403, json=GRANT_403))
    with pytest.raises(JdbcError) as err:
        await routes.backend.query(CONN, "SELECT 1 AS a", None, 5)
    assert not isinstance(err.value, JdbcAuthRejected) and "lacks a grant" in str(err.value)


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (400, {"message": 'SQL [select * from (x) as "_table"]; ERROR: relation x does not exist'}, "SQL error: SQL ["),
        (400, {"message": "The connection attempt failed."}, "The connection attempt failed"),
        (401, None, "rejected the app's API token"),
        (403, {"message": "You do not have access to this functionality"}, "refused this JDBC route"),
        (404, {"message": "Not Found"}, "no such JDBC route"),
        (408, {"message": "Request timed out; try again later"}, "did not answer in time"),
        (429, {"message": "Too many requests"}, "busy"),
        (500, {"message": "boom"}, "failed (500)"),
    ],
)
async def test_errors_are_readable(routes, status, body, expected):
    routes.script(PREVIEW, httpx.Response(status, json=body) if body else httpx.Response(status))
    with pytest.raises(JdbcError, match=None) as err:
        await routes.backend.query(CONN, "SELECT 1 AS a", None, 5)
    assert expected in str(err.value)
    assert len(routes.calls(PREVIEW)) == 1  # the backend itself never repeats a request


async def test_execute_body_has_no_maxRows_and_returns_on_OK(routes):
    assert await routes.backend.execute(CONN, "UPDATE users SET active = ? WHERE id = ?", [False, 42]) is None
    (call,) = routes.calls(EXECUTE)
    assert call["body"] == {
        "jdbcUrl": SOURCE.url,
        "sql": "UPDATE users SET active = ? WHERE id = ?\n",
        "parameters": CONN.parameters,
        "bindParams": [False, 42],
    }


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(429, json={"message": "busy"}),
        httpx.Response(408, json={"message": "t"}),
        httpx.Response(500, json={"message": "x"}),
        httpx.Response(403, json=AUTH_403),
        httpx.Response(200, json={"message": "Something else"}),
    ],
)
async def test_writes_are_never_retried(routes, response):
    routes.script(EXECUTE, response)
    with pytest.raises(JdbcError):
        await routes.backend.execute(CONN, "DELETE FROM users WHERE id = 1", None)
    assert len(routes.calls(EXECUTE)) == 1


async def test_the_plugin_retries_a_preview_503_and_a_write_only_on_a_connect_error():
    """A refused connection never reached the server, so the write did not run."""
    fake = FakeJdbcRoutes()
    refused = FailFirst(fake.transport, when=lambda r: r.url.path.endswith(EXECUTE), error=httpx.ConnectError)
    plugin = JdbcPlugin(transport=refused)
    build_services(fake_settings([plugin], jdbc={"sources": {"sales": {"url": SOURCE.url}}}), [plugin])
    assert plugin._toolkit is not None
    backend = plugin._toolkit.backends["sales"]
    fake.script(PREVIEW, httpx.Response(503))
    assert (await backend.query(CONN, "SELECT 1 AS a", None, 5)).rows
    assert await backend.execute(CONN, "DELETE FROM users WHERE id = 1", None) is None
    fake.script(EXECUTE, httpx.Response(503))
    with pytest.raises(JdbcError, match="503"):
        await backend.execute(CONN, "DELETE FROM users WHERE id = 1", None)
    assert (refused.failed, len(fake.calls(PREVIEW)), len(fake.calls(EXECUTE))) == (1, 2, 2)
    await backend.aclose()


async def test_transport_errors_are_readable_and_not_retried():
    attempts = []

    def fail(request):
        attempts.append(request)
        raise httpx.ConnectError("boom", request=request)

    backend = JdbcHttpBackend("https://dr.example/api/v2", DR_TOKEN, transport=httpx.MockTransport(fail))
    with pytest.raises(JdbcError, match="outcome is unknown"):
        await backend.execute(CONN, "DELETE FROM t", None)
    with pytest.raises(JdbcError, match="ConnectError"):
        await backend.query(CONN, "SELECT 1 AS a", None, 1)
    assert len(attempts) == 2
    await backend.aclose()


async def test_no_parameters_or_tokens_in_logs_or_errors(routes, caplog):
    caplog.set_level(logging.DEBUG)
    await routes.backend.query(CONN, "SELECT 1 AS a", [1], 5)
    await routes.backend.execute(CONN, "UPDATE t SET a = 1", None)
    errors = []
    for status, body in ((403, AUTH_403), (400, {"message": "SQL [x]; bad"}), (500, {"message": "x"})):
        routes.script(PREVIEW, httpx.Response(status, json=body))
        with pytest.raises(JdbcError) as err:
            await routes.backend.query(CONN, "SELECT 1 AS a", None, 5)
        errors += [str(err.value), repr(err.value), repr(err.value.__cause__)]
    text = caplog.text + "\n".join(errors) + repr(routes.backend) + repr(CONN)
    assert "jdbc sales /jdbcDataPreview/ -> 200" in caplog.text  # positive control: these logs were captured
    for secret in (PASSWORD, DR_TOKEN, "bob", SOURCE.url):
        assert secret not in text, secret


def test_build_backends_one_duckdb_per_source_and_one_shared_http_client():
    sources = parse_sources(
        {
            "a": {"backend": "duckdb", "url": ":memory:"},
            "b": {"backend": "duckdb", "url": ":memory:"},
            "c": {"url": "jdbc:postgresql://h/d"},
            "d": {"url": "jdbc:snowflake://h/"},
        }
    )
    backends = build_backends(sources, endpoint="https://dr.example/api/v2", token="t")
    assert backends["a"] is not backends["b"] and backends["c"] is backends["d"]
    assert isinstance(backends["c"], JdbcHttpBackend)
