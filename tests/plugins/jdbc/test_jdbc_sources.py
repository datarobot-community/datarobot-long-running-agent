"""JDBC_SOURCES parsing, startup validation and the credential mapping (plugins.jdbc.sources)."""

from __future__ import annotations

import json
import logging

import pytest
import yaml

from backend.platform.credentials import Credential, CredentialSpec, EnvCredentials
from plugins.jdbc.sources import apply_mapping, load_config, parse_sources

SECRET = "hunter2-literal-secret"

CONFIG = {
    "demo": {
        "display_name": "Demo",
        "backend": "duckdb",
        "url": ":memory:",
        "credentials": {"kind": "none"},
        "write": {"approval": "sql"},
        "max_rows": 200,
        "description": "Demo orders",
    },
    "sales": {
        "backend": "datarobot",
        "url": "jdbc:postgresql://db.example:5432/sales",
        "credentials": {"kind": "static", "name": "sales_pg"},
        "parameters": {"user": "{credential.user}", "password": "{credential.password}", "sslmode": "require"},
    },
    "wh": {
        "backend": "datarobot",
        "url": "jdbc:snowflake://acme.snowflakecomputing.com/?db=SALES",
        "credentials": {"kind": "oauth", "provider": "snowflake"},
        "parameters": {"authenticator": "oauth", "token": "{credential.access_token}"},
    },
}


def parse(config=CONFIG, **kw):
    return parse_sources(config, **kw)


def test_json_yaml_string_and_file_parse_to_the_same_sources(tmp_path):
    expected = parse()
    as_json, as_yaml = json.dumps(CONFIG), yaml.safe_dump(CONFIG)
    (tmp_path / "s.json").write_text(as_json)
    (tmp_path / "s.yaml").write_text(as_yaml)
    for value in (as_json, as_yaml, str(tmp_path / "s.json"), str(tmp_path / "s.yaml"), CONFIG):
        raw, _ = load_config(value)
        assert parse(raw) == expected


def test_parsed_fields_and_defaults():
    sources = parse()
    demo, sales, wh = sources["demo"], sources["sales"], sources["wh"]
    assert (demo.display_name, demo.backend, demo.write.approval, demo.max_rows, demo.spec) == (
        "Demo",
        "duckdb",
        "sql",
        200,
        None,
    )
    assert sales.display_name == "sales" and sales.write is None and sales.max_rows == 1000
    assert (demo.dialect, sales.dialect, wh.dialect) == ("duckdb", "postgres", "snowflake")
    assert parse({"x": {"url": "jdbc:db2://h/db"}})["x"].dialect is None
    assert parse({"x": {"url": "jdbc:db2://h/db"}})["x"].verifiable is False


@pytest.mark.parametrize(
    ("url", "dialect"),
    [
        ("jdbc:redshift://c.redshift.amazonaws.com:5439/d", "redshift"),
        ("jdbc:postgresql://c.abc.us-east-1.redshift.amazonaws.com:5439/d", "redshift"),
        ("jdbc:mysql://h/d", "mysql"),
        ("jdbc:mariadb://h/d", "mysql"),
        ("jdbc:databricks://h:443/default", "databricks"),
        ("jdbc:spark://h:443/default", "spark"),
        ("jdbc:sqlserver://h;databaseName=d", "tsql"),
        ("jdbc:trino://h:8080/c", "trino"),
        ("jdbc:presto://h:8080/c", "presto"),
        ("jdbc:bigquery://h:443;ProjectId=p", "bigquery"),
        ("jdbc:oracle:thin:@h:1521/s", "oracle"),
        ("jdbc:PostgreSQL://h/d", "postgres"),
    ],
)
def test_every_known_jdbc_prefix_maps_to_its_dialect(url, dialect):
    source = parse({"x": {"url": url}})["x"]
    assert (source.dialect, source.verifiable) == (dialect, True)
    assert parse({"x": {"backend": "duckdb", "url": ":memory:", "write": True}})["x"].write.approval == "impact"


def test_credentials_map_onto_specs_and_env_names():
    sources = parse()
    assert sources["sales"].spec == CredentialSpec("basic", "sales_pg", target="sales")
    assert sources["wh"].spec == CredentialSpec("token", "snowflake", target="wh")
    fields = parse(
        {
            "f": {
                "url": "jdbc:postgresql://h/d",
                "credentials": {"kind": "static", "fields": ["user", "key"]},
                "parameters": {"user": "{credential.user}", "privateKey": "{credential.key}"},
            }
        }
    )["f"]
    assert fields.spec == CredentialSpec("fields", "f", fields=("user", "key"), target="f")


async def test_static_source_resolves_from_env_vars():
    spec = parse()["sales"].spec
    env = EnvCredentials(environ={"SALES_PG_USER": "bob", "SALES_PG_PASSWORD": SECRET})
    credential = await env.resolve(spec, None)
    connection = apply_mapping(parse()["sales"], credential)
    assert connection.parameters == {"user": "bob", "password": SECRET, "sslmode": "require"}
    assert SECRET not in repr(connection) and SECRET not in str(connection)
    assert "password" in repr(connection)


def test_mapping_fills_tokens_and_keeps_literal_braces():
    source = parse(
        {
            "x": {
                "url": "jdbc:snowflake://a/",
                "credentials": {"kind": "oauth", "provider": "sf"},
                "parameters": {"token": "{credential.access_token}", "lit": "{{x}}", "n": 11, "b": True},
            }
        }
    )["x"]
    connection = apply_mapping(source, Credential({"access_token": "tok"}))
    assert connection.parameters == {"token": "tok", "lit": "{x}", "n": "11", "b": "true"}


def base(**over):
    return {"url": "jdbc:postgresql://h/d", "credentials": {"kind": "static"}, **over}


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (base(backend="mysql"), "unknown backend 'mysql'"),
        (base(backend="gateway:big"), "gateway backends are not in this slice"),
        (base(parameters={"password": "{credential.password"}), "parameters.password: malformed template"),
        (base(parameters={"password": "x}y"}), "parameters.password: malformed template"),
        (base(parameters={"token": "{credential.access_token}"}), "credential field 'access_token' is not produced"),
        (base(parameters={"password": "{env.HOME}"}), "only {credential.<field>} placeholders"),
        (base(parameters={"password": "{credential.password!r}"}), "malformed template"),
        # The design doc's Snowflake OAuth example: a token spec produces access_token only.
        (
            {
                "url": "jdbc:snowflake://a/",
                "credentials": {"kind": "oauth", "provider": "snowflake"},
                "parameters": {"user": "{credential.username}", "password": "{credential.access_token}"},
            },
            "credential field 'username' is not produced by this source's credential (it has: access_token)",
        ),
        ({"backend": "duckdb", "url": "jdbc:duckdb:x"}, "file path or :memory:"),
        ({"backend": "datarobot", "url": "/tmp/x.db"}, "must be a JDBC URL"),
        (base(write={"approval": "maybe"}), "write.approval must be one of impact, sql, none"),
        (base(max_rows=10_001), "max_rows must be an integer from 1 to 10000"),
        (base(max_rows=0), "max_rows must be"),
        (base(credentials={"kind": "token_exchange"}), "credentials.kind must be static, oauth or none"),
        (base(credentials={"kind": "oauth"}), "credentials.provider is required"),
        (
            {"backend": "duckdb", "url": ":memory:", "parameters": {"p": "{credential.password}"}},
            "(credentials.kind none)",
        ),
        ({"backend": "duckdb", "url": ":memory:", "seed": "nope.sql"}, "seed file"),
    ],
)
def test_validation_fails_fast_with_a_clear_error(settings, message):
    with pytest.raises(ValueError, match="JDBC_SOURCES\\[src\\]") as err:
        parse({"src": settings})
    assert message in str(err.value)


def test_unknown_oauth_provider_fails_when_providers_are_known_else_warns(caplog):
    settings = {"src": {"url": "jdbc:snowflake://a/", "credentials": {"kind": "oauth", "provider": "snowflake"}}}
    with pytest.raises(ValueError, match="'snowflake' is not in OAUTH_PROVIDERS \\(github\\)"):
        parse(settings, oauth_providers={"github"})
    assert parse(settings, oauth_providers={"snowflake"})["src"].spec.provider == "snowflake"
    caplog.set_level(logging.WARNING)
    parse(settings)
    assert "OAUTH_PROVIDERS is not set" in caplog.text


@pytest.mark.parametrize(
    "settings",
    [
        base(backend="nope", url=f"jdbc:postgresql://u:{SECRET}@h/d"),
        base(url=f"/{SECRET}"),
        base(parameters={"password": "{credential.password" + SECRET}),
        base(parameters={"password": SECRET + "{credential.nope}"}),
        base(parameters={"password": SECRET}, max_rows=-1),
    ],
)
def test_errors_never_carry_secret_values(settings):
    with pytest.raises(ValueError) as err:
        parse({"src": settings})
    assert SECRET not in str(err.value)


def test_bad_text_error_does_not_quote_it():
    with pytest.raises(ValueError) as err:
        load_config('{"src": {"password": "' + SECRET + '"')
    assert SECRET not in str(err.value) and "not valid JSON or YAML" in str(err.value)


def test_seed_resolves_relative_to_the_config_file(tmp_path, monkeypatch):
    (tmp_path / "conf").mkdir()
    (tmp_path / "conf" / "seed.sql").write_text("create table t(a int);")
    config = tmp_path / "conf" / "sources.yaml"
    config.write_text("demo:\n  backend: duckdb\n  url: ':memory:'\n  seed: seed.sql\n")
    monkeypatch.chdir(tmp_path)
    raw, base_dir = load_config(str(config))
    assert parse(raw, base_dir=base_dir)["demo"].seed == (tmp_path / "conf" / "seed.sql").resolve()
    # Inline config: relative to the working directory.
    raw, base_dir = load_config('{"demo": {"backend": "duckdb", "url": ":memory:", "seed": "conf/seed.sql"}}')
    assert parse(raw, base_dir=base_dir)["demo"].seed == (tmp_path / "conf" / "seed.sql").resolve()
