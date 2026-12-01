"""The source registry: ``JDBC_SOURCES`` parsed into ``DataSource`` objects, each source's
``credentials`` block turned into a ``CredentialSpec`` for the credential seam, and the
``parameters`` template (``{credential.<field>}``) applied to a resolved ``Credential``.

Validation runs at startup and fails fast with ``ValueError("JDBC_SOURCES[<name>]: ...")``.
Messages name keys, never values: a ``parameters`` value or a URL may hold a secret.

Mechanics: imports nothing from ``backend.*`` except the credential seam (``backend.platform.credentials``).
"""

from __future__ import annotations

import json
import logging
import os
import string
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast, override

from core.credentials import Credential, CredentialSpec

logger = logging.getLogger(__name__)

BACKENDS = ("datarobot", "duckdb")
APPROVALS = ("impact", "sql", "none")
DEFAULT_MAX_ROWS = 1000
# The most rows one read may return, per backend (/jdbcDataPreview/ accepts 0-10,000).
MAX_ROWS_LIMIT = {"datarobot": 10_000, "duckdb": 10_000}
# JDBC URL prefix -> sqlglot dialect. The read-only guard and the impact COUNT parse SQL in
# this dialect, so it must tokenize string literals the way the server does (backslash escapes
# in MySQL/Redshift/Spark/BigQuery/Snowflake, doubled quotes only elsewhere). A prefix with no
# entry is "unverifiable": sql_query refuses to run SQL there and impact runs no COUNT.
DIALECTS = {
    "jdbc:postgresql:": "postgres",
    "jdbc:snowflake:": "snowflake",
    "jdbc:redshift:": "redshift",
    "jdbc:mysql:": "mysql",
    "jdbc:mariadb:": "mysql",
    "jdbc:databricks:": "databricks",
    "jdbc:spark:": "spark",
    "jdbc:sqlserver:": "tsql",
    "jdbc:trino:": "trino",
    "jdbc:presto:": "presto",
    "jdbc:bigquery:": "bigquery",
    "jdbc:oracle:": "oracle",
}
# Redshift reached through the PostgreSQL driver still parses literals like Redshift.
_REDSHIFT_HOST = ".redshift.amazonaws.com"

Approval = Literal["impact", "sql", "none"]


@dataclass(frozen=True)
class WritePolicy:
    approval: Approval = "impact"


@dataclass(frozen=True, repr=False)
class Connection:
    """What a backend needs for one call. ``repr`` shows the property keys only."""

    source: str
    url: str
    parameters: dict[str, str] = field(default_factory=dict)

    @override
    def __repr__(self) -> str:
        return f"Connection(source={self.source!r}, parameters={sorted(self.parameters)})"

    __str__ = __repr__


@dataclass(frozen=True)
class DataSource:
    name: str
    display_name: str
    url: str = field(repr=False)
    backend: str
    spec: CredentialSpec | None = None
    parameters: dict[str, str] = field(default_factory=dict, repr=False)
    write: WritePolicy | None = None
    max_rows: int = DEFAULT_MAX_ROWS
    description: str = ""
    seed: Path | None = None

    @property
    def dialect(self) -> str | None:
        """The sqlglot dialect for this source's SQL; None when the URL's database has no
        mapping (see ``verifiable``)."""
        if self.backend == "duckdb":
            return "duckdb"
        url = self.url.lower()
        dialect = next((d for prefix, d in DIALECTS.items() if url.startswith(prefix)), None)
        return "redshift" if dialect == "postgres" and _REDSHIFT_HOST in url else dialect

    @property
    def verifiable(self) -> bool:
        """Whether SQL for this source can be checked with sqlglot in the server's own dialect.
        False: the generic dialect could misread the server's string literals, so sql_query
        refuses (unless the backend verifies reads itself) and impact runs no COUNT."""
        return self.dialect is not None


def load_config(value: str | Mapping[str, Any]) -> tuple[Mapping[str, Any], Path]:
    """``JDBC_SOURCES`` as a mapping, plus the directory relative ``seed`` paths resolve
    against: the file's directory when the value names a ``.json``/``.yaml``/``.yml`` file,
    else the working directory. A value starting with ``{`` is JSON, anything else YAML."""
    if isinstance(value, Mapping):
        return value, Path.cwd()
    text, base = value.strip(), Path.cwd()
    if text.endswith((".json", ".yaml", ".yml")) and "\n" not in text and Path(text).is_file():
        path = Path(text).resolve()
        text, base = path.read_text(), path.parent
    try:
        if text.startswith("{"):
            raw = json.loads(text)
        else:
            import yaml

            raw = yaml.safe_load(text)
    except Exception as exc:  # the parser's message may quote the (secret-bearing) text
        raise ValueError(f"JDBC_SOURCES: not valid JSON or YAML ({type(exc).__name__})") from None
    if not isinstance(raw, Mapping):
        raise ValueError("JDBC_SOURCES: expected a mapping of source name -> settings")
    return raw, base


def _spec(name: str, block: Any, oauth_providers: set[str] | None) -> CredentialSpec | None:
    fail = _failer(name)
    block = {"kind": "none"} if block is None else block
    if not isinstance(block, Mapping):
        raise fail("credentials must be a mapping with a kind (static, oauth or none)")
    kind = block.get("kind", "none")
    if kind == "none":
        return None
    if kind == "static":
        fields = tuple(block.get("fields") or ("user", "password"))
        if not all(isinstance(f, str) and f.isidentifier() for f in fields):
            raise fail("credentials.fields must be a list of identifiers")
        provider = str(block.get("name") or name)
        if fields == ("user", "password"):
            return CredentialSpec("basic", provider, target=name)
        return CredentialSpec("fields", provider, fields=fields, target=name)
    if kind == "oauth":
        if not (oauth_provider := block.get("provider")):
            raise fail("credentials.provider is required for kind oauth (an OAUTH_PROVIDERS name)")
        if oauth_providers and oauth_provider not in oauth_providers:
            raise fail(
                f"credentials.provider {oauth_provider!r} is not in OAUTH_PROVIDERS ({', '.join(sorted(oauth_providers))})"
            )
        if not oauth_providers:
            logger.warning(
                "JDBC_SOURCES[%s]: OAUTH_PROVIDERS is not set; provider %r can't be checked", name, oauth_provider
            )
        return CredentialSpec("token", str(oauth_provider), scopes=tuple(block.get("scopes") or ()), target=name)
    raise fail(f"credentials.kind must be static, oauth or none (token_exchange is not in this slice), got {kind!r}")


def _failer(name: str):
    return lambda message: ValueError(f"JDBC_SOURCES[{name}]: {message}")


def template_fields(value: str) -> list[str]:
    """The ``{...}`` field names in a template; ``ValueError`` when it doesn't parse."""
    found = []
    for _, field_name, format_spec, conversion in string.Formatter().parse(value):
        if field_name is None:
            continue
        if format_spec or conversion:
            raise ValueError("format specs and conversions are not supported")
        found.append(field_name)
    return found


def _parameters(name: str, raw: Any, spec: CredentialSpec | None) -> dict[str, str]:
    fail = _failer(name)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise fail("parameters must be a mapping of JDBC property -> template")
    allowed = spec.field_names() if spec else ()
    parameters: dict[str, str] = {}
    for key, value in raw.items():
        value = str(value).lower() if isinstance(value, bool) else str(value)
        try:
            names = template_fields(value)
        except ValueError:
            raise fail(
                f"parameters.{key}: malformed template (use {{credential.<field>}}; {{{{ for a literal brace)"
            ) from None
        for field_name in names:
            head, _, attr = field_name.partition(".")
            if head != "credential" or not attr.isidentifier():
                raise fail(f"parameters.{key}: only {{credential.<field>}} placeholders are allowed")
            if attr not in allowed:
                produced = ", ".join(allowed) or "nothing (credentials.kind none)"
                raise fail(
                    f"parameters.{key}: credential field {attr!r} is not produced by this source's credential (it has: {produced})"
                )
        parameters[str(key)] = value
    return parameters


def _source(name: str, raw: Any, oauth_providers: set[str] | None, base_dir: Path) -> DataSource:
    fail = _failer(name)
    if not isinstance(raw, Mapping):
        raise fail("expected a mapping")
    backend = raw.get("backend", "datarobot")
    if isinstance(backend, str) and backend.startswith("gateway:"):
        raise fail("gateway backends are not in this slice")
    if backend not in BACKENDS:
        raise fail(f"unknown backend {backend!r} (known: {', '.join(BACKENDS)})")
    url = str(raw.get("url") or "")
    if backend == "datarobot" and not url.startswith("jdbc:"):
        raise fail("url must be a JDBC URL (start with 'jdbc:') for backend datarobot")
    if backend == "duckdb" and (not url or url.startswith("jdbc:") or "://" in url):
        raise fail("url must be a file path or :memory: for backend duckdb")
    if backend == "datarobot" and not any(url.lower().startswith(p) for p in DIALECTS):
        logger.warning(
            "JDBC_SOURCES[%s]: no SQL dialect is known for this JDBC URL prefix; sql_query and "
            "sql_execute are refused for it (a single statement can't be confirmed)",
            name,
        )
    spec = _spec(name, raw.get("credentials"), oauth_providers)
    write = raw.get("write")
    if write is True or write == {}:
        write = {"approval": "impact"}
    if write is not None and write is not False:
        if not isinstance(write, Mapping) or write.get("approval", "impact") not in APPROVALS:
            raise fail(f"write.approval must be one of {', '.join(APPROVALS)}")
    limit = MAX_ROWS_LIMIT[backend]
    max_rows = raw.get("max_rows", DEFAULT_MAX_ROWS)
    if not isinstance(max_rows, int) or isinstance(max_rows, bool) or not 1 <= max_rows <= limit:
        raise fail(f"max_rows must be an integer from 1 to {limit} for backend {backend}")
    seed = raw.get("seed")
    if seed is not None:
        if backend != "duckdb":
            raise fail("seed is only for backend duckdb")
        seed = (base_dir / str(seed)).resolve()
        if not seed.is_file():
            raise fail(f"seed file {str(seed)!r} does not exist")
    return DataSource(
        name=name,
        display_name=str(raw.get("display_name") or name),
        url=url if backend != "duckdb" or url == ":memory:" else str((base_dir / os.path.expanduser(url)).resolve()),
        backend=backend,
        spec=spec,
        parameters=_parameters(name, raw.get("parameters"), spec),
        # write.approval is checked against APPROVALS above.
        write=WritePolicy(cast(Approval, write.get("approval", "impact"))) if isinstance(write, Mapping) else None,
        max_rows=max_rows,
        description=str(raw.get("description") or ""),
        seed=seed,
    )


def parse_sources(
    raw: Mapping[str, Any], *, oauth_providers: Iterable[str] | None = None, base_dir: Path | None = None
) -> dict[str, DataSource]:
    """Every source, validated. ``oauth_providers``: the ``OAUTH_PROVIDERS`` names, to check
    oauth sources against (empty: not checked, a warning)."""
    providers = set(oauth_providers or ())
    sources = {}
    for name, settings in raw.items():
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"JDBC_SOURCES: source names must be identifiers, got {name!r}")
        sources[name] = _source(name, settings, providers, base_dir or Path.cwd())
    return sources


def apply_mapping(source: DataSource, credential: Credential | None) -> Connection:
    """The source's ``parameters`` with ``{credential.<field>}`` filled from ``credential``."""
    values = SimpleNamespace(**dict(credential.values)) if credential is not None else SimpleNamespace()
    return Connection(source.name, source.url, {k: v.format(credential=values) for k, v in source.parameters.items()})
