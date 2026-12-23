"""Runtime configuration: ``workflow.yaml`` and env, env winning, validated once at startup."""

from __future__ import annotations

import json
import logging
import os
import re
import types
from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin

import yaml
from pydantic import BaseModel, Field, PrivateAttr, ValidationError, create_model, field_validator
from pydantic.fields import FieldInfo

from core.config import WorkflowConfig, env, parse_list, parse_mapping
from core.workload_token import workload_token

logger = logging.getLogger(__name__)

# Read from the working directory: the repo root locally, /app in the image.
WORKFLOW_FILE = Path("workflow.yaml")


class Settings(WorkflowConfig):
    """Every setting, as ``read_settings`` loads it; ``settings_model`` adds a field per plugin
    section."""

    # Shown in the chat UI (frontend/src/branding.ts has the default).
    agent_name: str | None = None
    datarobot_endpoint: str
    # The app's own token. Unset on a workload with workload identity: read ``app_token``.
    datarobot_api_token: str = Field("", json_schema_extra=env(secret=True))
    # LiteLLM model name, as `dr start` writes it; backend.graph.gateway_model maps it to the gateway's.
    llm_model: str = "datarobot/anthropic/claude-haiku-4-5-20251001"
    # An LLM served by a DataRobot workload instead of the LLM Gateway (backend.graph.llm_endpoint).
    # Not WORKLOAD_ID: that one is the agent's own workload.
    llm_workload_id: str | None = None
    # Any OpenAI-compatible base URL; wins over LLM_WORKLOAD_ID and the gateway.
    llm_base_url: str | None = None
    llm_max_tokens: int | None = None  # 0: the model's default
    # "default" (agent/), "travel" (examples/travel/: flight tools and approvals), or the path
    # of any importable package in the agent/ layout (see backend.graph.get_profile).
    agent_profile: str = "default"
    # LLM Gateway calls (see docs/concepts/architecture.md, "Resilience"). LLM_TIMEOUT bounds
    # connecting and sending; LLM_STREAM_TIMEOUT bounds each wait for the model: a gap between
    # streamed chunks, or a response that isn't streamed. It is the longer one because a long
    # tool argument arrives in one piece, after the model has written all of it. The OpenAI SDK
    # retries 408/429/5xx and connect errors LLM_MAX_RETRIES times. A streaming call with no first
    # token within LLM_TTFT_TIMEOUT seconds (0 = off) is cancelled and restarted up to
    # LLM_TTFT_RETRIES times.
    llm_timeout: float = 60
    llm_stream_timeout: float = 300
    llm_max_retries: int = 2
    llm_ttft_timeout: float = 20
    llm_ttft_retries: int = 1
    # How a subagent's work (the `task` tool) reaches the client over AG-UI (ag-ui-langgraph's
    # subagent_visibility): "attributed" (SUBAGENT_* events, subagent_run_id on its events,
    # rendered as a nested block), "inline" (as the parent's own work) or "hidden" (only the
    # task call and its result).
    subagent_visibility: str = Field("attributed", json_schema_extra=env("AGENT_SUBAGENT_VISIBILITY"))
    # OTLP export to DataRobot goes to the workload (WORKLOAD_ID), else in dev to the use case
    # (DATAROBOT_USE_CASE_ID), else nowhere: see backend.platform.telemetry.otel_entity.
    otel_metrics_enabled: bool = False
    # Traces: OTLP/HTTP to DataRobot (needs a workload or use case), or console for local runs.
    otel_traces_enabled: bool = False
    otel_traces_exporter: str = "otlp"
    # Spans go out in batches off the request path. Only "simple" changes that: each span is sent as
    # it ends, blocking the run. For E2E tests, which read spans right after a run; never in production.
    otel_span_processor: str = Field("batch", json_schema_extra=env("DATAROBOT_OTEL_SPAN_PROCESSOR"))
    # OTel GenAI semconv flag: record prompts, completions and tool arguments/results on spans.
    otel_capture_message_content: bool = Field(
        False, json_schema_extra=env("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT")
    )
    # Logs: the root logger's records also go out as OTLP logs (stdio logging stays).
    otel_logs_enabled: bool = False
    otel_export_interval_ms: int = 10000
    # Memory space shared by every user of this app. Required: Pulumi creates it (infra/), and
    # the app never creates one itself.
    memory_space_id: str | None = None
    # Local/test only: count Memory Service calls per endpoint and serve them at
    # /api/debug/memory-calls (no auth, process-wide). Never set it on a workload.
    memory_call_counts: bool = False
    # Memory Service retries of connect/read errors and 429/502/503/504: up to MEMORY_RETRIES,
    # full-jitter backoff from MEMORY_BACKOFF_BASE doubling to MEMORY_BACKOFF_MAX seconds, a
    # 429's Retry-After capped at MEMORY_RETRY_AFTER_MAX, and no retry starting after
    # MEMORY_RETRY_BUDGET seconds (so a 30s read timeout is not retried by default).
    memory_retries: int = 3
    memory_backoff_base: float = 0.2
    memory_backoff_max: float = 2
    memory_retry_after_max: float = 10
    memory_retry_budget: float = 10
    # Threads whose checkpoint log stays cached in process memory (LRU).
    cached_threads: int = 256
    # The provider X-DataRobot-External-Access-Token stands for (docs/guides/credentials.md).
    external_token_provider: str = "external"
    # Where PlatformOAuth's AsyncOAuth calls /externalOAuth/ (default: DATAROBOT_ENDPOINT); e.g. the
    # local mock or the OAuth broker. It is sent DATAROBOT_API_TOKEN as Bearer: only trusted hosts.
    oauth_endpoint: str | None = None
    # Strict identity (docs/guides/credentials.md, "Strict identity"): no shared or app token stands in
    # for a user credential (env for per-user providers, the A2A/MCP DATAROBOT_API_TOKEN
    # fallbacks), and a request identified only by a mutable header (email, login) is refused.
    strict_identity: bool = False
    # Encrypts the request tokens kept with a thread (``stored``; off when empty) and signs the MCP
    # auth context. At least 32 bytes. The previous key still decrypts after a rotation.
    session_secret_key: str = Field("", json_schema_extra=env(secret=True))
    session_secret_key_previous: str = Field("", json_schema_extra=env(secret=True))
    # Where runs, threads and documents are stored (core/storage.py). Only "memory" for now.
    storage: str = "memory"
    # A run that resumes a paused thread recorded under another agent version (docs/concepts/runs.md):
    # "flag" logs it and marks the run's record (version_mismatch); "refuse" ends the run with
    # RUN_ERROR and leaves the thread paused.
    run_version_mismatch: str = "flag"
    # Used when no identity header arrives (local dev, or workloads that don't forward identity).
    default_user: str = "anonymous"
    # Set by the Workload API; used to build the URL prefix the edge strips.
    workload_id: str | None = None
    # The DataRobot use case a dev run reports OTEL to when there is no workload. The infra/
    # stack resolves it (DATAROBOT_DEFAULT_USE_CASE, else one it creates) and `task start`
    # (infra:up:dev) writes it to .env; DATAROBOT_DEFAULT_USE_CASE itself is never read
    # here, so an id Pulumi couldn't find is never exported to.
    use_case_id: str | None = Field(None, json_schema_extra=env("DATAROBOT_USE_CASE_ID"))
    static_dir: str = "static"
    log_level: str = "INFO"
    # The plugins to load, in order: plugins.<name> packages (docs/guides/plugins.md). Env only:
    # `dr start` writes it to .env, and infra/ reads it there to create a plugin's resources.
    plugins: tuple[str, ...] = Field((), json_schema_extra=env(env_only=True))
    # Where each key came from: ``{dotted key: "env NAME" or "workflow.yaml"}`` (``describe``).
    _sources: dict[str, str] = PrivateAttr(default_factory=dict)

    @property
    def app_token(self) -> str:
        """The app's own DataRobot token: ``DATAROBOT_API_TOKEN``, else the workload's identity token
        (``core.workload_token``). Read it at each call, never once at startup: the workload token
        expires. Raises when neither is set."""
        # The LLM, Memory Service and OTLP read this per call. PlatformOAuth and the plugins read it
        # once at startup, so a workload must restart within the token's 7 days.
        if self.datarobot_api_token:
            return self.datarobot_api_token
        if (token := workload_token()) is None:
            raise RuntimeError("Set DATAROBOT_API_TOKEN, or run as a workload with workload identity on")
        return token

    @field_validator("datarobot_endpoint", "oauth_endpoint")
    @classmethod
    def _no_trailing_slash(cls, value: str | None) -> str | None:
        return value.rstrip("/") or None if value is not None else None

    @field_validator("llm_max_tokens")
    @classmethod
    def _zero_is_default(cls, value: int | None) -> int | None:
        return value or None

    @property
    def otel_endpoint(self) -> str:
        """OTLP base URL. Workload API sets ``OTEL_EXPORTER_OTLP_ENDPOINT`` to its OTel relay; an
        Agent Runtime Grid's gateway has no ``/otel`` route, so the relay is the only way out there."""
        explicit = os.getenv("DATAROBOT_OTEL_ENDPOINT") or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
        return (explicit or self.datarobot_endpoint.removesuffix("/api/v2") + "/otel").rstrip("/")

    @property
    def enclave_endpoint(self) -> str:
        """API base for services local to this workload's Enclave (Memory API first): the Enclave's
        host when an Enclave routes this workload (``enclave_route``), else DATAROBOT_ENDPOINT. Calls
        to it stay in the Enclave, so they keep working while the Hub is unreachable.
        DATAROBOT_ENDPOINT stays the Hub, for Hub-only APIs."""
        if route := enclave_route():
            return f"https://{route[0]}/api/v2"
        return self.datarobot_endpoint

    @property
    def root_path(self) -> str:
        """Public path prefix the DataRobot edge strips before requests reach the container: the
        Enclave's when it routes the workload (``enclave_route``), else the Hub's."""
        if explicit := os.getenv("ROOT_PATH"):
            return explicit.rstrip("/")
        if route := enclave_route():
            return route[1]
        if self.workload_id:
            return f"/api/v2/endpoints/workloads/{self.workload_id}"
        return ""

    @property
    def public_endpoint(self) -> str:
        """Where clients reach this workload: the Enclave's host, else DATAROBOT_ENDPOINT. Only its
        scheme and host are used, with ``root_path``; an explicit ROOT_PATH keeps DATAROBOT_ENDPOINT."""
        if not os.getenv("ROOT_PATH") and (route := enclave_route()):
            return f"https://{route[0]}"
        return self.datarobot_endpoint


def enclave_route() -> tuple[str, str] | None:
    """Host and path prefix of a workload an Enclave routes behind its own gateway. The Workload API
    injects both there (DR_WORKLOAD_EXTERNAL_URL_HOST, DR_WORKLOAD_EXTERNAL_URL_PREFIX), and the Hub's
    /api/v2/endpoints/workloads/<id> route doesn't serve that workload. None elsewhere."""
    host = os.getenv("DR_WORKLOAD_EXTERNAL_URL_HOST", "").strip().removeprefix("https://").strip("/")
    prefix = os.getenv("DR_WORKLOAD_EXTERNAL_URL_PREFIX", "").strip().strip("/")
    return (host, f"/{prefix}") if host and prefix else None


def env_name(field: str, extra: Any, section: str = "") -> str:
    """The env var for a key: ``LLM_MODEL`` for ``llm_model``, ``MCP_TIMEOUT`` for ``mcp.timeout``,
    unless the field names its own (``core.config.env``)."""
    named = extra.get("env") if isinstance(extra, dict) else None
    return str(named) if named else f"{section}_{field}".upper().lstrip("_")


def _section(annotation: Any) -> type[BaseModel] | None:
    """The model of a block field (``XAAConfig | None`` -> ``XAAConfig``), else None. A union with
    a plain value (``"xaa" | TokenAuth``) is a value, read whole."""
    args = get_args(annotation) if get_origin(annotation) in (Union, types.UnionType) else (annotation,)
    models = [t for t in args if t is not type(None)]
    model = models[0] if len(models) == 1 else None
    return model if isinstance(model, type) and issubclass(model, BaseModel) else None


def _map_of(annotation: Any) -> Any:
    """The value type of a ``dict[str, X]`` field (``core.config.named``), else None."""
    args = get_args(annotation)
    return args[1] if get_origin(annotation) is dict and len(args) == 2 else None


def _items(annotation: Any) -> set[Any]:
    """The item types of every list, tuple or set in ``annotation``."""
    if get_origin(annotation) in (Union, types.UnionType):
        return set().union(*(_items(a) for a in get_args(annotation)))
    return set(get_args(annotation)) - {Ellipsis} if get_origin(annotation) in (list, tuple, set) else set()


def _lists_of_blocks(model: type[BaseModel], where: str = "") -> list[str]:
    """Dotted keys of ``model`` holding a list of blocks; config uses maps keyed by name instead."""
    found: list[str] = []
    for name, f in model.model_fields.items():
        key = f"{where}.{name}" if where else name
        if any(dict in _kinds(t) or _section(t) for t in _items(f.annotation)):
            found.append(key)
        if sub := _section(f.annotation) or _section(_map_of(f.annotation)):
            found += _lists_of_blocks(sub, key)
    return found


def _kinds(annotation: Any) -> set[Any]:
    if get_origin(annotation) in (Union, types.UnionType):
        return set().union(*(_kinds(a) for a in get_args(annotation)))
    return {get_origin(annotation) or annotation}


def _parse(raw: str, annotation: Any) -> Any:
    """An env value for ``annotation``: JSON for ``[``/``{`` when it takes a list, dict or model, a comma list or ``a=b`` map for a list
    or dict that a plain string can't be, else the string (Pydantic converts numbers and booleans)."""
    kinds = _kinds(annotation)
    structured = kinds & {list, tuple, set, dict} or any(
        isinstance(k, type) and issubclass(k, BaseModel) for k in kinds
    )
    if raw[:1] in "[{" and structured:
        return json.loads(raw)
    plain = bool(kinds & {str, Literal})
    if kinds & {list, tuple, set} and (not plain or "," in raw):
        return parse_list(raw)
    if dict in kinds and not plain:
        return parse_mapping(raw)
    return raw


def env_values(
    model: type[BaseModel], environ: Mapping[str, str], file: Mapping[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, str]]:
    """The keys of ``model`` set in env, and ``{dotted key: env var}``. A block's keys read
    ``<BLOCK>_<KEY>`` at any depth (``MCP_TIMEOUT``, ``XAA_TRUSTED_ISSUER``). A map of blocks reads
    whole as JSON (``MCP_SERVERS``), and each block the file has reads key by key
    (``MCP_SERVERS_JIRA_URL``); a block only env adds comes in the JSON. An empty variable counts
    as unset. Fails when two keys would read the same variable."""
    sources: dict[str, str] = {}
    names: dict[str, str] = {}

    def value(f: FieldInfo, var: str, key: str) -> Any:
        if var in names and names[var] != key:
            raise ValueError(f"{key} and {names[var]} both read {var}")
        names[var] = key
        if not (raw := environ.get(var, "").strip()):
            return None
        try:
            parsed = _parse(raw, f.annotation)
        except ValueError as e:
            raise ValueError(f"{var}: {e}") from None
        sources[key] = var
        return parsed

    def read(fields: Mapping[str, FieldInfo], prefix: str, where: str, data: Any) -> dict[str, Any]:
        found: dict[str, Any] = {}
        for name, f in fields.items():
            extra = f.json_schema_extra if isinstance(f.json_schema_extra, dict) else {}
            if extra.get("file_only"):
                continue
            key, var = f"{where}.{name}" if where else name, env_name(name, extra, prefix)
            here = data.get(name) if isinstance(data, Mapping) else None
            if sub := _section(f.annotation):
                if nested := read(sub.model_fields, var, key, here):
                    found[name] = nested
                continue
            got = value(f, var, key)
            item = _map_of(f.annotation)
            if (_section(item) or get_origin(item) is dict) and isinstance(here, Mapping):
                blocks = {}
                for k, block in here.items():
                    # A free-form block (jdbc's) reads the keys the file gives it.
                    model_ = _section(item)
                    keys = model_.model_fields if model_ else {b: FieldInfo() for b in block or {}}
                    if nested := read(keys, f"{var}_{k}".upper(), f"{key}.{k}", block):
                        blocks[k] = nested
                if blocks:
                    got = _merge(got if isinstance(got, dict) else {}, blocks)
            if got is not None:
                found[name] = got
        return found

    return read(model.model_fields, "", "", file or {}), sources


def _flagged(model: type[BaseModel], flag: str) -> set[str]:
    """Dotted keys whose field sets ``flag`` (``core.config.env``): ``env_only`` or ``secret``."""
    keys = set()
    for name, f in model.model_fields.items():
        if isinstance(f.json_schema_extra, dict) and f.json_schema_extra.get(flag):
            keys.add(name)
        elif sub := _section(f.annotation):
            keys |= {f"{name}.{k}" for k in _flagged(sub, flag) if "." not in k}
    return keys


def _merge(base: dict[str, Any], top: Mapping[str, Any]) -> dict[str, Any]:
    """``top`` over ``base``: mappings merge key by key, anything else (a list too) is replaced."""
    out = dict(base)
    for key, value in top.items():
        out[key] = _merge(out[key], value) if isinstance(out.get(key), dict) and isinstance(value, dict) else value
    return out


_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_env(value: Any, where: str = "", environ: Mapping[str, str] = os.environ) -> Any:
    """Every ``${VAR}`` in ``value``'s string values (not keys) replaced with that env var. An unset or blank one
    raises, naming where it is, as a blank env override counts as unset."""
    if isinstance(value, str):

        def var(match: re.Match[str]) -> str:
            if not (found := environ.get(match.group(1), "")).strip():
                raise ValueError(f"{where or 'value'}: ${{{match.group(1)}}} is not set")
            return found

        return _VAR.sub(var, value)
    if isinstance(value, dict):
        return {k: expand_env(v, f"{where}.{k}" if where else str(k), environ) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v, f"{where}[{i}]", environ) for i, v in enumerate(value)]
    return value


def settings_model(sections: Mapping[str, type[BaseModel]]) -> type[Settings]:
    """``Settings`` with a field per plugin section, required when the section has a required key.
    Fails on a list of blocks anywhere in it."""
    if taken := set(sections) & set(Settings.model_fields):
        raise ValueError(f"Plugin sections {sorted(taken)} clash with core settings")
    fields: dict[str, Any] = {
        name: (
            model,
            ... if any(f.is_required() for f in model.model_fields.values()) else Field(default_factory=model),
        )
        for name, model in sections.items()
    }
    model = create_model("Settings", __base__=Settings, **fields)
    if lists := _lists_of_blocks(model):
        raise ValueError(f"{', '.join(lists)}: a list of blocks; use a map keyed by name (core.config.named)")
    return model


def read_file(path: Path) -> dict[str, Any]:
    """``workflow.yaml`` as a mapping; no file is ``{}``. A file must say ``version: 1``."""
    if not path.is_file():
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ValueError(f"{path}: {e}") from None
    if not isinstance(raw, dict) or "version" not in raw:
        raise ValueError(f"{path}: expected a mapping with version: 1")
    return raw


def plugin_names(environ: Mapping[str, str] = os.environ) -> tuple[str, ...]:
    """``PLUGINS``, loaded in this order (docs/guides/plugins.md, "Order"); unset or empty loads none."""
    return tuple(parse_list(environ.get("PLUGINS", "")))


def read_settings(
    sections: Mapping[str, type[BaseModel]],
    off: Iterable[str] | None = None,
    path: Path = WORKFLOW_FILE,
    environ: Mapping[str, str] = os.environ,
    **overrides: Any,
) -> Settings:
    """Every setting: ``path``, then env over it, then ``overrides`` (tests) over both, validated
    with plugin ``sections`` (``backend.extensions.load_settings`` passes the loaded plugins').
    File keys in ``off`` (plugins that aren't loaded) are skipped, ``${VAR}``s and all; ``None``
    skips every key the model lacks. ``${VAR}`` is expanded in the file's values only. Any problem
    raises ``ValueError`` naming the file or the env var."""
    model = settings_model(sections)
    file = read_file(path)
    skip = set(file) - set(model.model_fields) if off is None else set(off) - set(model.model_fields)
    file = {k: v for k, v in file.items() if k not in skip}
    if env_only := sorted(k for k in _flagged(model, "env_only") if _get(file, k) is not None):
        raise ValueError(f"{path}: set {', '.join(env_only)} in env, not in the file (a secret, or read by dr)")
    try:
        from_env, sources = env_values(model, environ, file)
        data = _merge(_merge(expand_env(file, environ=environ), from_env), overrides)
        settings = model.model_validate(data)
    except (ValueError, ValidationError) as e:
        raise ValueError(f"{path} and env: {e}") from None
    settings._sources.update({k: str(path) for k in _leaves(file)})
    settings._sources.update({k: f"env {v}" for k, v in sources.items()})
    for key in sorted(sources):
        if _get(file, key) is not None:
            logger.info("Config: env %s overrides %s in %s", sources[key], key, path)
    return settings


def _leaves(data: Mapping[str, Any]) -> list[str]:
    """Dotted keys of the file down to a section's keys."""
    return [f"{k}.{sk}" for k, v in data.items() if isinstance(v, dict) for sk in v] + [
        k for k, v in data.items() if not isinstance(v, dict)
    ]


def describe(settings: Settings, everything: bool = False) -> list[str]:
    """``key = value  (source)`` per key down to a section's keys, secrets masked. Without
    ``everything``, only keys set in the file or env."""
    secrets = _flagged(type(settings), "secret")
    lines = []
    for name, f in type(settings).model_fields.items():
        value = getattr(settings, name)
        keys = (
            [(f"{name}.{k}", getattr(value, k)) for k in type(value).model_fields]
            if isinstance(value, BaseModel)
            else [(name, value)]
        )
        for key, v in keys:
            source = settings._sources.get(key) or settings._sources.get(name) or "default"
            if source == "default" and not everything:
                continue
            shown = "***" if key in secrets and v else _short(v)
            lines.append(f"{key} = {shown}  ({source})")
    # Keys inside a map's blocks, set from env (MCP_SERVERS_JIRA_URL).
    lines += [
        f"{k} = {_short(_get(settings, k))}  ({v})" for k, v in sorted(settings._sources.items()) if k.count(".") > 1
    ]
    return lines


def _short(value: Any) -> str:
    if isinstance(value, (dict, BaseModel)):
        return "{...}"
    return repr(value) if isinstance(value, str) else str(value)


def _get(data: Any, dotted: str) -> Any:
    """The value at ``dotted`` in a mapping or a model, else None."""
    for part in dotted.split("."):
        if isinstance(data, BaseModel):
            data = getattr(data, part, None)
        elif isinstance(data, Mapping):
            data = data.get(part)
        else:
            return None
    return data


@lru_cache
def get_settings() -> Settings:
    """The core settings, without plugin sections, for code that runs outside a request's app
    (``backend.platform.identity``). The app's own come from ``backend.extensions.load_settings``."""
    return read_settings({})
