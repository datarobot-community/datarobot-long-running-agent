"""Runtime configuration, read once from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

from core.config import parse_list
from core.xaa import FlowParams


def _plugins_from_env() -> tuple[str, ...]:
    """``PLUGINS``, in order (docs/guides/plugins.md, "Order"): the only switch. A listed plugin is
    on; unset or empty loads none. Names only: ``backend.extensions.load_plugins`` imports
    ``plugins.<name>``."""
    return tuple(parse_list(os.getenv("PLUGINS", "")))


@dataclass(frozen=True)
class Settings:
    datarobot_endpoint: str = field(default_factory=lambda: os.environ["DATAROBOT_ENDPOINT"].rstrip("/"))
    datarobot_api_token: str = field(default_factory=lambda: os.environ["DATAROBOT_API_TOKEN"])
    # LiteLLM model name, as `dr start` writes it; backend.graph.gateway_model maps it to the gateway's.
    llm_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "datarobot/anthropic/claude-haiku-4-5-20251001")
    )
    # An LLM served by a DataRobot workload instead of the LLM Gateway (backend.graph.llm_endpoint).
    # Not WORKLOAD_ID: that one is the agent's own workload.
    llm_workload_id: str | None = field(default_factory=lambda: os.getenv("LLM_WORKLOAD_ID") or None)
    # Any OpenAI-compatible base URL; wins over LLM_WORKLOAD_ID and the gateway.
    llm_base_url: str | None = field(default_factory=lambda: os.getenv("LLM_BASE_URL") or None)
    llm_max_tokens: int | None = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "0")) or None)
    # "default" (agent/), "travel" (examples/travel/: flight tools and approvals), or the path
    # of any importable package in the agent/ layout (see backend.graph.get_profile).
    agent_profile: str = field(default_factory=lambda: os.getenv("AGENT_PROFILE", "default"))
    # LLM Gateway calls (see docs/concepts/architecture.md, "Resilience"). LLM_TIMEOUT bounds
    # connecting and sending; LLM_STREAM_TIMEOUT bounds each wait for the model: a gap between
    # streamed chunks, or a response that isn't streamed. It is the longer one because a long
    # tool argument arrives in one piece, after the model has written all of it. The OpenAI SDK
    # retries 408/429/5xx and connect errors LLM_MAX_RETRIES times. A streaming call with no first
    # token within LLM_TTFT_TIMEOUT seconds (0 = off) is cancelled and restarted up to
    # LLM_TTFT_RETRIES times.
    llm_timeout: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT", "60")))
    llm_stream_timeout: float = field(default_factory=lambda: float(os.getenv("LLM_STREAM_TIMEOUT", "300")))
    llm_max_retries: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "2")))
    llm_ttft_timeout: float = field(default_factory=lambda: float(os.getenv("LLM_TTFT_TIMEOUT", "20")))
    llm_ttft_retries: int = field(default_factory=lambda: int(os.getenv("LLM_TTFT_RETRIES", "1")))
    # How a subagent's work (the `task` tool) reaches the client over AG-UI (ag-ui-langgraph's
    # subagent_visibility): "attributed" (SUBAGENT_* events, subagent_run_id on its events,
    # rendered as a nested block), "inline" (as the parent's own work) or "hidden" (only the
    # task call and its result).
    subagent_visibility: str = field(default_factory=lambda: os.getenv("AGENT_SUBAGENT_VISIBILITY", "attributed"))
    # OTLP export to DataRobot goes to the workload (WORKLOAD_ID), else in dev to the use case
    # (DATAROBOT_USE_CASE_ID), else nowhere: see backend.platform.telemetry.otel_entity.
    otel_metrics_enabled: bool = field(default_factory=lambda: os.getenv("OTEL_METRICS_ENABLED", "") == "true")
    # Traces: OTLP/HTTP to DataRobot (needs a workload or use case), or console for local runs.
    otel_traces_enabled: bool = field(default_factory=lambda: os.getenv("OTEL_TRACES_ENABLED", "") == "true")
    otel_traces_exporter: str = field(default_factory=lambda: os.getenv("OTEL_TRACES_EXPORTER", "otlp"))
    # OTel GenAI semconv flag: record prompts, completions and tool arguments/results on spans.
    otel_capture_message_content: bool = field(
        default_factory=lambda: os.getenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "").lower() == "true"
    )
    # Logs: the root logger's records also go out as OTLP logs (stdio logging stays).
    otel_logs_enabled: bool = field(default_factory=lambda: os.getenv("OTEL_LOGS_ENABLED", "") == "true")
    otel_export_interval_ms: int = field(default_factory=lambda: int(os.getenv("OTEL_EXPORT_INTERVAL_MS", "10000")))
    # Memory space shared by every user of this app. Required: Pulumi creates it (infra/), and
    # the app never creates one itself.
    memory_space_id: str | None = field(default_factory=lambda: os.getenv("MEMORY_SPACE_ID") or None)
    # Local/test only: count Memory Service calls per endpoint and serve them at
    # /api/debug/memory-calls (no auth, process-wide). Never set it on a workload.
    memory_call_counts: bool = field(default_factory=lambda: os.getenv("MEMORY_CALL_COUNTS", "") == "true")
    # Memory Service retries of connect/read errors and 429/502/503/504: up to MEMORY_RETRIES,
    # full-jitter backoff from MEMORY_BACKOFF_BASE doubling to MEMORY_BACKOFF_MAX seconds, a
    # 429's Retry-After capped at MEMORY_RETRY_AFTER_MAX, and no retry starting after
    # MEMORY_RETRY_BUDGET seconds (so a 30s read timeout is not retried by default).
    memory_retries: int = field(default_factory=lambda: int(os.getenv("MEMORY_RETRIES", "3")))
    memory_backoff_base: float = field(default_factory=lambda: float(os.getenv("MEMORY_BACKOFF_BASE", "0.2")))
    memory_backoff_max: float = field(default_factory=lambda: float(os.getenv("MEMORY_BACKOFF_MAX", "2")))
    memory_retry_after_max: float = field(default_factory=lambda: float(os.getenv("MEMORY_RETRY_AFTER_MAX", "10")))
    memory_retry_budget: float = field(default_factory=lambda: float(os.getenv("MEMORY_RETRY_BUDGET", "10")))
    # Threads whose checkpoint log stays cached in process memory (LRU).
    cached_threads: int = field(default_factory=lambda: int(os.getenv("CACHED_THREADS", "256")))
    # Credential resolver chain (see backend.platform.credentials and docs/guides/credentials.md):
    # order of built-ins (env, headers, platform_oauth; plugin resolvers not listed go last);
    # env var overrides "github=GH_TOKEN"; providers read from x-datarobot-<provider>-access-token;
    # the provider X-DataRobot-External-Access-Token stands for; "name=<provider id>" pairs
    # for DataRobot OAuth (empty: PlatformOAuth off).
    credential_resolvers: str = field(
        default_factory=lambda: os.getenv("CREDENTIAL_RESOLVERS", "env,headers,stored,platform_oauth,signin")
    )
    credential_env: str = field(default_factory=lambda: os.getenv("CREDENTIAL_ENV", ""))
    credential_header_providers: str = field(default_factory=lambda: os.getenv("CREDENTIAL_HEADER_PROVIDERS", ""))
    external_token_provider: str = field(default_factory=lambda: os.getenv("EXTERNAL_TOKEN_PROVIDER", "external"))
    # XAA_*: this agent's cross-application access settings (docs/concepts/xaa.md); None when unset.
    xaa: FlowParams | None = field(default_factory=lambda: FlowParams.from_env("XAA_"))
    # Reject requests whose IdP token isn't for xaa.target_audience (backend.platform.audience).
    xaa_claim_validation: bool = field(default_factory=lambda: os.getenv("XAA_CLAIM_VALIDATION", "").lower() == "true")
    oauth_providers: str = field(default_factory=lambda: os.getenv("OAUTH_PROVIDERS", ""))
    # Where PlatformOAuth's AsyncOAuth calls /externalOAuth/ (default: DATAROBOT_ENDPOINT); e.g. the
    # local mock or the OAuth broker. It is sent DATAROBOT_API_TOKEN as Bearer: only trusted hosts.
    oauth_endpoint: str | None = field(default_factory=lambda: (os.getenv("OAUTH_ENDPOINT") or "").rstrip("/") or None)
    # Strict identity (docs/guides/credentials.md, "Strict identity"): no shared or app token stands in
    # for a user credential (env for per-user providers, the A2A/MCP DATAROBOT_API_TOKEN
    # fallbacks), and a request identified only by a mutable header (email, login) is refused.
    strict_identity: bool = field(default_factory=lambda: os.getenv("STRICT_IDENTITY", "").lower() == "true")
    # A run that resumes a paused thread recorded under another agent version (docs/concepts/runs.md):
    # "flag" logs it and marks the run's record (version_mismatch); "refuse" ends the run with
    # RUN_ERROR and leaves the thread paused.
    # Where runs, threads and documents are stored (core/storage.py). Only "memory" for now.
    storage: str = field(default_factory=lambda: os.getenv("STORAGE", "memory"))
    run_version_mismatch: str = field(default_factory=lambda: os.getenv("RUN_VERSION_MISMATCH", "flag"))
    # Used when no identity header arrives (local dev, or workloads that don't forward identity).
    default_user: str = field(default_factory=lambda: os.getenv("DEFAULT_USER", "anonymous"))
    # Set by the Workload API; used to build the URL prefix the edge strips.
    workload_id: str | None = field(default_factory=lambda: os.getenv("WORKLOAD_ID") or None)
    # The DataRobot use case a dev run reports OTEL to when there is no workload. The infra/
    # stack resolves it (DATAROBOT_DEFAULT_USE_CASE, else one it creates) and `task start`
    # (infra:up:dev) writes it to .env; DATAROBOT_DEFAULT_USE_CASE itself is never read
    # here, so an id Pulumi couldn't find is never exported to.
    use_case_id: str | None = field(default_factory=lambda: os.getenv("DATAROBOT_USE_CASE_ID") or None)
    static_dir: str = field(default_factory=lambda: os.getenv("STATIC_DIR", "static"))
    # The chat UI's built-in slash commands: "all", "none", or a comma list of the ones to
    # keep (e.g. "new,help"). See docs/guides/customizing.md, "Slash commands".
    slash_builtins: str = field(default_factory=lambda: os.getenv("SLASH_BUILTINS", "all"))
    # The plugins to load, in order: plugins.<name> packages (comma list; see docs/guides/plugins.md).
    plugins: tuple[str, ...] = field(default_factory=_plugins_from_env)

    @property
    def otel_endpoint(self) -> str:
        explicit = os.getenv("DATAROBOT_OTEL_ENDPOINT")
        return (explicit or self.datarobot_endpoint.removesuffix("/api/v2") + "/otel").rstrip("/")

    @property
    def root_path(self) -> str:
        """Public path prefix the DataRobot edge strips before requests reach the container."""
        if explicit := os.getenv("ROOT_PATH"):
            return explicit.rstrip("/")
        if self.workload_id:
            return f"/api/v2/endpoints/workloads/{self.workload_id}"
        return ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
