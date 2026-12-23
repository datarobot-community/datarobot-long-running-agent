# Configuration

Every setting is one key, set in `workflow.yaml` at the repo root, in env, or left at its default.
Env wins over the file. Locally, `task dev` and `task e2e` load env from `.env`, which `dr start`
writes. Deployed, env comes from `environmentVars` in `.datarobot.yaml` (see
[Deployment](../guides/deployment.md)). The file format, precedence and the mapping from NAT:
[workflow.yaml](workflow-yaml.md). `task config` prints what the app would run with.

## Lists and blocks

These are usually set in `workflow.yaml`. Named blocks are maps by name; env sets a key inside
one: `MCP_SERVERS_JIRA_URL` for `mcp.servers.jira.url`.

| Key | Env var | Default | Purpose |
|---|---|---|---|
| `version` | — | `1` | Required in the file. Not read from env |
| `slash_builtins` | `SLASH_BUILTINS` | `all` | The chat UI's built-in slash commands: `all`, `none`, or a list of the ones to keep, such as `[new, help]` (see [Slash commands](../guides/customizing.md#slash-commands)) |
| `credentials.resolvers` | `CREDENTIALS_RESOLVERS` | `[env, headers, stored, platform_oauth, signin]` | Resolver order. Plugin resolvers not listed go last. See [Credentials](../guides/credentials.md) |
| `credentials.header_providers` | `CREDENTIALS_HEADER_PROVIDERS` | `[]` | Providers read from `x-datarobot-<provider>-access-token` headers |
| `oauth.providers` | `OAUTH_PROVIDERS` (JSON) | None (off) | DataRobot OAuth providers for `platform_oauth` and the oauth plugin, by name: `id` (the provider id), `display_name` (default: the name). With `oauth` in `PLUGINS`, `task start` and `task deploy` write `OAUTH_PROVIDERS`, so list your own providers in `workflow.yaml` |
| `xaa.trusted_issuer` | `XAA_TRUSTED_ISSUER` | Unset (off) | The Okta org. The only issuer outbound [XAA](../concepts/xaa.md#settings) sends a user's token to |
| `xaa.exchange_audience`, `xaa.token_url`, `xaa.token_audience`, `xaa.scopes` | `XAA_EXCHANGE_AUDIENCE`, `XAA_TOKEN_URL`, `XAA_TOKEN_AUDIENCE`, `XAA_SCOPES` | Unset, `[read_data]` | This agent's own XAA flow: what its card publishes and callers' tokens are checked against. `exchange_audience` and `token_url` go together |
| `xaa.token_endpoint_auth_method` | `XAA_TOKEN_ENDPOINT_AUTH_METHOD` | `private_key_jwt` | The only value |
| `xaa.claim_validation` | `XAA_CLAIM_VALIDATION` | `false` | `true` rejects a request whose IdP token isn't for `xaa.token_audience`, on every API. Needs `token_audience` |
| `xaa.token_exchange_impl` | `XAA_TOKEN_EXCHANGE_IMPL` | `okta_sdk` | The exchange implementation: `okta_sdk` or `http` |

## Core

These settings apply to every deployment.

| Key | Env var | Default | Purpose |
|---|---|---|---|
| `datarobot_endpoint` / `datarobot_api_token` | `DATAROBOT_ENDPOINT` / `DATAROBOT_API_TOKEN` | Required; the token not with workload identity | DataRobot API base URL (the `/api/v2` form) and API token. On a workload, the platform injects the endpoint and the `api-key` env source the token. Without a token the app uses the workload identity token ([Workload identity](../concepts/workload-identity.md)) |
| `agent_name` | `AGENT_NAME` | Unset | The name in the chat UI's sidebar and on the browser tab. `task deploy` sets it to `name` in `.datarobot.yaml`. Unset: "Long-Running Agent" |
| `llm_model` | `LLM_MODEL` | `anthropic/claude-haiku-4-5-20251001` | [LLM Gateway](https://docs.datarobot.com/en/docs/agentic-ai/genai-code/dr-llm-gateway.html) model, or with `LLM_WORKLOAD_ID` or `LLM_BASE_URL`, the model name that server expects (sent as it is) |
| `llm_workload_id` | `LLM_WORKLOAD_ID` | Unset | Call the LLM served by this DataRobot workload (a custom model or NIM) at `{DATAROBOT_ENDPOINT}/endpoints/workloads/<id>/v1` instead of the LLM Gateway. Not `WORKLOAD_ID`, the agent's own workload |
| `llm_base_url` | `LLM_BASE_URL` | Unset | Any OpenAI-compatible base URL, for a workload the URL above can't reach (such as one behind a per-enclave host). Wins over `LLM_WORKLOAD_ID`. Called with `DATAROBOT_API_TOKEN` |
| `llm_max_tokens` | `LLM_MAX_TOKENS` | Unset | Cap on tokens per model response (`0` or unset: the model's default) |
| `agent_profile` | `AGENT_PROFILE` | `default` | `default` (the assistant in `agent/`), `travel` (the example in `examples/travel/`), or a package path in the same layout (`examples.support`) |
| `subagent_visibility` | `AGENT_SUBAGENT_VISIBILITY` | `attributed` | How subagent work reaches the client: `attributed` (subagent events, shown as a nested block), `inline` (as the main agent's own work), or `hidden` (only the `task` call and its result) |
| `default_user` | `DEFAULT_USER` | `anonymous` | User scope when no identity header is present (local runs) |
| `static_dir` | `STATIC_DIR` | `static` | Directory of the built frontend the backend serves |
| `log_level` | `LOG_LEVEL` | `INFO` | Python log level |
| `run_version_mismatch` | `RUN_VERSION_MISMATCH` | `flag` | A run that resumes a thread paused under another agent version: `flag` logs it and marks the run record, `refuse` ends the run with `RUN_ERROR`. Any other value fails at startup. See [Run record](../concepts/agent-version.md) |

## Memory Service

These settings choose the memory space and tune how it is used.

| Key | Env var | Default | Purpose |
|---|---|---|---|
| `memory_space_id` | `MEMORY_SPACE_ID` | Required | The app's memory space. Pulumi creates it: `task start` writes the dev stack's to `.env`, `task deploy` passes the deployed stack's to `$MEMORY_SPACE_ID` in `.datarobot.yaml` ([Resources](../concepts/resources.md)). Unset, the app fails at start-up |
| `storage` | `STORAGE` | `memory` | The [storage](../concepts/storage.md) implementation. `memory` (the Memory Service) is the only value; any other fails at startup |
| `cached_threads` | `CACHED_THREADS` | `256` | Threads whose checkpoint log stays replayed in process memory |
| `memory_call_counts` | `MEMORY_CALL_COUNTS` | Off | `true` counts Memory Service calls per endpoint (`GET /api/debug/memory-calls`). The route is unauthenticated, so never set it on a workload |

## Resilience

These settings control timeouts and retries for LLM Gateway and Memory Service calls.

| Key | Env var | Default | Purpose |
|---|---|---|---|
| `llm_timeout` | `LLM_TIMEOUT` | `60` | Seconds to connect to the LLM Gateway and send a request |
| `llm_stream_timeout` | `LLM_STREAM_TIMEOUT` | `300` | Seconds to wait for the model: between streamed chunks, or for a response that isn't streamed. A long tool argument arrives in one piece, so this is how long the model may spend writing one |
| `llm_max_retries` | `LLM_MAX_RETRIES` | `2` | OpenAI SDK retries of 408, 409, 429, 5xx and connection errors, with backoff and `Retry-After` |
| `llm_ttft_timeout` / `llm_ttft_retries` | `LLM_TTFT_TIMEOUT` / `LLM_TTFT_RETRIES` | `20` / `1` | Restart a streaming call with no first token within this many seconds (`0` turns it off), this many times |
| `memory_retries` | `MEMORY_RETRIES` | `3` | Memory Service retries of connect and read errors and 429, 502, 503 and 504 responses |
| `memory_backoff_base` / `memory_backoff_max` | `MEMORY_BACKOFF_BASE` / `MEMORY_BACKOFF_MAX` | `0.2` / `2` | Full-jitter exponential backoff between those retries, in seconds |
| `memory_retry_after_max` / `memory_retry_budget` | `MEMORY_RETRY_AFTER_MAX` / `MEMORY_RETRY_BUDGET` | `10` / `10` | Cap on a 429's `Retry-After`, in seconds; a failure after this many seconds isn't retried |

[Architecture](../concepts/architecture.md#resilience) describes how these work together.

## Credentials

See [Credentials](../guides/credentials.md).

The resolver order, header providers, env overrides, OAuth providers and XAA settings are in
[workflow.yaml](workflow-yaml.md).

| Key | Env var | Default | Purpose |
|---|---|---|---|
| `credentials.cache_seconds` | `CREDENTIAL_CACHE_SECONDS` | `60` | How long a token is reused in memory after it was obtained (an exchanged XAA token, within its run); `0` never reuses one. See [Token lifetime](../guides/credentials.md#token-lifetime) |
| `session_secret_key` | `SESSION_SECRET_KEY` | Empty | At least 32 bytes. Encrypts the request tokens kept with a thread (`stored`, off when empty) and signs the MCP auth context. `dr dotenv setup` generates it; `task deploy` stores it as a DataRobot credential |
| `session_secret_key_previous` | `SESSION_SECRET_KEY_PREVIOUS` | Empty | The key before a rotation: still decrypts stored tokens |
| `idp_agent_id`, `idp_agent_private_key_jwk` | `IDP_AGENT_ID`, `IDP_AGENT_PRIVATE_KEY_JWK` | Empty | The agent's Okta principal and private key, for outbound XAA |
| `external_token_provider` | `EXTERNAL_TOKEN_PROVIDER` | `external` | Provider name for `X-DataRobot-External-Access-Token` |
| `strict_identity` | `STRICT_IDENTITY` | `false` | `true`: no shared or app token stands in for a user's credential, and requests without `x-datarobot-user-id` but with an email or login header are refused. See [Strict identity](../guides/credentials.md#strict-identity) |
| `oauth_endpoint` | `OAUTH_ENDPOINT` | `DATAROBOT_ENDPOINT` | Where `platform_oauth` calls `/externalOAuth/`. It is sent `DATAROBOT_API_TOKEN` as a Bearer token, so point it only at hosts you trust |

## Telemetry

[Telemetry](telemetry.md) lists the metrics and span attributes. See also DataRobot's
[tracing docs](https://docs.datarobot.com/en/docs/agentic-ai/agentic-eval/agentic-tracing.html).

| Key | Env var | Default | Purpose |
|---|---|---|---|
| `otel_metrics_enabled` | `OTEL_METRICS_ENABLED` | Off (`true` in the `.env` `dr start` writes and in `.datarobot.yaml`) | `true` exports OpenTelemetry metrics (`agent.*`, `gen_ai.client.*`) to DataRobot. Needs a workload or a use case: see [Where it goes](telemetry.md#where-it-goes) |
| `otel_traces_enabled` / `otel_traces_exporter` | `OTEL_TRACES_ENABLED` / `OTEL_TRACES_EXPORTER` | Off (`true` in the `.env` `dr start` writes and in `.datarobot.yaml`) / `otlp` | `true` exports GenAI spans (`invoke_agent`, `chat`, `execute_tool`; `backend/platform/tracing.py`). The exporter is a comma list: `otlp` sends to DataRobot (needs a workload or a use case), `console` prints locally, `none` exports nothing |
| `otel_logs_enabled` | `OTEL_LOGS_ENABLED` | Off (`true` in the `.env` `dr start` writes and in `.datarobot.yaml`) | `true` also exports the app's logs (INFO and up) as OTLP logs to DataRobot, to the same workload or use case. Logging to stdout stays |
| `use_case_id` | `DATAROBOT_USE_CASE_ID` | Unset | The use case a dev run (no `WORKLOAD_ID`) exports to, as entity `experiment_container-<id>`. `task start` (`infra:up:dev`) writes it to `.env` from the dev Pulumi stack. Ignored when `WORKLOAD_ID` is set |
| — | `DATAROBOT_DEFAULT_USE_CASE` | Unset | Read only by the `infra/` stack: an existing use case it reuses (a bad id fails `pulumi up`) instead of creating one. The backend never exports to it directly |
| `otel_capture_message_content` | `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` | Off | `true` also records prompts, completions and tool arguments and results on spans, and in dev (with `OTEL_TRACES_ENABLED`) turns on tensile capture |
| `otel_export_interval_ms` | `OTEL_EXPORT_INTERVAL_MS` | `10000` | Metric export interval |
| — | `TENSILE_OTEL_DISABLED` | Unset | Dev only: `1` turns off tensile capture even with content capture on. See [Build Studio and tensile](telemetry.md#build-studio-and-tensile) |
| — | `DEV_BUILD_STUDIO` | `true` | `false` stops `task dev` from starting Build Studio. See [Build Studio](../guides/development.md#build-studio) |
| — | `BUILD_STUDIO_PORT` | `8090` | Build Studio's port in `task dev` |

## Context window

What the model sees on each call is set in two places. Plugins decide what goes in: Mem0
recall, skills, tool results. The middleware order decides when it is assembled, and at what
cost. Most of it is deepagents' (0.7) defaults rather than settings:

| What | Default | Set by |
|---|---|---|
| Conversation summarization | With no model profile, which is the case for LLM Gateway model names: summarize at about 170,000 tokens and keep the last 6 messages. With a profile: at 85% of the input window, keeping 10%. Summarized history is saved to `/conversation_history/` in the agent's filesystem | deepagents' `SummarizationMiddleware`, on the main agent and every subagent |
| Large tool arguments | `write_file` and `edit_file` arguments in older messages are clipped before summarizing (after 20 messages, without a profile) | the same middleware |
| Context overflow | A provider's over-budget rejection triggers a summary and a retry | the same middleware |
| Large tool results | A result over 20,000 tokens is saved to the filesystem and replaced by a pointer | deepagents' `FilesystemMiddleware` |
| Response length | Model default | `llm_max_tokens` |
| Long-term memory | Off. On: `mem0.top_k` (5) hits and at most `mem0.max_chars` (2000) per turn, searched within `mem0.recall_timeout` | [Mem0 plugin](../../plugins/mem0/README.md#configuration) |
| Skills | Names and descriptions are listed up front, and a skill's body is read only when used | `skills/` in the agent profile ([Skills](../guides/customizing.md#skills)) |

The summarization threshold, the history it keeps and the fallback aren't settings today. To
change them, change the middleware in `build_parts` (`backend/graph.py`).

## Plugins

| Key | Env var | Default | Purpose |
|---|---|---|---|
| `plugins` | `PLUGINS` | Unset (none) | The plugins to turn on, a comma list, in order (order matters: see [Order](../guides/plugins.md#order)). All of them: `oauth,mcp,jdbc,git_repos,a2a,run_limits,mem0,guardrails`. An unknown or repeated name, a plugin whose extra isn't installed or whose `workflow.yaml` section is missing or invalid, or `guardrails` not listed last fails at startup. See [Write a plugin](../guides/plugins.md#plugins-in-this-template) |

Each plugin's README lists its settings:

| Plugin | Section | Env vars |
|---|---|---|
| [OAuth](../../plugins/oauth/README.md#configuration) | core `oauth` (`providers` required) | `OAUTH_*`, `GITHUB_API_URL`; for `infra/` only (`dr start` asks): `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GITHUB_CLIENT_ID`, `GITHUB_CLIENT_SECRET`, `BOX_CLIENT_ID`, `BOX_CLIENT_SECRET` |
| [MCP](../../plugins/mcp/README.md#configuration) | `mcp` | `MCP_*`, `GLOBAL_MCP_URL` |
| [JDBC](../../plugins/jdbc/README.md#configuration) | `jdbc` | `JDBC_*` |
| [Git repos](../../plugins/git_repos/README.md#configuration) | `git_repos` | `REPOS_*` |
| [A2A](../../plugins/a2a/README.md#configuration) | `a2a` | `A2A_*`, `AGENT_CARD_REGISTRY_*` |
| [Run limits](../../plugins/run_limits/README.md#configuration) | `run_limits` | `RUN_LIMITS_*` |
| [Mem0](../../plugins/mem0/README.md#configuration) | `mem0` | `MEM0_*` |
| [Guardrails](../../plugins/guardrails/README.md#configuration) | `guardrails` | `GUARDRAILS_*` (JSON) |
