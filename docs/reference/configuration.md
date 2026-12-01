# Configuration

The backend reads its settings from environment variables. Locally, `task dev` and `task smoke`
load them from `.env`, which `dr start` writes. Deployed, they come from `environmentVars` in
`.datarobot.yaml` (see [Deployment](../guides/deployment.md)).

## Core

These settings apply to every deployment.

| Env var | Default | Purpose |
|---|---|---|
| `DATAROBOT_ENDPOINT` / `DATAROBOT_API_TOKEN` | Required | DataRobot API base URL (the `/api/v2` form) and API token. On a workload, the `api-key` env source injects them |
| `LLM_MODEL` | `anthropic/claude-haiku-4-5-20251001` | [LLM Gateway](https://docs.datarobot.com/en/docs/agentic-ai/genai-code/dr-llm-gateway.html) model, or with `LLM_WORKLOAD_ID` or `LLM_BASE_URL`, the model name that server expects (sent as it is) |
| `LLM_WORKLOAD_ID` | Unset | Call the LLM served by this DataRobot workload (a custom model or NIM) at `{DATAROBOT_ENDPOINT}/endpoints/workloads/<id>/v1` instead of the LLM Gateway. Not `WORKLOAD_ID`, the agent's own workload |
| `LLM_BASE_URL` | Unset | Any OpenAI-compatible base URL, for a workload the URL above can't reach (such as one behind a per-enclave host). Wins over `LLM_WORKLOAD_ID`. Called with `DATAROBOT_API_TOKEN` |
| `LLM_MAX_TOKENS` | Unset | Cap on tokens per model response (`0` or unset: the model's default) |
| `AGENT_PROFILE` | `default` | `default` (the assistant in `agent/`), `travel` (the example in `examples/travel/`), or a package path in the same layout (`examples.support`) |
| `AGENT_SUBAGENT_VISIBILITY` | `attributed` | How subagent work reaches the client: `attributed` (subagent events, shown as a nested block), `inline` (as the main agent's own work), or `hidden` (only the `task` call and its result) |
| `DEFAULT_USER` | `anonymous` | User scope when no identity header is present (local runs) |
| `STATIC_DIR` | `static` | Directory of the built frontend the backend serves |
| `SLASH_BUILTINS` | `all` | The chat UI's built-in slash commands: `all`, `none`, or a comma list of the ones to keep, such as `new,help` (see [Slash commands](../guides/customizing.md#slash-commands)) |
| `LOG_LEVEL` | `INFO` | Python log level |
| `RUN_VERSION_MISMATCH` | `flag` | A run that resumes a thread paused under another agent version: `flag` logs it and marks the run record, `refuse` ends the run with `RUN_ERROR`. Any other value fails at startup. See [Run record](../concepts/agent-version.md) |

## Memory Service

These settings choose the memory space and tune how it is used.

| Env var | Default | Purpose |
|---|---|---|
| `MEMORY_SPACE_ID` | Required | The app's memory space. Pulumi creates it: `task start` writes the dev stack's to `.env`, `task deploy` the deployed stack's to `.datarobot.yaml` ([Resources](../concepts/resources.md)). Unset, the app fails at start-up |
| `STORAGE` | `memory` | The [storage](../concepts/storage.md) implementation. `memory` (the Memory Service) is the only value; any other fails at startup |
| `CACHED_THREADS` | `256` | Threads whose checkpoint log stays replayed in process memory |
| `MEMORY_CALL_COUNTS` | Off | `true` counts Memory Service calls per endpoint (`GET /api/debug/memory-calls`). The route is unauthenticated, so never set it on a workload |

## Resilience

These settings control timeouts and retries for LLM Gateway and Memory Service calls.

| Env var | Default | Purpose |
|---|---|---|
| `LLM_TIMEOUT` | `60` | Seconds to connect to the LLM Gateway and send a request |
| `LLM_STREAM_TIMEOUT` | `300` | Seconds to wait for the model: between streamed chunks, or for a response that isn't streamed. A long tool argument arrives in one piece, so this is how long the model may spend writing one |
| `LLM_MAX_RETRIES` | `2` | OpenAI SDK retries of 408, 409, 429, 5xx and connection errors, with backoff and `Retry-After` |
| `LLM_TTFT_TIMEOUT` / `LLM_TTFT_RETRIES` | `20` / `1` | Restart a streaming call with no first token within this many seconds (`0` turns it off), this many times |
| `MEMORY_RETRIES` | `3` | Memory Service retries of connect and read errors and 429, 502, 503 and 504 responses |
| `MEMORY_BACKOFF_BASE` / `MEMORY_BACKOFF_MAX` | `0.2` / `2` | Full-jitter exponential backoff between those retries, in seconds |
| `MEMORY_RETRY_AFTER_MAX` / `MEMORY_RETRY_BUDGET` | `10` / `10` | Cap on a 429's `Retry-After`, in seconds; no retry starts after this many seconds |

[Architecture](../concepts/architecture.md#resilience) describes how these work together.

## Credentials

See [Credentials](../guides/credentials.md).

| Env var | Default | Purpose |
|---|---|---|
| `CREDENTIAL_RESOLVERS` | `env,headers,stored,platform_oauth,signin` | Resolver order. Plugin resolvers not listed go last |
| `CREDENTIAL_CACHE_SECONDS` | `60` | How long a token is reused in memory after it was obtained (an exchanged XAA token, within its run); `0` never reuses one. See [Token lifetime](../guides/credentials.md#token-lifetime) |
| `SESSION_SECRET_KEY` | Empty | At least 32 bytes. Encrypts the request tokens kept with a thread (`stored`, off when empty) and signs the MCP auth context. `dr dotenv setup` generates it; `task deploy` stores it as a DataRobot credential |
| `SESSION_SECRET_KEY_PREVIOUS` | Empty | The key before a rotation: still decrypts stored tokens |
| `XAA_TRUSTED_ISSUER`, `XAA_EXCHANGE_AUDIENCE`, `XAA_TOKEN_URL`, `XAA_TOKEN_AUDIENCE`, `XAA_SCOPES`, `XAA_TOKEN_ENDPOINT_AUTH_METHOD` | Empty (off) | This agent's [XAA](../concepts/xaa.md#settings) settings: what its card publishes and callers' tokens are checked against. `XAA_TRUSTED_ISSUER` is also the only issuer outbound XAA sends a user's token to |
| `XAA_CLAIM_VALIDATION` | Off | `true` rejects a request whose IdP token isn't for `XAA_TOKEN_AUDIENCE`, on every API |
| `IDP_AGENT_ID`, `IDP_AGENT_PRIVATE_KEY_JWK`, `XAA_TOKEN_EXCHANGE_IMPL` | Empty, `okta_sdk` | The agent's Okta key and the exchange implementation, for outbound XAA |
| `CREDENTIAL_ENV` | Empty | Env var overrides for the `env` resolver, such as `github=GH_TOKEN,warehouse.user=WH_USER` |
| `CREDENTIAL_HEADER_PROVIDERS` | Empty | Providers read from `x-datarobot-<provider>-access-token` headers |
| `EXTERNAL_TOKEN_PROVIDER` | `external` | Provider name for `X-DataRobot-External-Access-Token` |
| `OAUTH_PROVIDERS` | Empty (off) | DataRobot OAuth providers for `platform_oauth`, such as `github=<provider id>` |
| `STRICT_IDENTITY` | `false` | `true`: no shared or app token stands in for a user's credential, and requests without `x-datarobot-user-id` but with an email or login header are refused. See [Strict identity](../guides/credentials.md#strict-identity) |
| `OAUTH_ENDPOINT` | `DATAROBOT_ENDPOINT` | Where `platform_oauth` calls `/externalOAuth/`. It is sent `DATAROBOT_API_TOKEN` as a Bearer token, so point it only at hosts you trust |

## Telemetry

[Telemetry](telemetry.md) lists the metrics and span attributes. See also DataRobot's
[tracing docs](https://docs.datarobot.com/en/docs/agentic-ai/agentic-eval/agentic-tracing.html).

| Env var | Default | Purpose |
|---|---|---|
| `OTEL_METRICS_ENABLED` | Off (`true` in the `.env` `dr start` writes and in `.datarobot.yaml`) | `true` exports OpenTelemetry metrics (`agent.*`, `gen_ai.client.*`) to DataRobot. Needs a workload or a use case: see [Where it goes](telemetry.md#where-it-goes) |
| `OTEL_TRACES_ENABLED` / `OTEL_TRACES_EXPORTER` | Off (`true` in the `.env` `dr start` writes and in `.datarobot.yaml`) / `otlp` | `true` exports GenAI spans (`invoke_agent`, `chat`, `execute_tool`; `backend/platform/tracing.py`). The exporter is a comma list: `otlp` sends to DataRobot (needs a workload or a use case), `console` prints locally, `none` exports nothing |
| `OTEL_LOGS_ENABLED` | Off (`true` in the `.env` `dr start` writes and in `.datarobot.yaml`) | `true` also exports the app's logs (INFO and up) as OTLP logs to DataRobot, to the same workload or use case. Logging to stdout stays |
| `DATAROBOT_USE_CASE_ID` | Unset | The use case a dev run (no `WORKLOAD_ID`) exports to, as entity `experiment_container-<id>`. `task start` (`infra:up:dev`) writes it to `.env` from the dev Pulumi stack. Ignored when `WORKLOAD_ID` is set |
| `DATAROBOT_DEFAULT_USE_CASE` | Unset | Read only by the `infra/` stack: an existing use case it reuses (a bad id fails `pulumi up`) instead of creating one. The backend never exports to it directly |
| `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` | Off | `true` also records prompts, completions and tool arguments and results on spans, and in dev (with `OTEL_TRACES_ENABLED`) turns on tensile capture |
| `OTEL_EXPORT_INTERVAL_MS` | `10000` | Metric export interval |
| `TENSILE_OTEL_DISABLED` | Unset | Dev only: `1` turns off tensile capture even with content capture on. See [Build Studio and tensile](telemetry.md#build-studio-and-tensile) |
| `DEV_BUILD_STUDIO` | `true` | `false` stops `task dev` from starting Build Studio. See [Build Studio](../guides/development.md#build-studio) |
| `BUILD_STUDIO_PORT` | `8090` | Build Studio's port in `task dev` |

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
| Response length | Model default | `LLM_MAX_TOKENS` |
| Long-term memory | Off. On: `MEM0_TOP_K` (5) hits and at most `MEM0_MAX_CHARS` (2000) per turn, searched within `MEM0_RECALL_TIMEOUT` | [Mem0 plugin](../../plugins/mem0/README.md#configuration) |
| Skills | Names and descriptions are listed up front, and a skill's body is read only when used | `skills/` in the agent profile ([Skills](../guides/customizing.md#skills)) |

The summarization threshold, the history it keeps and the fallback aren't settings today. To
change them, change the middleware in `build_parts` (`backend/graph.py`).

## Plugins

| Env var | Default | Purpose |
|---|---|---|
| `PLUGINS` | Unset (none) | The plugins to turn on, a comma list, in order (order matters: see [Order](../guides/plugins.md#order)). All of them: `oauth,mcp,jdbc,git_repos,a2a,run_limits,mem0,guardrails`. An unknown or repeated name, a plugin whose extra isn't installed or that lacks a setting it needs, or `guardrails` not listed last fails at startup. See [Write a plugin](../guides/plugins.md#plugins-in-this-template) |

Each plugin's README lists its settings:

- [OAuth](../../plugins/oauth/README.md#configuration): `OAUTH_REDIRECT_URI`, `OAUTH_PROVIDER_NAMES`, `OAUTH_EXAMPLE_TOOLS`, `GITHUB_API_URL`
- [Global MCP](../../plugins/mcp/README.md#configuration): `MCP_SERVERS`, `MCP_FORWARD_PROVIDERS`, `MCP_TIMEOUT`, `MCP_XAA_*`
- [JDBC](../../plugins/jdbc/README.md#configuration): `JDBC_SOURCES`, `JDBC_RESULT_MAX_BYTES`
- [Git repos](../../plugins/git_repos/README.md#configuration): `REPOS_*`
- [A2A](../../plugins/a2a/README.md#configuration): `A2A_*`, and `AGENT_CARD_REGISTRY_*` ([Registry](../../plugins/a2a/README.md#registry))
- [Run limits](../../plugins/run_limits/README.md#configuration): `RUN_LIMITS`
- [Mem0](../../plugins/mem0/README.md#configuration): `MEM0_*`
- [Guardrails](../../plugins/guardrails/README.md#configuration): `MODERATION_CONFIG`, `MODERATION_TOOL_CONFIG`
