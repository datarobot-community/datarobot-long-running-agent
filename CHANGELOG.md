# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased Changes

## 0.1.0

### Breaking
- `dr start` asks for the agent's name. The workload and Pulumi stacks take it (`<name>-dev`, `<name>-prod`), so two
  agents on one Pulumi account no longer overwrite each other. To keep an existing agent's data, set
  `INFRA_DEV_STACK=dev` and `INFRA_STACK=prod` in `.env` before the next deploy.
- The Pulumi project `agent-infra` is now `long-running-agent-infra`. Before any other task, in `infra/` run
  `pulumi stack rename <org>/long-running-agent-infra/prod --stack <org>/agent-infra/prod`, and the same for `dev`.
  `<org>` is your Pulumi organization (`organization` on a local backend). Rename `agent-infra:` keys in
  `Pulumi.<stack>.yaml` too.

### Added
- The chat renders math and mermaid diagrams.
- The sidebar and browser tab show the agent's name.

### Changed
- Deploy and teardown refresh an expired `dr login` token instead of failing.
- Deploy stops when a deployed agent's Pulumi stack is missing, instead of moving the agent to an empty memory space.
- Teardown also removes the empty Pulumi stack.
- `pulumi-datarobot` 0.14.7: the memory space is created on the Agent Runtime Grid.

### Fixed
- A rename made as a run ends is no longer overwritten.
- An approval you already answered no longer shows again.
- Teardown shows Pulumi's error when it can't reach Pulumi, instead of reporting nothing to delete.

## 0.0.3
- Licensed under Apache 2.0 (`LICENSE`).
- `task deploy` passes `AGENT_CARD_REGISTRY_PATH` from `.env` to the workload. On the Agent Runtime Grid,
  set `AGENT_CARD_REGISTRY_PATH=/discovery/agentCards/` so registry subagents find agent-discovery
  ([deployment guide](docs/guides/deployment.md#on-the-agent-runtime-grid)).
- OTel goes to `OTEL_EXPORTER_OTLP_ENDPOINT` when set (Workload API's OTel relay), so a workload on an
  Agent Runtime Grid exports its traces, metrics and logs. `DATAROBOT_OTEL_ENDPOINT` still wins.
- Without `DATAROBOT_API_TOKEN`, a workload calls DataRobot with its workload identity token: it gets it from
  the IdP with `private_key_jwt` and refreshes it. For an Agent Runtime Grid, which has no API keys.
- guardrails reports guard scores, enforced counts, blocks and violations as OTel metrics, one row per request.
- `task dev` starts Build Studio on Windows too: its launcher is now Python (`scripts/dev_build_studio.py`,
  run with `uv run`) instead of a bash script, and `task infra:up:dev` (alias `infra:deploy-dev`) no longer
  needs `grep`, so Task's built-in shell runs it on Windows. Same behaviour and messages.
- `dr start` sets up Google, GitHub and Box OAuth: it asks for each app's client ID and secret, Pulumi creates
  the DataRobot OAuth providers, and example tools list Drive files, GitHub repositories and Box files
  ([OAuth apps](docs/guides/oauth-apps.md)). With oauth on, the API contract also requires the OAuth providers API.
- Cancel and the busy check work from any replica: a second message on a busy thread gets 409, and a cancel stops
  the run at its next heartbeat (every 5 seconds), answering 202 from another replica. A cancel can name its run
  (`{"run_id": ...}`).
- Changed: a custom `ThreadStore` needs `request_cancel`; its `start_run` raises `RunBusy` while the thread has a live
  run, and its `heartbeat` returns whether the run should stop.
- Changed: with `oauth` in `PLUGINS`, `task start` and `task deploy` write `OAUTH_PROVIDERS`, overwriting a value set
  by hand. List other providers in `workflow.yaml`.
- Fixed: the OAuth callback page's Referer carried its code and state into the request-header log. The page now
  sends `Referrer-Policy: no-referrer`.
- Fixed: two OAuth connects to one provider at once (two users, or two popups) both failed. Each consent now keeps
  its own sign-in cookie.
- Fixed: `task dev`'s UI on :5173 showed no plugin parts, such as the Connections panel, and no skill slash
  commands. The Vite dev server now adds the app config.

- Changed: `task deploy` writes no ids into tracked files. `.datarobot.yaml` holds
  `$NAME` references (`useCaseId: $DATAROBOT_USE_CASE_ID`, `value: $MEMORY_SPACE_ID`) that `dr workload up` fills
  from the Pulumi stack's outputs, which `task deploy` puts in its environment; the generated infra outputs block is
  gone. A new stack output needs its own manifest entry ([Resources](docs/concepts/resources.md#passing-a-new-resource-to-the-app)).
  Needs dr 0.26.0 or later.

## 0.0.2

### Added

- **Enclaves (HA/DR).** Calls to services in the agent's own Enclave, starting with the Memory API, go to the
  Enclave's host instead of the Hub. Chat threads and Mem0 keep working while the Hub is unreachable.
- **API contract check.** `dr start` and every `pulumi up` (so `task deploy`) check that the target DataRobot has the
  APIs and feature flags the template needs, and name any that are missing. The list is `infra/contract.toml`;
  `task check:contract` runs the check alone. See [API contract](docs/reference/api-contract.md).
- **Public agent card.** With `a2a.public_card` on, `task deploy` declares the card's routes, so other agents can read
  it without a token. See [deployment](docs/guides/deployment.md#optional-a-public-agent-card).
- **Tracing.** Each run's `invoke_agent` span carries `datarobot.session_id` (the chat's thread id), so DataRobot
  groups a chat's traces into one session. The trace view counts tool calls per agent, and fills its Prompt and
  Completion columns when `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` is on. Adds the
  `datarobot-opentelemetry` dependency.
- **Tool progress.** A running tool shows its elapsed time and latest progress line (`core/progress.py`);
  `clone_repo` streams git's progress.
- **Plugin defaults.** mcp, jdbc and git_repos work without a `workflow.yaml` section: DataRobot Global MCP, a demo
  DuckDB source and two public `datarobot-oss` repos. `workflow.yaml` shows these defaults.
- **mem0.** Recalled memories show under the user message. New `threshold` and `rerank` settings keep unrelated
  memories out.
- **Migration skill.** migrate-from-agent-application moves a datarobot-agent-application LangGraph agent into
  `agent/`, with its modules, dependencies, settings and tests.
- `dr start` installs the plugins you pick, and installs Node through nvm when nvm is set up.

### Changed

- **Settings.** Settings live in `workflow.yaml` at the repo root, and an env var overrides any key. Secrets and
  `PLUGINS` are env only. `task config` shows each value and where it came from. See
  [workflow.yaml](docs/reference/workflow-yaml.md).
- **Named blocks are maps.** For example `mcp.servers.jira`. `OAUTH_PROVIDERS`, `MCP_SERVERS`, `A2A_AGENTS`,
  `A2A_SKILLS` and `JDBC_SOURCES` take JSON maps. `CREDENTIAL_*` is now `CREDENTIALS_*`, `RUN_LIMITS` is
  `RUN_LIMITS_<KEY>`, and guards sit inline under `guardrails`.
- **Image.** Wolfi with Python 3.14, was Debian with Python 3.12: about half the size, with no known CVEs at release.
  Local development needs Python 3.14; `uv` installs it.
- **Plugin dependencies.** The image and `task install` install only the libraries of the plugins in `PLUGINS`. After
  changing `PLUGINS`, run `task install` again; `task deploy` rebuilds the image.
- **Retries.** Outbound calls retry transient errors, or only connect errors where a repeat could do the work twice.
  Plugin and platform OAuth retries count in `agent.retries` as `component=http`. See
  [Resilience](docs/concepts/architecture.md#resilience).
- **Proxies.** Clients the app builds honour `HTTP(S)_PROXY` and `NO_PROXY`, except the LLM, Memory Service and mem0
  clients.
- **Stack outputs.** `pulumi up` writes its outputs into `.env` and `.datarobot.yaml` itself
  (`infra/stack_outputs.py`).
- git_repos clones shallow and skips files over `max_file_mb` (default 1). Public repos clone without a token.
- Node 24.15 or later, or 22.22.2 or later.
- `task smoke` is now `task e2e`.
- The guardrails plugin uses `datarobot-moderations` 11.5.3.

### Removed

- `CREDENTIAL_ENV`, `OAUTH_PROVIDER_NAMES`, `MCP_XAA_*`, `MCP_FORWARD_*` and `MODERATION_*`.
- `task infra:env`: `task deploy` writes the manifest.

### Fixed

- In an Enclave that routes workloads itself (HA/DR), the agent card named the Hub route, which returns 404 there, so
  other agents couldn't call this one. The card, OAuth callbacks and the UI base now use the Enclave's host and
  prefix.
- Resuming a subagent no longer reruns its finished tools. A checkpoint save that fails mid-run no longer loses the
  thread's earlier messages (langgraph 1.2.25).
- A custom `graph.py`'s recursion limit applies again; the AG-UI adapter no longer replaces it.

## 0.0.1

- First public release: long-running agents on LangChain Deep Agents, with plugins, the DataRobot Memory Service and
  one-command deploy to DataRobot.
