# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased Changes

## 0.0.2

- In an Enclave, calls to Enclave-local services (the Memory API first) go to the Enclave's own host, not the
  Hub, so chat threads and Mem0 keep working while the Hub is unreachable.
- With `a2a.public_card` on, `task deploy` declares the agent card's routes, so a deployed agent's public card is
  reachable without a token (`docs/guides/deployment.md#optional-a-public-agent-card`).
- `dr start` (`task start`) and every `pulumi up` of the stack (so `task deploy`) check that the target DataRobot
  has the APIs and feature flags the template needs, listed in `infra/contract.toml`, and name any that are missing
  ([API contract](docs/reference/api-contract.md)). `task check:contract` runs the check alone.
- Traces carry `datarobot.session_id` (the chat's thread id) on each run's `invoke_agent` span, so DataRobot
  groups every trace of one chat into a session. Adds the `datarobot-opentelemetry` dependency.
- DataRobot's trace view counts tool calls per agent. Its Prompt and Completion columns fill when
  `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` is on.
- Changed: outbound calls retry transient errors, or only connect errors where a repeat could do the work twice
  ([Resilience](docs/concepts/architecture.md#resilience)); plugin and platform OAuth retries count in
  `agent.retries` as `component=http`. Clients the app builds honour `HTTP(S)_PROXY` and `NO_PROXY`, except
  the LLM, Memory Service and mem0 memory clients.
- The migrate-from-agent-application skill adds a datarobot-agent-application LangGraph agent to `agent/`, next to
  the template's prompt, tools and skill, with its modules, dependencies, settings and tests.
- mcp, jdbc and git_repos work with no `workflow.yaml` section: DataRobot Global MCP, a demo DuckDB
  source, and two public `datarobot-oss` repos. `workflow.yaml` shows these defaults.
- git_repos clones shallow and never fetches files over `max_file_mb` (default 1). A public repo clones
  without a token.
- A running tool shows its elapsed time and its latest progress line (`core/progress.py`); `clone_repo`
  streams git's progress.
- mem0: recalled memories show under the user message. New `threshold` and `rerank` settings keep
  unrelated memories out.
- `dr start` installs the plugins picked in its questions.
- Node 24.15 or later (or 22.22.2+); `dr start` installs it through nvm when nvm is set up.
- Renamed: `task smoke` is `task e2e`.
- Updated the guardrails plugin to `datarobot-moderations` 11.5.3.
- The image is Wolfi with Python 3.14 (was Debian with Python 3.12): about half the size, with no known CVEs
  at release. Local development needs Python 3.14; `uv` installs it.
- The image and `task install` install only the libraries of the plugins in `PLUGINS`. After changing
  `PLUGINS`, run `task install` again; `task deploy` rebuilds the image.
- Changed: settings come from `workflow.yaml` at the repo root, and env overrides any key
  (`docs/reference/workflow-yaml.md`). Secrets and `PLUGINS` are env only. `task config` shows each
  value and its source.
- Changed: named blocks are maps by name (`mcp.servers.jira`). `OAUTH_PROVIDERS`, `MCP_SERVERS`,
  `A2A_AGENTS`, `A2A_SKILLS` and `JDBC_SOURCES` take JSON maps. `CREDENTIAL_*` is `CREDENTIALS_*`,
  `RUN_LIMITS` is `RUN_LIMITS_<KEY>`, and guards are inline under `guardrails`. Removed:
  `CREDENTIAL_ENV`, `OAUTH_PROVIDER_NAMES`, `MCP_XAA_*`, `MCP_FORWARD_*`, `MODERATION_*`.
- Fixed: in an Enclave that routes workloads itself (HADR), the agent card named the Hub route, which returns 404
  there, so other agents couldn't call this one. The card, OAuth callbacks and the UI base now use the Enclave's host
  and prefix.
- Fixed: resuming a subagent no longer runs its finished tools again, and a checkpoint save that fails mid-run no
  longer loses the thread's earlier messages (langgraph 1.2.25).
- `pulumi up` writes the stack outputs into `.env` and `.datarobot.yaml` itself
  (`infra/stack_outputs.py`). `task infra:env` is gone: `task deploy` writes the manifest.
- Fixed: the AG-UI adapter's recursion limit replaced the one a custom `graph.py` binds; the graph's own config now
  applies.

## 0.0.1

- First public release: long-running agents on LangChain Deep Agents, with plugins, the DataRobot Memory Service and
  one-command deploy to DataRobot.
