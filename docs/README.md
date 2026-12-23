# Docs

Start with the page for what you want to do. Each page stands alone.

| I want to | Read |
|---|---|
| Run it locally | [Development](guides/development.md) |
| Change the prompt, tools, skills, subagents or the graph | [Customize the agent](guides/customizing.md) |
| Switch a feature on, or write one | [Write a plugin](guides/plugins.md), then the plugin's README in `plugins/<name>/` |
| Deploy it | [Deployment](guides/deployment.md) |
| Understand how a request flows and where state lives | [Architecture](concepts/architecture.md) |
| Run agents for hours or days | [Long-running agents](concepts/long-running.md) |
| Call other agents or MCP servers as the user (Okta XAA) | [Cross-application access](concepts/xaa.md) |
| Know what keeps working while the DataRobot Hub is down | [Hub outage](concepts/hub-outage.md) |
| Replace the Memory Service with my own storage | [Storage](concepts/storage.md) |
| Know which DataRobot resources exist and who creates them | [Resources](concepts/resources.md) |

New here? Read in this order: the root [README](../README.md), [Development](guides/development.md),
[Customize the agent](guides/customizing.md), [Architecture](concepts/architecture.md).

## All pages

```text
docs/
  guides/     doing things: run, customize, extend, deploy
  concepts/   how it works
  reference/  settings, metrics, endpoints, limits
```

**Guides**

- [Development](guides/development.md): local run, tests, lint, E2E.
- [Customize the agent](guides/customizing.md): everything in `agent/`.
- [Write a plugin](guides/plugins.md): the hooks, the rules, the plugins that ship.
- [Credentials](guides/credentials.md): how a tool gets a per-user token.
- [OAuth apps](guides/oauth-apps.md): register the Google, GitHub and Box apps `dr start` asks for.
- [Deployment](guides/deployment.md): the workload manifest, `dr workload up`, rollouts.

**Concepts**

- [Architecture](concepts/architecture.md): request path, layers, where state lives.
- [Resources](concepts/resources.md): what Pulumi creates, what `dr workload` creates, how ids reach the app.
- [Storage](concepts/storage.md): the three storage interfaces.
- [Checkpoints](concepts/checkpoints.md): how the agent's state is saved.
- [Run record](concepts/runs.md): a run's status and how to read it.
- [Live runs](concepts/live-runs.md): streaming from any replica, the event log, shutdown.
- [Approvals](concepts/approvals.md): pausing a run for a person.
- [Subagents](concepts/subagents.md): how their work is streamed and stored.
- [Agent version](concepts/agent-version.md): resuming under a changed agent.
- [Long-running agents](concepts/long-running.md): what is covered, what is left to the platform.
- [Replay safety](concepts/replay-safety.md): tool calls that may run twice.
- [Cross-application access](concepts/xaa.md): calling agents and MCP servers as the user (XAA).
- [Workload identity](concepts/workload-identity.md): calling DataRobot as the workload, without an API key.
- [Hub outage](concepts/hub-outage.md): what works and what waits while the Hub is down, in an Enclave.

**Reference**

- [Configuration](reference/configuration.md): every setting.
- [workflow.yaml](reference/workflow-yaml.md): the file, how env overrides it, and how it maps from NAT.
- [Telemetry](reference/telemetry.md): metrics, traces, logs.
- [Chat completions](reference/chat-completions.md): the OpenAI-compatible endpoint.
- [DataRobot API contract](reference/api-contract.md): the DataRobot APIs and flags the template needs, and how `dr start` checks them.
- [Limitations](reference/limitations.md).
