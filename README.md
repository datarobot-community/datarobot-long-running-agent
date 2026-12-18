# LangGraph deep agent on DataRobot

A template for building your own agent on DataRobot. It runs a
[LangGraph deep agent](https://github.com/langchain-ai/deepagents) behind a FastAPI backend, with
an [assistant-ui](https://www.assistant-ui.com/) chat frontend, deployed as one DataRobot
workload. Chat history and checkpoints are stored in the DataRobot Memory Service, so a run that
pauses for your approval survives restarts and redeploys. [Optional plugins](docs/guides/plugins.md) add
OAuth, MCP tools, SQL, A2A, long-term memory and guardrails.

## Quickstart

You need the [`dr` CLI](https://docs.datarobot.com/en/docs/agentic-ai/cli/index.html) 0.26.0 or
later (it links the workload to its use case); `dr start` checks its `xp` and `opencode` plugins, uv,
Node.js, npm, Task and Pulumi. Set up and run the agent locally:

```bash
dr auth login           # once: dr fills DATAROBOT_ENDPOINT and DATAROBOT_API_TOKEN from it
dr start                # checks prerequisites, asks the questions, writes .env, installs, creates the use case and memory space
task dev                # backend on :8765, frontend dev server on :5173, Build Studio on :8090
```

To deploy, rename `my-agent` in `.datarobot.yaml`, then:

```bash
task deploy:plan        # what would change
task deploy             # pulumi up (use case, memory space), then dr workload up
```

See [Development](docs/guides/development.md) and [Deployment](docs/guides/deployment.md).

## Make it yours

Start in `agent/`. Your agent lives in a few files there:

| To change | Edit |
|---|---|
| The system prompt | `agent/prompt.md` |
| Tools and their approval policies | `agent/tools/<name>.py` |
| Skills | `agent/skills/<name>/SKILL.md` |
| Subagents | `agent/subagents/<name>.py` |
| Which plugins are on | The `PLUGINS` env var (see [Write a plugin](docs/guides/plugins.md)) |
| The chat UI | `frontend/src/App.tsx` |
| Settings | `workflow.yaml`, with env over it: `.env` locally, `.datarobot.yaml` deployed ([Configuration](docs/reference/configuration.md)) |

The agent calls the DataRobot LLM Gateway by default. To use your own LLM instead (a custom
model or NIM served by a DataRobot workload), answer "A DataRobot workload" in `dr start`, or set
`LLM_WORKLOAD_ID` to the workload's ID and `LLM_MODEL` to the model name it expects. The workload
must serve OpenAI chat completions under `/v1`, as a NIM does. `LLM_BASE_URL` overrides the URL
for a workload the default one can't reach. See [Configuration](docs/reference/configuration.md).

A new tool, skill or subagent is one new file. `examples/travel/` is a worked example in the same
layout (`AGENT_PROFILE=travel`). See [Customize the agent](docs/guides/customizing.md).

## What's where

```text
agent/           your agent: prompt.md, tools/, skills/, subagents/, graph.py
examples/        example agents in the same layout
plugins/<name>/  optional features, one folder each; PLUGINS picks them
frontend/        the chat UI
backend/         the host that runs the agent: HTTP app, runner, storage. Rarely edit
core/            contracts the backend and plugins share. Rarely edit
docs/            how it works, start at docs/README.md
tests/           backend/, plugins/ and e2e/ (against a running backend)
evaluations/     batch evaluations against the agent
infra/           Pulumi: the use case and memory space
.datarobot.yaml  the workload manifest
.env             local settings (dr start writes it)
```

## Docs

[docs/README.md](docs/README.md) says which page to read for what. The usual next steps:

- [Customize the agent](docs/guides/customizing.md)
- [Architecture](docs/concepts/architecture.md): how a request flows and where state lives
- [Long-running agents](docs/concepts/long-running.md)
- [Configuration](docs/reference/configuration.md): every setting

Elsewhere: [Evaluations](evaluations/README.md), [infra/](infra/README.md), the
[DataRobot agentic AI docs](https://docs.datarobot.com/en/docs/agentic-ai/index.html) and the
[DataRobot agent skills](https://github.com/datarobot-oss/datarobot-agent-skills) for platform
tasks such as deploying, choosing an LLM and monitoring.

## License

The code in this repository is licensed under [Apache 2.0](LICENSE). Its dependencies keep their own
licenses: the `datarobot`, `datarobot-moderations` and `tensile` packages are under the DataRobot Tool and
Utility Agreement. Code copied from other projects is listed in [NOTICE](NOTICE).
