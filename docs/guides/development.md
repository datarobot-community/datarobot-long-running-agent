# Development

You need [uv](https://docs.astral.sh/uv/), Node.js, [Task](https://taskfile.dev) and a DataRobot
API token. Run `task --list` from the repo root to see every task.

## Run locally

Write `.env`, install dependencies and start the app:

```bash
dr start                # or: task start
task dev                # backend on :8765 with reload, the Vite dev server on :5173, Build Studio on :8090
```

`dr start` checks the tools in `.datarobot/cli/versions.yaml`, then runs `task start`, which runs
`dr dotenv setup --if-needed`, `dr dotenv update` (a fresh token from your `dr` login, so an
expired one in `.env` is replaced), `infra/stack.py start` (names a new agent), `task check:contract` (the target DataRobot has the APIs and
flags the template needs: [API contract](../reference/api-contract.md)), `task install` and
`task infra:up:dev`, which has Pulumi
create the dev use case and memory space and writes their ids to `.env`
([Resources](../concepts/resources.md)). `dr dotenv setup` asks the questions in
`.datarobot/cli/*.yml` (agent name, LLM model, Mem0, OAuth apps, the Pulumi passphrase) and takes
`DATAROBOT_ENDPOINT` and `DATAROBOT_API_TOKEN` from your `dr auth login`. `task start` opens it on
every run. For a scripted setup, export `AGENT_NAME` and run `dr dotenv setup --yes` first: it takes the defaults.

`task dev` and `task e2e` load `.env`. The backend doesn't read `.env` itself, so to run the
commands below by hand, export it first:

```bash
set -a; . ./.env; set +a
```

### Build Studio

`task dev` also starts [Build Studio](https://github.com/datarobot-oss/cli) (`dr build-studio`,
the `dr xp` dashboard) on `http://localhost:8090`, pointed at the dev use case
(`DATAROBOT_USE_CASE_ID`, which `task start` writes; see [Where it goes](../reference/telemetry.md#where-it-goes)).
It shows the agent's traces and logs from that use case, and an **Analyze trace** button on
traces that tensile captured (see [Build Studio and tensile](../reference/telemetry.md#build-studio-and-tensile)).
`dr start` writes `OTEL_METRICS_ENABLED`, `OTEL_TRACES_ENABLED` and `OTEL_LOGS_ENABLED` as `true` to `.env`, so traces and logs show up; set one to `false` to turn it off.

- It needs `dr` 0.19.0 or later (`build-studio` is behind a feature flag before that). It
  runs on the `xp` and `opencode` `dr` plugins, which `dr start` checks; the first run installs
  them if they are missing.
- It never updates a plugin you already have, since nothing can answer the update prompt in
  `task dev`. **Analyze trace** needs `xp` 2.5.0 or later: with an older one, `task dev` prints a
  warning; run `dr plugin update xp` and restart it.
- Without `DATAROBOT_USE_CASE_ID` it starts on its entity picker.
- If it can't start (an older `dr`, the port in use, not logged in), `task dev` says why and
  carries on with the backend and the frontend.
- `DEV_BUILD_STUDIO=false` in `.env` turns it off; `BUILD_STUDIO_PORT` moves it.

Local runs use the dev stack's memory space, never the deployment's, so local threads stay out
of the deployed app.

### By hand

To run each part yourself:

The Python project is at the repo root. `uv sync` installs `backend`, your agent (`agent/`)
and the examples (`examples/`) as one editable project, so `uv run` works from the root or any
subdirectory, with no `PYTHONPATH`:

```bash
# Backend, with the libraries of the plugins in PLUGINS
task install:backend
uv run uvicorn backend.main:app --port 8765

# Frontend dev server (proxies /api to :8765)
cd frontend && npm install && npm run dev

# Or build the frontend and let the backend serve it
cd frontend && npm run build
STATIC_DIR=frontend/dist uv run uvicorn backend.main:app --port 8765
```

## Test and lint

Run tests and linters from the repo root.

| Command | What it runs |
|---|---|
| `task test` | Backend pytest, infra script tests, frontend unit tests (`node --test`) and the production build |
| `task test:backend -- -k oauth` | Backend tests, with pytest arguments after `--` (`-- --cov` for a coverage report) |
| `task lint` | ruff check (with import sorting) and format check (config in `pyproject.toml`), and oxlint |
| `task format` | Sort imports and format the Python code with ruff (the version `task lint` checks with) |

CI runs `task lint` on each PR (`.github/workflows/lint.yml`).

The backend tests run offline, against fakes of the LLM Gateway and Memory Service in
`tests/fakes/`. They mirror the code: `tests/backend/platform/`, `tests/backend/server/`, and
`tests/plugins/<name>/` for each plugin.

## E2E

`task e2e` runs `tests/e2e`: pytest cases over HTTP with a real model. `test_agent.py` runs against a running
backend: chat, pause on approval, approve, check the saved history, delegate to a subagent, delete
a thread, answer over chat completions (plain and streamed), find a run's trace in DataRobot, and
on a deployed backend, the page with its app config.
`test_credentials.py` starts its own server and checks credential pauses. `test_plugin_oauth.py`
runs its own app on the mock OAuth service: connecting GitHub resumes the turn. `test_restart.py`, with
a local `E2E_URL` only, starts its own backend, kills it at an approval and approves on a new one,
which resumes the run from the Memory Service. `test_plugin_guardrails.py`, with `E2E_GUARDRAILS=1`
and guardrails in the backend's `PLUGINS`, checks the guard reply and the moderation metrics. `test_plugin_mcp.py`, with `E2E_MCP=1` and mcp in
`PLUGINS`, has the agent call a Global MCP tool. `test_plugin_jdbc.py`, with `E2E_JDBC=1` and jdbc in
`PLUGINS`, has it query the demo source. `test_plugin_git_repos.py`, with `E2E_GIT_REPOS=1` and git_repos in
`PLUGINS`, has it clone a large public repo with no token, read a file and report progress. `test_plugin_mem0.py`, with `E2E_MEM0=1` and mem0 in `PLUGINS`,
has it recall in a new thread a fact told in another. `test_plugin_a2a.py`, with `E2E_A2A=1` and a2a in
`PLUGINS`, fetches the agent card and sends `message/send` to the URL it advertises.
`task test` collects none of them, and the HTTP cases skip when `E2E_URL` is unset.

```bash
task e2e                                    # against http://localhost:8765
task e2e -- -k approval                     # any pytest args
E2E_PAUSE=1 task e2e -- -k approval         # restart the backend at the approval, then press Enter
E2E_A2A=1 task e2e                          # the backend serves A2A; the A2A case skips without it
E2E_TRACES=1 task e2e                       # the backend runs with OTEL_TRACES_ENABLED=true; the trace case skips without it
E2E_PLANNER=<subagent> task e2e -- -k planner_delegation  # a migrated agent's subagent, asked by name
task e2e URL=https://...
```

Machine callers through the DataRobot edge use an API key: `E2E_TOKEN`, or `DATAROBOT_API_TOKEN`
from `.env` when it is unset.

## Plugin checks

Each plugin README has a local check, usually a smoke test in `tests/plugins/<name>/smoke.py` and, for OAuth
and Global MCP, a mock server:

| Script | Plugin |
|---|---|
| `tests/plugins/oauth/smoke.py` with `tests/plugins/oauth/mock_server.py` | [OAuth](../../plugins/oauth/README.md#local-check) |
| `tests/plugins/mcp/smoke.py` with `tests/plugins/mcp/mock_server.py` | [Global MCP](../../plugins/mcp/README.md#local-check) |
| `tests/plugins/jdbc/smoke.py` | [JDBC](../../plugins/jdbc/README.md#local-check) |
| `tests/plugins/a2a/smoke.py` | [A2A](../../plugins/a2a/README.md#local-check) |
| `tests/plugins/guardrails/smoke.py` | [Guardrails](../../plugins/guardrails/README.md#local-check) |
| `tests/plugins/mem0/smoke.py` | [Mem0](../../plugins/mem0/README.md#local-check) |

## Evaluations

[`evaluations/`](../../evaluations/README.md) runs batch evaluations against the agent's
OpenAI-compatible endpoint.
