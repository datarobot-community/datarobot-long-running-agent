# AGENTS.md

A LangGraph deep agent (FastAPI backend in `backend/`, React frontend in `frontend/`) deployed as
one DataRobot workload. [README.md](README.md) and [docs/](docs/) explain how it works.

## Layout

Edit here:

- `agent/`: the agent's prompt (`prompt.md`), `tools/`, `skills/`, `subagents/` and `graph.py` (`graph_factory(parts)`, the compiled graph)
- `examples/<name>/`: example profiles in the same layout (`AGENT_PROFILE=travel`)
- `plugins/<name>/`: one plugin each
- `frontend/src/App.tsx`, `frontend/src/plugins.ts`, `frontend/src/plugins/<name>/`
- `workflow.yaml` (the agent's settings), `.env` (local env: secrets and overrides), `.datarobot.yaml` (the workload manifest)

Rarely edit:

- `core/`: the contracts plugins and the backend share (hook specs, `PluginContext`, storage interfaces, credential vocabulary, `Caller`, `GraphParts`, what `graph_factory(parts)` gets, the XAA token exchange the a2a and mcp plugins share, and the outbound HTTP helpers: proxy routes and retry delays). Imports nothing of ours

- the rest of `backend/`: `platform/` (DataRobot integration: Memory Service, identity, credentials, telemetry), `server/` (the HTTP app, transports and run loop), `graph.py` and `loader.py`. [Architecture](docs/concepts/architecture.md#backend-layout) has the layer rules
- `frontend/src/components/ui/`, `frontend/src/components/block/`, `frontend/src/theme/` (vendored dr-ui)
- `frontend/src/components/assistant-ui/`

## Commands

Run from the repo root:

- `task start`: write `.env` with `dr dotenv setup`, check the DataRobot API contract (`infra/contract.toml`), install, and have Pulumi create the dev use case and memory space (`dr start` runs it)
- `task install`: install backend and frontend dependencies
- `task dev`: run the backend (:8765), the frontend dev server (:5173) and Build Studio (:8090, `DEV_BUILD_STUDIO=false` turns it off)
- `task test`: backend pytest, infra script tests, frontend unit tests and build (`task test:backend -- -k <expr>` for a subset)
- `task lint`: ruff check (with import sorting) and format check, and oxlint (`task format` sorts imports and fixes the formatting)
- CI runs `task lint` (`.github/workflows/lint.yml`)
- `task e2e`: end-to-end check against a running backend
- `task deploy:plan`: what `dr workload up` would change
- `task deploy`: `pulumi up` the deployed stack (use case, memory space), write its ids into `.datarobot.yaml`, then `dr workload up`. Pulumi owns what the agent depends on, `dr workload` owns the agent, the app creates nothing: `docs/concepts/resources.md`
- `task teardown`: `dr workload delete --purge`, then `task infra:down:prod`. `infra:` tasks are Pulumi only
- `task infra:down:dev`, `task infra:down:prod`, `task infra:down` (both): delete a stack's use case and memory spaces, with their data. `infra:up:dev`, `infra:up:prod` and `infra:up` create them

## Facts

- A tool, skill or subagent is one file in `agent/`. `backend/loader.py` scans the directory; nothing is registered by hand.
- `AGENT_PROFILE` picks the package: `default` (`agent/`), `travel` (`examples/travel/`) or any package path. The Python project is at the repo root (`pyproject.toml`, `uv.lock`): `uv sync` installs `core/`, `backend/`, `plugins/`, `agent/` and `examples/` as one editable project, so `core`, `backend`, `plugins`, `agent` and `examples` import from anywhere, no `PYTHONPATH`.
- A tool's approval policy is `INTERRUPT_ON` in the tool's own module.
- The `PLUGINS` env var turns plugins on, in order; unset turns none on. A plugin's other settings only configure it. Each plugin package has a `plugin()` factory; `frontend/src/plugins.ts` lists the browser parts. Order matters where a plugin's README says so.
- `frontend/.oxlintrc.json` and `tests/backend/test_plugin_host.py` enforce import boundaries. A failure there means a module or an import is in the wrong place; see [docs/guides/plugins.md](docs/guides/plugins.md#rules-the-checks-enforce).
- `npx shadcn add @dr-ui/...` overwrites vendored files without asking. `frontend/src/theme/theme-provider.tsx` has local edits.
- Python dependencies go in the root `pyproject.toml`: `uv add <package>` at the root for the backend and your tools, `uv add --optional <plugin> <package>` for a plugin (an extra with its name). `task install` installs the extras of the plugins in `PLUGINS`, `task test` every plugin's. `evaluations/` and `infra/` keep their own projects. The backend tests run offline against fakes in `tests/`.
- Settings are one model: `workflow.yaml`, then env over it, validated at startup. Secrets and `PLUGINS` are env only: [docs/reference/workflow-yaml.md](docs/reference/workflow-yaml.md).

## Pull requests

- The description follows `.github/pull_request_template.md`. `# Human Preamble` belongs to the person: never write or edit it. Put your notes under `## Agent`.

## Docs

- A change that alters behaviour updates the doc that describes it, in the same PR. Docs state what the code does now.
- A user-visible change adds a line under `## Unreleased Changes` in `CHANGELOG.md`.
- A page covers one topic and lives in `docs/guides/` (doing things), `docs/concepts/` (how it works) or `docs/reference/` (looking things up). List a new page in `docs/README.md`.
- Keep docs short and precise: what the reader needs to act, nothing else. A table or a list beats a paragraph.
- Use a diagram where it explains better than prose: mermaid in the Markdown, for architecture, class and sequence diagrams.

For platform work (deploying, choosing an LLM, monitoring, credentials), see
[docs.datarobot.com](https://docs.datarobot.com/en/docs/agentic-ai/index.html) and the
[DataRobot agent skills](https://github.com/datarobot-oss/datarobot-agent-skills). To move a
datarobot-agent-application LangGraph agent into `agent/`, follow
[migrate-from-agent-application](.agents/skills/migrate-from-agent-application/SKILL.md).
