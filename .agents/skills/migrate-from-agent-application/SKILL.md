---
name: migrate-from-agent-application
description: >-
  Use when moving a datarobot-agent-application LangGraph agent (agent/agent/myagent.py in
  its checkout) into this repo's agent/: keep its graph as is, or rebuild it as a deep agent.
---

# Migrate a datarobot-agent-application LangGraph agent into `agent/`

This skill moves a `datarobot-agent-application` agent into this repo's `agent/`, next to the
template's prompt, tools and skill: its code, dependencies, settings and tests. `agent/` holds
`prompt.md`, `tools/`, `subagents/`, `skills/` and an optional `graph.py` that builds the graph
with `graph_factory(parts)` (`docs/guides/customizing.md`).

Two checkouts take part. Paths marked v1 are in the user's datarobot-agent-application
checkout, whose path its migrate-to-long-running skill hands over; if it didn't, ask the user for
it. A v1 path's leading `agent/` is the agent's folder, `agent_app_name` in v1
`.datarobot/answers/agent-*.yml` (`agent` by default; with several such files, ask which agent to
move). Every other path, and every command, is in this repo.

## Check

- LangGraph only: v1 `.datarobot/answers/agent-*.yml` has `agent_template_framework: langgraph`,
  or v1 `agent/agent/myagent.py` imports `langgraph`. Otherwise (CrewAI, LlamaIndex, NAT) stop and
  tell the user that only LangGraph agents can be migrated.
- The 11.8.8 factory layout: `myagent.py` defines `prompt_template` and
  `graph_factory(llm, tools, verbose)`, and ends with
  `MyAgent = datarobot_agent_class_from_langgraph(graph_factory, prompt_template)`, or with a
  `custompy_adaptor` function after that line. If it still defines a
  `MyAgent` class, follow v1 `docs/agent/frameworks/migration-to-11.8.8-langgraph.md` first.
- `agent/` is the untouched template: `git status --short agent/` prints nothing,
  `agent/subagents/` holds no `.py` file but `__init__.py`, and `agent/graph.py` is the
  template's `create_deep_agent` call. Otherwise ask the user before changing anything.
- Read v1's setup, used below (never print a secret):
  - memory: `use_agent_memory` in v1 `.datarobot/answers/agent-*.yml` is
    `datarobot_memory_service` (the Memory Service) or `mem0` (Mem0 cloud), or v1 `.env` sets
    `AGENT_MEMORY_SPACE_ID` or `MEM0_API_KEY`;
  - moderation: v1 `agent/workflow.yaml` has a `moderation:` under `middleware.datarobot_moderation`,
    or v1 `agent/moderation_config.yaml` exists;
  - LLM: the target of the v1 `infra/infra/llm.py` symlink (or `INFRA_ENABLE_LLM` in v1 `.env`);
    `LLM_USE_DATAROBOT_LLM_GATEWAY=1` means the LLM Gateway whatever the file;
  - MCP: `MCP_DEPLOYMENT_ID`, `EXTERNAL_MCP_URL` or `MCP_WORKLOAD_ID` in v1 `.env`, an MCP server
    v1's own stack deploys (v1 `infra/infra/mcp_server.py`), or an `mcp_client_with_xaa_support`
    function group in v1 `agent/workflow.yaml`.
  - A2A card: `front_end.a2a` in v1 `agent/workflow.yaml`. It is carried if the user changed it:
    its `server.name` is not "Blog Content Writer", or its skills are not just `write_blog`. An
    unchanged card is the v1 template's: ask the user whether to carry it; when nobody can answer,
    change nothing under `a2a` in this repo's `workflow.yaml`.

  The `streaming_memory_agent` workflow and `datarobot_moderation` middleware every v1
  `workflow.yaml` lists are not signals: they do nothing unconfigured.

## Choose a path

Unless the user named a path, ask them which to take before changing anything, with the trade-offs
below and your recommendation, in the same message as any question Check raised (an unchanged A2A
card); don't pick one yourself.

- **Keep the graph.** The graph runs as is, behind a small adapter that passes this repo's
  middleware, and with it the MCP tools, into its `create_agent` calls. It runs without approvals
  (gated tools such as `send_message` are left out, not run unreviewed); without Mem0 memory, run
  limits and guardrails' prompt and response checks, which skip nested graphs; and without remote
  A2A agents, which are subagents. It doesn't read `agent/prompt.md`, and the template's
  `meeting-times` skill applies only when the user types `/meeting-times`.
- **Move to a deep agent.** This repo's default. The graph's nodes become a system prompt,
  subagents and tools, and this repo's middleware and approval gates apply to the main agent. The
  model decides when to call a subagent, so the order of the nodes is no longer fixed.

Recommend the deep agent when v1 uses memory or moderation, and keep when the graph's correctness
depends on fixed control flow, state fields or nodes that run only code. Take keep with memory or
moderation only if the user confirms after hearing that the kept graph runs without them.

## Add the agent to `agent/`

The template's pieces stay: `agent/prompt.md`, `agent/tools/get_current_time.py`,
`agent/tools/send_message.py` and `agent/skills/meeting-times/`. A user tool or skill with the same
name as one of them replaces it: delete the template's file.

`prompt_template`: carry its system text and any instructions in its user template beyond the
message slot (`{topic}`) into the system prompt (the end of `agent/prompt.md` on the deep path,
keep step 5 on the keep path), dropping the v1 template's own lines ("You are a helpful
assistant that plans and writes content based on the user's topic.", the topic and current-year
line). The user's message reaches the agent as typed; never rewrite it. Report any other template
variable but `chat_history`: it was structured input, which the client now sends as text.

### Keep the graph

1. Copy `.agents/skills/migrate-from-agent-application/templates/graph.py` to `agent/graph.py`.
2. Paste all of `myagent.py` where that file marks it, state classes, helpers and routers
   included, except `prompt_template`, `litellm.modify_params = True`, the `MyAgent = ...` line,
   and a `custompy_adaptor` after it with what only it uses. Its imports join the file's at the
   top, less `litellm` and `datarobot_genai` (the file defines `make_system_prompt`); drop the
   imports nothing uses (`task lint` fails on them).
3. Rename `graph_factory` to `pasted_graph_factory`. Give it a `middleware=()` parameter and pass
   `middleware=middleware` to each `create_agent` call (`middleware=[*middleware, *<its own>]` to
   one with its own). The adapter passes only the model and the tools, so `verbose` gets a default
   of `False` if it has none. When MCP servers are mapped (Settings), every node that uses tools
   must be a `create_agent` call with that middleware: convert one that isn't, or stop and tell
   the user which node can't get MCP tools.
4. Keep the pasted tools in `graph.py`, and the user's modules out of `agent/tools/`: a module
   there also reaches `pasted_graph_factory` through `parts.tools`, as a duplicate.
5. Add that `prompt_template` text (above) to each node's prompt.
6. v1 started each request from empty state; here the thread's checkpoint carries every state
   field and message into the next turn. Reset per-run fields (counters, flags, intermediate
   results) at the graph's entry. Report it, and that the graph now gets the thread's whole history
   (v1 sent at most `max_history_messages` prior messages, 20 by default).
7. Keep path only: in `tests/backend/test_graph_factory.py`, delete the template's tests of
   `agent/graph.py` (from `# The template (agent/graph.py).` up to `# A profile without graph.py`)
   and the module docstring's bullet on them.

### Move to a deep agent

Map the graph onto `agent/`:

- The node that writes the final answer becomes the main agent: its prompt (for
  `make_system_prompt`, the text passed to it, not its default prefix) goes into
  `agent/prompt.md`, after the template's lines. When several nodes can end the run (a router),
  the node that routes becomes the main agent and each branch a subagent.
- Every other node that runs an agent becomes a subagent, `agent/subagents/<name>.py`:
  `SUBAGENT = {...}`, unannotated as in `agent/subagents/__init__.py` (deepagents' `SubAgent` type
  rejects tool names), with a `"name"`, a `"description"` of what it returns, its prompt as
  `"system_prompt"` and its tools by name. A dict subagent gets only this repo's base middleware,
  so no MCP tools: one that needs them gets `"mode": "fork"` (experimental: it inherits the main
  agent's middleware and continues its conversation, and can't set `skills`), or that work stays
  on the main agent.
- Tools go into `agent/tools/`, unchanged, but one named like a deepagents built-in
  (`BUILTIN_TOOL_NAMES` in `backend/loader.py`) is renamed, in the prompts too. A tool only
  subagents use goes into `SUBAGENT_ONLY_TOOLS` in `agent/__init__.py`; a tool's `interrupt_on`
  entry becomes `INTERRUPT_ON` in its module.
- A node that runs only code becomes a tool of the agent that used its output. A node that only
  passes messages on (a relay) is dropped.
- An order, routing or loop condition the graph enforced becomes a rule in the prompt of the agent
  that decides.
- `agent/graph.py` and `tests/backend/test_graph_factory.py` stay as they are: `graph.py` builds
  the deep agent from all of `agent/`, and its template tests still pass. Don't port v1's graph
  code.

## Bring the rest of the agent

- Modules: every other module in v1 `agent/agent/` goes to `agent/<module>.py`, where v1's
  `agent.<module>` imports still find it. Re-point imports of `agent.myagent`, and patch targets
  naming it, to where each name went (`agent.graph` on the keep path, `agent.tools.<module>` on
  the deep path), and drop imports of `agent.config` (`Config` below). `myagent.py` is translated
  above, never copied. Plumbing stays behind: v1 `agent/agent/__init__.py`, `config.py`,
  `register.py`, `agent/workflow.yaml` (read for settings), `dev.py`, `run_agent.py`,
  `start_server.sh`, `workload/` and `Taskfile.yml`.
- Reserved names: rename a module named `tools`, `subagents`, `skills` or `graph` (any path),
  or with a `plugins` path segment; on the deep path a module of tools goes into `agent/tools/`.
- `Config` (v1 `agent.config`): each field the code reads becomes
  `os.environ.get("<NAME>", <v1 default>)` (`<NAME>`: the field's `alias` or `validation_alias`,
  else its name upper-cased), read where it's used, not at import, and converted to the field's v1
  type as pydantic-settings would (JSON for a list or dict, its own validator if it has one).
- datarobot-genai, litellm and NAT stay behind: this repo never adds them. Rewrite their use
  beyond the plumbing (own LLM factories, a second LLM, genai MCP helpers, NAT tools) onto this
  repo's equivalents (the model the graph is given, the mcp plugin, plain `@tool` functions);
  where none exists, stop and tell the user what can't move. Report each second LLM folded into
  the given model.
- Dependencies: `uv add` each entry of v1 `agent/pyproject.toml` `[project].dependencies` that this
  repo's `pyproject.toml` lacks, except `datarobot-genai` and the template's own (`datarobot-mlops`,
  `datarobot`, `gunicorn`, `ag-ui-protocol`, `llama-index-llms-bedrock-converse`), and every other
  third-party package the moved code imports that doesn't resolve here (v1 got some through
  datarobot-genai).
- Tests: the user's tests of their own code in v1 `agent/tests/` go to `tests/agent/`, with
  imports and patch targets re-pointed as above. Leave behind the template's (`conftest.py`,
  `test_agent.py`, `test_config.py`, `test_dotenv_yaml.py`, `test_mcp.py`,
  `test_register_dragent.py`, `test_run_agent.py`, `test_start_server.py`) and any that needs
  datarobot-genai or NAT (the hand-off lists them), but first move the tests of the user's own
  tools out of `test_agent.py` (the template's tests `word_counter`), and the fixtures the moved
  tests use out of `conftest.py` into `tests/agent/conftest.py`. A test of the graph calls
  `pasted_graph_factory` on the keep path (`agent.graph.graph_factory` is the adapter); on the
  deep path it stays behind. `uv add --dev` what they import that this repo lacks;
  `uv run pytest tests/agent --collect-only -q` lists them.

## Settings

If this repo has no `.env`, ask the user to run `dr start` here first (an interactive wizard that
writes `.env`). Then add the settings below. One given as a key (`mcp.servers`, `a2a.name`) goes in
this repo's `workflow.yaml`, which ships in the image (`docs/reference/workflow-yaml.md`); its map
keys (server, agent and skill names) are lowercase letters, digits and `_`. v1's servers, agents and
skills are added next to the ones the file ships; a single-valued key v1 also sets (`a2a.name`,
`a2a.description`) takes v1's value. One given as an env var (`LLM_MODEL`, `PLUGINS`), and every
secret, goes in `.env`. For a deploy, `task deploy` carries `LLM_MODEL`, `LLM_WORKLOAD_ID` and
`PLUGINS` into `.datarobot.yaml`, and `MEM0_SPACE_ID` when `PLUGINS` lists mem0; any other `.env`
setting needs an entry in its `environmentVars`, after the `OTEL_LOGS_ENABLED` one
(`- source: string`, `name:`, `value:`). Secrets never go into a tracked file: tell the user to
store them as DataRobot credentials for a deploy (`docs/concepts/resources.md`).

| v1 | Here |
|---|---|
| LLM Gateway (`gateway_direct.py`, `blueprint_with_llm_gateway.py`): `LLM_DEFAULT_MODEL` (default `datarobot/azure/gpt-5-mini-2025-08-07`) | `LLM_MODEL`, the same string; always set it, this repo's default differs |
| An existing deployment: `deployed_llm.py` (`LLM_DEPLOYMENT_ID`), `nim_deployed_llm.py` (`LLM_NIM_DEPLOYMENT_ID`) | `LLM_BASE_URL=<DATAROBOT_ENDPOINT>/deployments/<id>`, `LLM_MODEL` without `datarobot/`; `LLM_BASE_URL` needs a `.datarobot.yaml` entry |
| A deployment v1's stack created (`blueprint_with_external_llm.py`, `registered_model.py`) | As above, with the id the user gives (v1's `LLM_DEPLOYMENT_ID` stack output); warn that tearing v1 down deletes it |
| `datarobot-llm-router` fallbacks | None here: say so |
| `MCP_DEPLOYMENT_ID` | `PLUGINS` mcp, `mcp.servers.<name>.url`: `<DATAROBOT_ENDPOINT>/deployments/<id>/directAccess/mcp` |
| An MCP server v1's stack deploys (`infra/infra/mcp_server.py`) | As above, with the deployment id from v1's stack outputs; warn that tearing v1 down deletes it |
| `EXTERNAL_MCP_URL` of the global MCP (`.../genai/globalmcp/mcp`) | `PLUGINS` mcp; `mcp.servers.global`, which `workflow.yaml` ships |
| `MCP_WORKLOAD_ID` | Ask the user for the workload's endpoint: `mcp.servers.<name>.url`: `<endpoint>/mcp` |
| An `mcp_client_with_xaa_support` group in v1 `workflow.yaml` (`url: ${MCP_SERVER_URL}`) | `PLUGINS` mcp, `mcp.servers.<name>` with `url` (v1's `MCP_SERVER_URL`) and `auth: xaa`; v1's `IDP_AGENT_ID` and `IDP_AGENT_PRIVATE_KEY_JWK`; a `cross_application_access` block's `trusted_issuer` as `xaa.trusted_issuer`, the rest as the server's `xaa` (`exchange_audience`, `token_url`, `token_audience`, `scopes`; `plugins/mcp/README.md`) |
| Any other `EXTERNAL_MCP_URL` | Stop and ask: this repo sends the DataRobot token as `Authorization: Bearer` to every MCP server, and has no custom headers or SSE |
| Memory: the Memory Service | Deep path only: `PLUGINS` mem0 (`MEM0_SPACE_ID` only to pin a space; stored memories don't move). Mem0 cloud: none here, say so |
| Moderation config | Deep path only: it becomes `guardrails.moderation` (the same schema), in place of the shipped token-count guards; `PLUGINS` guardrails, last. Warn if its guards call deployments v1's stack created |
| An A2A card to carry (Check) | `PLUGINS` a2a, `a2a.name`, `a2a.description`, `a2a.skills` (a map by skill id of `{name, description, tags?, examples?}`) |
| Remote A2A agents (`function_groups` of `authenticated_a2a_client`) | Deep path only (they become subagents): `PLUGINS` a2a, `a2a.agents` (a map by name of `{url, auth?}`; `datarobot_auth` is `auth: datarobot`, `okta_auth` `auth: xaa`) |
| The user's own `Config` fields | `.env`, same names |

v1 connects to one MCP server, the first of `MCP_WORKLOAD_ID`, `MCP_DEPLOYMENT_ID` and
`EXTERNAL_MCP_URL` that is set: map that one and report the others. Reported, not mapped: XAA
settings outside an MCP group, `MCP_SERVER_PORT` (a local MCP server), and anything else the table
doesn't cover. `PLUGINS` keeps this order: `oauth,mcp,jdbc,git_repos,a2a,run_limits,mem0,guardrails`.

## Verify

Run in this repo:

1. `task install:backend` and `task install:frontend`.
2. `task format`, then `task lint`.
3. `task test`: this repo's tests and the user's in `tests/agent/`.

## Hand off

Tell the user what is left, which needs their DataRobot login: `dr start` if not run yet;
`task dev`, then chat with the agent in the UI; `task e2e` against that backend; `task deploy`.

Then list everything that differs from v1: what was not migrated, what was left behind, and what
the agent no longer does or does differently, each with its reason. Include the secrets to store
for a deploy.

On the keep path, also say that the template's tests of `agent/graph.py` were deleted (they check
the template's `create_deep_agent` call, which the kept graph replaces), and that `task e2e`'s
approval, default delegation and restart cases fail on a kept graph, and its declined-credential
case can fail.

On the deep path, also say that the template's `send_message` is a stub: replace it with a real
sender.
