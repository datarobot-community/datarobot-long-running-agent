# Write a plugin

The agent, chat UI, threads, checkpoints and approvals are built in. Optional features, such as
OAuth, A2A, MCP clients and long-term memory, are plugins. A plugin is one object that adds to
both the agent graph and the app through [pluggy](https://pluggy.readthedocs.io) hooks, and the
`PLUGINS` env var picks which plugins load.

## Plugins in this template

Each plugin is in `plugins/<name>/`. `PLUGINS` is the only switch: a comma list of the plugins to
turn on, in that order, such as `PLUGINS=oauth,mcp,guardrails`. Unset or empty turns none on.
All of them, in a working order: `oauth,mcp,jdbc,git_repos,a2a,run_limits,mem0,guardrails`.

`dr start` asks which plugins to turn on (a multi-select, `run_limits` and `guardrails` checked
by default). A listed plugin is on. Its other settings only configure it: its `workflow.yaml` section, where
env overrides any key ([Configuration](../reference/configuration.md)). The ones in
**Needs** have no default, so a plugin listed without them fails at startup. A plugin that `PLUGINS` doesn't
name is never imported, and its extra need not be installed.
`POST /chat/completions` is not a plugin: it is built in (see [Chat completions](../reference/chat-completions.md)).

| Plugin | What it adds | Needs |
|---|---|---|
| [OAuth](../../plugins/oauth/README.md) | Per-user OAuth connections through DataRobot OAuth | `oauth.providers` |
| [Global MCP](../../plugins/mcp/README.md) | Tools from DataRobot Global MCP or any MCP server | `mcp.servers` |
| [JDBC](../../plugins/jdbc/README.md) | SQL tools over configured data sources | `jdbc.sources` |
| [Git repos](../../plugins/git_repos/README.md) | A `clone_repo` tool and a read-only `/repos/` route | `git_repos.allowed` |
| [A2A](../../plugins/a2a/README.md) | Serves the agent over A2A, and uses remote A2A agents (`a2a.agents`) as subagents | |
| [Run limits](../../plugins/run_limits/README.md) | Per-run ceilings on tokens, calls, time, fan-out and pauses | |
| [Mem0](../../plugins/mem0/README.md) | Long-term, per-user memory | The `ENABLE_AGENTIC_MEMORY_API` entitlement |
| [Guardrails](../../plugins/guardrails/README.md) | Prompt, response and tool-output moderation | |

To turn a plugin off, leave it out of `PLUGINS`. The browser halves of OAuth and
A2A in `frontend/src/plugins.ts` stay compiled in, and do nothing without their backend plugin.

### Startup errors

`PLUGINS` is checked when the app starts. Every problem is reported in one error, each with its fix:

- A name that isn't a `plugins/<name>/` package (the error lists the ones there are), or isn't
  a plain lower-case name.
- A name listed twice.
- A plugin whose extra isn't installed, such as `mem0` without `mem0ai`. Run `task install`
  (a deployed workload: `task deploy`) or remove it from `PLUGINS`.
- A plugin whose `workflow.yaml` section is missing a key it needs, such as `mcp` without
  `mcp.servers`, or has a bad one.
- A package without a `plugin()` factory, or whose plugin's `name` isn't the package name.
- Guardrails (or any plugin with `load_last = True`) listed before another plugin.

### Active plugins

A plugin goes through these stages, each narrowing the one before:

- **Present**: its `plugins/<name>/` folder exists.
- **Loaded**: `PLUGINS` names it, and `plugin()` built it.
- **Pre-flight**: at startup, before any other hook, a loaded plugin may check that it can run
  (`app_preflight`, a plain `def` answering `None` or why it can't), such as Mem0's entitlement
  check. A plugin that can't is unregistered, so none of its other hooks runs, and the app starts
  without it. A check that raises, or answers anything else (such as an `async def`'s coroutine),
  fails its plugin the same way, and its line names the exception or answer type.
- **Active**: past its pre-flight and still on once its lifespan has started (Mem0 turns itself
  off when its own startup fails, such as a refused ping; `app_off_reason` says what stopped it).
  A plugin past its pre-flight without `app_off_reason` always logs as on.

Once the plugins' lifespans have started, or one has raised (before its traceback), startup logs
one line per loaded plugin, in `PLUGINS` order; a failed one is a WARNING:

```text
Plugin oauth: on
Plugin mcp: on
Plugin mem0: failed (Mem0 needs the ENABLE_AGENTIC_MEMORY_API entitlement, which this account lacks: ...); the app starts without it
```

When a lifespan raises, the app doesn't start: a plugin that hasn't failed logs `not started`,
and a failed one's line ends at its reason.

### Plugin dependencies

Every plugin has an extra with its name in the root `pyproject.toml`, empty (`<name> = []`) when it
needs nothing beyond the base: run `uv add --optional <name> <package>` to add a dependency. `task install` and the image install only the extras of the
plugins in `PLUGINS`, so an agent ships only the libraries it uses. The image reads `PLUGINS` from
`.deploy.env`, which `task deploy` writes. Changing `PLUGINS` needs a new install: run `task install`
again locally; `task deploy` rebuilds the image, as it does for a change to `workflow.yaml`; an env
override needs no rebuild. The app checks at startup that the extra of every plugin in
`PLUGINS` is installed. `task test` installs every extra. To drop a plugin from
the template, delete `plugins/<name>/` and `tests/plugins/<name>/`, its name in any `PLUGINS` you
set, and its extra from `pyproject.toml`, then run `uv lock`.

| Plugin | Python dependencies |
|---|---|
| Global MCP | `langchain-mcp-adapters`, `pyjwt` |
| JDBC | `duckdb`, `sqlglot` |
| A2A | `a2a-sdk[http-server]` |
| Mem0 | `mem0ai` |
| Guardrails | `datarobot-moderations[agui]` |
| OAuth, Git repos | none beyond the base |

## A minimal plugin

This plugin adds an HTTP router:

```python
# plugins/oauth/__init__.py
from core.hooks import hookimpl

class OAuthPlugin:
    name = "oauth"

    @hookimpl
    def app_router(self, context):  # declare only the arguments you use
        return build_router(context.store, ...)

def plugin() -> OAuthPlugin:  # what PLUGINS=oauth loads
    return OAuthPlugin()
```

`PLUGINS=oauth` imports `plugins.oauth` and calls its `plugin()` once at startup. The plugin's
`name` must be the package name.

A plugin with settings declares a section: a `Section` model in `config_model`, by convention in
`plugins/<name>/config.py`. The backend adds it to the settings under the plugin's name, reads it
from `workflow.yaml` and env (`<NAME>_<KEY>`, or the name a field gives with `core.config.env`),
validates it at startup (a required key makes the section required), and hands it to every hook.
A plugin reads its own section and the core keys, never another plugin's section:

```python
from core.config import Section

class Config(Section):
    allowed: list[str]

class GitReposPlugin:
    name = "git_repos"
    config_model = Config

    @hookimpl
    def agent_tools(self, context):
        allowed = context.settings.git_repos.allowed
```

A plugin with a browser part also has a frontend entry:

```ts
// frontend/src/plugins.ts
export const PLUGINS: FrontendPlugin[] = [oauthPlugin];
```

A plugin is any object or module with methods marked `@hookimpl` and named after the hook specs
in `core/hooks.py`. There is no base class. Put the plugin's code in
`plugins/<name>/`.

## Hooks

A plugin implements any of these hooks:

| Hook | Consumed by | Used for |
|---|---|---|
| `agent_tools` | `parts` (`graph.build_parts`) | Tools added to the agent |
| `agent_middleware` | `parts` (`graph.build_parts`) | Model and tool-call hooks, extra state, tools that ride on middleware |
| `agent_subagents` | `parts` (`graph.build_parts`) | Subagents the agent can delegate to |
| `agent_backend_routes` | `parts` (`graph.build_parts`) | [Read-only filesystem routes](#read-only-filesystem-routes) |
| `agent_interrupt_handlers` | `AgentAdapter` | Interrupts that don't map one-to-one onto AG-UI (see [Interrupts](#interrupts)) |
| `run_event_filters` | `AgentRunner` | Wrap each run's AG-UI event stream: what the client sees, never the graph's state |
| `app_router` | `factory.create_app` | HTTP routes, under `/api/<plugin name>/` unless a protocol fixes the path (`/a2a/`) |
| `app_lifespan` | `factory.create_app` | Work while the app is up: set up, `yield`, tear down |
| `app_client_config` | `factory.create_app` | Values for the browser, read with `pluginConfig(name)` |
| `app_credential_resolvers` | `backend/platform/credentials/` | Credential resolvers (see [Credentials](credentials.md)) |
| `app_credential_specs` | `factory.build_services` | Credentials the plugin's configuration needs, by owner, checked at startup (see [Startup check](credentials.md#startup-check)) |
| `app_preflight` | `factory.build_services` | `None`, or why a listed plugin can't run, naming the fix; the app starts without it (see [Active plugins](#active-plugins)) |
| `app_off_reason` | `factory.build_services`, `factory.create_app` | What stopped the plugin at startup, for the startup log |

- Every hook is optional and gets the `PluginContext` as `context`.
- An implementation may declare any subset of a spec's arguments, so specs can gain arguments
  without breaking plugins.
- A misspelled hook fails at startup.
- `Extensions.collect` flattens the results into plain lists (tools, middleware, routers, ...)
  that `build_parts` and `create_app` use.
- The `agent_*` hooks reach the graph through `parts`. A profile's custom `graph_factory` may
  ignore them (see [The graph](customizing.md#the-graph)).
- `app_lifespan` returns one `asynccontextmanager`. Decorate the implementation with
  `contextlib.asynccontextmanager`.

### Order

Plugins run in `PLUGINS` order, and lifespans exit in reverse. Middleware order follows the
list too: `after_agent` hooks run last-listed first, and the first plugin's event filter is
outermost. Some plugins depend on this. For example, Guardrails must be last, so its guards
wrap every other plugin's middleware, and the response guard moderates an answer before Mem0
reads it. The app fails at startup if it isn't. A plugin class asks for this with
`load_last = True`.

### Plugin context

Every hook gets the same `PluginContext`.

- `context.store` is the [`DocStore`](../concepts/storage.md), for plugin data
  per user or app-wide.
- `context.runner` is the app's `AgentRunner`, for plugins that serve another transport (such
  as A2A). Hooks run before the runner exists, so read it at request or
  run time. Reading it in a hook body raises.
- `context.caller()` is the caller of the in-flight request.
- `context.agent_name`, `context.telemetry` (the app's metrics), `context.retry_transport` (wraps an
  httpx transport in one that retries with backoff) and `context.read_only_backend` (a filesystem
  backend that refuses writes) share the app's code with plugins, which never import `backend/`.
  A plugin's client gets the retry through `core.proxies.transports`, which keeps `HTTP(S)_PROXY` and
  `NO_PROXY`; a call that must not run twice (a write, one that starts work) passes `connect_only=True`.

## Seams

Tools, middleware and frontend code connect to the app at these points:

| Seam | Where | Used for |
|---|---|---|
| `RunContext` as LangGraph `context_schema` | Tools: `runtime: ToolRuntime[RunContext]`; middleware: `runtime.context` | The caller (user, scope), public thread id and credentials, without request globals |
| `RunContext.credential(spec)` / `token(name)` | `backend/server/context.py`, `backend/platform/credentials/` | Per-user credentials, fetched when a tool needs them (see [Credentials](credentials.md)) |
| `RunContext.idempotency_key(tool_call_id)` | `backend/server/context.py` | A key per tool call, the same on a replay, for the downstream system to dedupe on (see [Idempotency key](customizing.md#idempotency-key)) |
| `report_progress(runtime.tool_call_id, text)` | `core/progress.py` | A long-running tool's progress, shown under its call in the UI (see [Tool progress](#tool-progress)) |
| `AgentRunner.run(caller, RunAgentInput)` | `backend/server/runs.py` | The run function every transport calls, so thread scoping and the history mirror apply to all of them |
| `InterruptHandler` | `backend/server/interrupts.py` | Interrupts that don't map one-to-one onto AG-UI |
| Interrupt renderers by `reason` | `frontend/src/plugins.ts` → `InterruptPanel` | The browser UI for a plugin's interrupt kind |
| Credential acquirers by `acquire.method` | `frontend/src/plugins.ts` | How the browser gets a credential for `credential_required` |
| Sidebar panels | `frontend/src/plugins.ts` | Panels above the identity line, such as connected accounts |
| Slash commands (`slashCommands`) | `frontend/src/plugins.ts` | Composer commands that run in the browser, such as the OAuth plugin's `/connections`. Descriptions and hints go through `t()` (see [Slash commands](customizing.md#slash-commands)) |

## Interrupts

A tool or middleware that needs an answer from the user calls
`interrupt({"reason": "<kind>", ...})`. A dict with a `reason` maps onto an AG-UI interrupt as
is, so it needs no `InterruptHandler`. Add a renderer for the reason in the plugin's frontend
entry (`interruptRenderers`). A reason with no renderer gets a generic Continue/Cancel prompt.

Write an `InterruptHandler` (`agent_interrupt_handlers`) only for interrupts that don't map
one-to-one, such as tool approval, where one LangGraph interrupt holds several tool calls.

## Tool progress

A tool that takes more than a few seconds says how far along it is:

```python
from core.progress import report_progress

await report_progress(runtime.tool_call_id, "Receiving objects: 45% (1203/2671)")
```

Each call sends an AG-UI `CUSTOM` event, `tool_progress`, with `{"toolCallId", "text"}`. The UI
shows the latest text under that call, next to how long it has run. Send it every half second at
most. It goes to the live stream only, and it never fails the tool. `clone_repo` sends git's own
progress lines.

## Read-only filesystem routes

`agent_backend_routes` returns `{"/<name>/": backend or factory}`. The routes mount next to
`/skills/`, for the main agent and every declarative subagent. A `CompiledSubAgent` builds its
own graph and doesn't see them.

- The route refuses writes, and a deny rule ahead of the profile's rules gives a clear error.
- A factory is called on every file operation with the run's `Runtime`
  (`runtime.context.caller`), so a route can be scoped per caller. Keep it cheap and cache per
  caller yourself. Never clone or fetch in it.
- Outside a graph, a factory gets `None` and must return `None` (an empty route), never a shared
  root. Returning `None` or raising also leaves the route empty for that call, so a `grep`
  across all routes keeps working.
- A malformed prefix, a prefix used twice, or one that overlaps another route or a reserved one
  (`/skills/`, `/large_tool_results/`, `/conversation_history/`, `/blobs/`), ignoring case,
  fails at startup.

The [Git repos plugin](../../plugins/git_repos/README.md) is an example.

## Rules the checks enforce

`tests/backend/test_plugin_host.py` checks where plugin imports go, and `frontend/.oxlintrc.json`
the frontend's. A failure means a module or an import is in the wrong place.

- No module under `backend/`, `agent/` or `examples/` imports a plugin. The backend loads the ones
  `PLUGINS` names by name (`backend.extensions.load_plugins`).
  In the frontend, only `src/plugins.ts` imports `src/plugins/<name>/`.
- Plugins import `core/` and themselves, not `backend/`, `agent/` or another plugin.
- `agent/` and `examples/` import nothing from `backend/`.
- `core/` imports nothing of ours.
- `backend/platform/credentials/` imports nothing from the rest of `backend.*`
  (`tests/backend/platform/test_credentials.py`).
- `backend/platform/` imports only `backend/config.py` and itself; `config.py` and `loader.py` import
  nothing from `backend.*` (see [Architecture](../concepts/architecture.md#backend-layout)).
- The app imports nothing from Pulumi.
