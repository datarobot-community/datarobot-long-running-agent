# Customize the agent

Start with the name. The app ships as "Long-Running Agent"; make it yours first:

- `frontend/src/branding.ts`: `APP_NAME`, shown in the sidebar.
- `frontend/index.html`: `<title>`, shown on the browser tab.
- `frontend/public/logo.png`: the logo next to the name and on the tab. It links to the home page.

Your agent lives in one directory, `agent/` at the repo root, with one file per thing.
Nothing is registered by hand: `backend/loader.py` scans the directory the first time the profile
is used, so a new tool, skill or subagent is one new file.

| What | Where |
|---|---|
| [System prompt](#system-prompt) | `prompt.md` |
| [Tools and approvals](#tools) | `tools/<name>.py` |
| [Skills](#skills) | `skills/<name>/SKILL.md` |
| [Subagents](#subagents) | `subagents/<name>.py` |
| [Subagent-only tools](#subagent-only-tools) | `__init__.py` |
| [The graph](#the-graph) | `graph.py` |

The `PLUGINS` env var picks the plugins (see [Write a plugin](plugins.md)).

`AGENT_PROFILE` picks the profile: `default` is the blank-canvas assistant in `agent/`, and
`travel` is the example in `examples/travel/`. Any other value is a Python package path in the
same layout, so a profile of your own needs no backend edit: `AGENT_PROFILE=examples.travel` is
the same as `travel`, and `AGENT_PROFILE=examples.support` loads `examples/support/`. The image
copies only `agent/` and `examples/`, so a package elsewhere also needs a `COPY` line in the
`Dockerfile`. A value that is neither fails at startup and names the value.

## System prompt

Edit `prompt.md`. It is the main agent's system prompt.

## Tools

Put each tool in its own module under `tools/` and export `@tool` objects.

- `__all__` limits what is collected, and `__all__ = []` collects nothing. Without `__all__`,
  tools imported from elsewhere aren't collected.
- A tool name used twice, by a plugin, or by a deepagents built-in (`write_file`, `task`, ...)
  fails at startup.
- A dependency your tool needs goes in the root `pyproject.toml`: run `uv add <package>` at the repo root.

### Idempotency key

A tool call can run more than once: a resume after a crash, or after the tool paused itself,
re-runs it from the top. Each call has an idempotency key that is the same on every run of that
call and different for every other call, as long as the model provider's tool call ids are unique
within a thread. A tool passes it to the system it writes to, so the write is applied once:

```python
from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from core.credentials import RunContext


@tool
async def send_email(to: str, body: str, runtime: ToolRuntime[RunContext]) -> str:
    """Send an email."""
    key = runtime.context.idempotency_key(runtime.tool_call_id)
    await mail.send(to, body, headers={"Idempotency-Key": key})
    return "sent"
```

The key is 32 hex characters, a hash of the caller's scope, the thread id and the tool call id,
which the checkpoint keeps. `RunContext` comes from `core.credentials`, since tools don't import
`backend/`. A bare `ToolRuntime` types `context` as `None`, which the type check rejects.

- Pass it on the way the target takes it: an `Idempotency-Key` header, a client request id, a
  dedupe column.
- A tool that makes several different writes takes one key per write, from the call's key and a
  stable identity of the write (an argument's index, an item id), as in `f"{key}:{item.id}"`.
  Never a running count, which shifts when a replay skips a write.
- Retry a transient failure inside the tool, under the same key. An error handed back to the
  model makes it call the tool again, under a new key.

[Replay safety](../concepts/replay-safety.md) keeps its own key for its records on
`runtime.config["metadata"]` ([Idempotency keys](../concepts/replay-safety.md#idempotency-keys));
a tool needs only this one.

When the same effect gets a new key: [Limitations](../reference/limitations.md#core).

### Approval policy

To pause a tool for approval, add `INTERRUPT_ON` to the same module:

```python
INTERRUPT_ON = {
    "send_message": {"allowed_decisions": ["approve", "reject"], "description": "Send this message?"},
}
```

`description` is the question the approval card asks.

- `["approve", "reject"]` lets the reviewer approve or deny the call.
- `["approve", "edit", "reject"]` also lets the reviewer edit the arguments before approving.
- `True`, and the gates deepagents generates from `FilesystemPermission(mode="interrupt")`,
  allow every decision, so those calls are editable too. An edited file path still has to pass
  the tool's own permission check.

### Argument schema

Add an optional `"args_schema"` (JSON Schema) to the policy. The approval card shows it, and the
server checks every edit against it. Build it with `args_schema_for(<tool>)` from
`backend.server.interrupts`, so it can't drift from the tool:

```python
from backend.server.interrupts import args_schema_for

@tool(parse_docstring=True)
def send_message(to: str, body: str) -> str:
    ...

INTERRUPT_ON = {
    "send_message": {
        "allowed_decisions": ["approve", "edit", "reject"],
        "args_schema": args_schema_for(send_message),
    }
}
```

`args_schema_for` uses the tool's model-facing arguments only: injected `runtime`, `state`,
`store` and `tool_call_id` are left out. It closes every object with
`additionalProperties: false`, nested models included, except under `not`, `if`, `contains`,
`propertyNames` and `allOf`, where closing would loosen the check. Remote refs are refused.

LangChain doesn't pass `args_schema` on, so the template reads it from the profile's
`INTERRUPT_ON` by tool name. A gate that exists only on a subagent, or comes from a plugin,
carries the schema in its own review config.

## Skills

Add `skills/<name>/SKILL.md`, a [deepagents skill](https://github.com/langchain-ai/deepagents)
with frontmatter `name` and `description`. The agent reads the body on demand.

- Skills are mounted read-only at `/skills/`. The agent's scratch files stay in graph state.
- A `FilesystemPermission` rule denies the built-in file tools writes under `/skills/`, for a
  clear error. A subagent that sets its own `permissions` drops that rule, but the backend still
  refuses writes.
- Skills are listed once per thread, so a skill you add shows up in new threads.
- Loading skills costs one graph step per run (one extra checkpoint, 2 Memory Service appends).
  Profiles without skills don't pay it.

## Slash commands

Typing `/` at the start of the chat composer lists the commands, with keyboard navigation and a
filter. Picking one shows its argument hint, and `/help` lists them all. There are three kinds:

- **Skill commands.** Every skill in the profile is a command. A message that starts with
  `/<skill-name>` followed by a space or the end of the text pins that skill: the server adds the
  skill's instructions to the conversation, on every transport (the chat UI, A2A and
  `/chat/completions`). The message is stored and sent as typed, and the injected skill
  message is hidden in the transcript. Anything else, such as an unknown `/foo`, a path like
  `/etc/hosts` or a name in the middle of a message, is sent unchanged.
- **Built-ins** run in the browser and are never sent: `/new` (alias `/clear`), `/rename <title>`,
  `/delete` (asks first), `/theme [light|dark]` and `/help`.
- **Plugin commands** also run in the browser. A frontend plugin lists them in `slashCommands`
  (see [Write a plugin](plugins.md#seams)). The OAuth plugin adds `/connections`.

A skill controls its command with two keys in the frontmatter `metadata` map. Both are strings:

```yaml
---
name: meeting-times
description: Use when the user asks to find a meeting time that works across several time zones.
metadata:
  argument-hint: "<people or cities>"  # shown after /meeting-times once it is picked
  user-invocable: "false"              # not a command: not listed, and /meeting-times isn't pinned
---
```

The agent can still read a skill with `user-invocable: "false"` on demand.

`slash_builtins` in [workflow.yaml](../reference/workflow-yaml.md) turns built-ins off:
`all` (the default), `none`, or a list of the ones to keep, such as `[new, help]`. An alias goes with its command. It doesn't affect skill or plugin
commands.

When two commands have the same name, a built-in wins over a plugin command, and both win over
a skill. The server logs a warning at startup for a skill hidden by a built-in.

## Subagents

Add `subagents/<name>.py` with a `SUBAGENT` dict:

```python
SUBAGENT = {
    "name": "researcher",
    "description": "Looks things up and reports back.",
    "system_prompt": "You research questions ...",
    "tools": ["clone_repo", get_current_time],
}
```

Subagents from your profile and from plugins are merged. A duplicate name fails at startup.

### Subagent tools

A subagent gets only the tools its spec allows.

- `tools` items are tool objects, or names (strings) of agent or plugin tools, such as
  `"clone_repo"`. Names are resolved at startup: an unknown name, a disabled plugin's tool or a
  built-in fails.
- Omitting `tools` gives the subagent every main-agent tool. List them for least privilege.
- Built-in tools (filesystem, todos) come from middleware and aren't listed.
- Tools that come from plugin middleware (MCP, JDBC) can't be named.

### Subagent approvals

Subagents inherit the main agent's approval gates, and can add their own.

- A subagent without `interrupt_on` inherits the main agent's approvals.
- Its own `interrupt_on` may add gates, but a main-agent gate is a floor: the main entry is
  merged in and wins for that tool. Setting a main-gated tool, or the whole `interrupt_on`, to
  `False` or `None` fails at startup.
- With no main-agent gates, `interrupt_on=None` or `False` means no gates of its own. Any other
  non-dict value fails at startup.
- The same rules apply to plugin subagents. Plugins can't add to `interrupt_on`, so the
  profile's `INTERRUPT_ON` is the only floor.
- Compiled (`runnable`) and remote or async subagents don't inherit approvals; they carry their
  own.
- Gates generated from `FilesystemPermission(mode="interrupt")` rules aren't part of the floor.
  A subagent with its own `permissions` gets only its own.

## Subagent-only tools

In `agent/__init__.py`, `SUBAGENT_ONLY_TOOLS` names agent or plugin tools that only the
subagents listing them get:

```python
SUBAGENT_ONLY_TOOLS = {"clone_repo"}
```

The main agent doesn't get those tools, so it has to delegate. The main agent's `INTERRUPT_ON`
entry for such a tool still gates the subagent's call. A name no tool provides, or that no
subagent lists, fails at startup.

## Read-only routes

Plugins can mount more read-only filesystem routes next to `/skills/`. See
[Write a plugin](plugins.md#read-only-filesystem-routes).

## The graph

`graph.py` defines `graph_factory(parts)`, which returns the compiled LangGraph `StateGraph` the server
runs. At startup the backend builds `parts`, calls `graph_factory(parts)` once and checks the
result. The template's factory passes every part to `create_deep_agent`:

```python
from deepagents import create_deep_agent

def graph_factory(parts):
    return create_deep_agent(
        model=parts.model, tools=parts.tools, system_prompt=parts.system_prompt,
        middleware=parts.middleware, subagents=parts.subagents or None, ...,
        checkpointer=parts.checkpointer, name=parts.name,
    )
```

`parts` is a `GraphParts` (`core/graph.py`). The backend has already merged your prompt, tools,
skills and subagents with what plugins add, and checked them (duplicate names, approval gates,
subagent-only tools):

| Part | What it is |
|---|---|
| `model` | The chat model, on the DataRobot LLM Gateway (`build_model` in `backend/graph.py`) |
| `tools` | Your tools, then the plugins', less the subagent-only ones |
| `system_prompt` | `prompt.md` |
| `middleware` | Reviewer edits and credentials, then the plugins', then the skills middleware |
| `subagents` | Your subagents and the plugins', with their tools resolved and your approval gates applied |
| `interrupt_on` | Your `INTERRUPT_ON` gates |
| `skills`, `backend`, `permissions` | The `/skills/` and plugin routes, read-only |
| `context_schema` | `RunContext`, which tools and middleware read as `runtime.context` |
| `checkpointer` | The Memory Service saver |
| `name` | The agent's name in traces |

### A custom graph

To run an existing LangGraph agent, return it from `graph_factory`, compiled with
`parts.checkpointer`:

```python
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

def graph_factory(parts):
    model = parts.model.bind_tools(parts.tools)

    async def call_model(state: MessagesState):
        return {"messages": [await model.ainvoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("model", call_model)
    builder.add_node("tools", ToolNode(parts.tools))
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", tools_condition)
    builder.add_edge("tools", "model")
    return builder.compile(checkpointer=parts.checkpointer)
```

The server fails at startup, naming the profile, if `graph_factory` returns anything but a
compiled `StateGraph` (a functional-API `@entrypoint` isn't one), or a graph compiled without `parts.checkpointer` (no checkpointer, or another
one). The Memory Service saver is what keeps threads, approvals and resume across runs and
replicas.

The runner runs the graph with the config it binds, over its default recursion limit of 9,999
steps: bind a lower one to end a looping graph sooner, as in
`.compile(checkpointer=parts.checkpointer).with_config({"recursion_limit": 150})`.

A custom graph may ignore any other part. It keeps what the runner does for every graph:
threads, history, tracing, `RunContext` and resuming its own interrupts. It gives up what lives
in the parts it doesn't use, such as plugin middleware (guardrails, credential prompts, reviewer
edits), approval gates, skills, subagents and the read-only routes.

The example above binds `parts.tools` straight to a `ToolNode`, so a tool with an approval gate,
such as the template's `send_message`, runs without asking. Keep the tools you can't run
unreviewed out of `parts.tools`, or add your own `interrupt()` before them. At startup the server
logs, for a profile with `graph.py`, the approval gates and plugin middleware it handed the
factory, so an operator can see what a custom graph has to apply itself.

### With create_agent

LangChain's `create_agent` runs middleware, so a graph built with it keeps the plugin
middleware (guardrails, run limits, credential prompts, reviewer edits). Add
`HumanInTheLoopMiddleware` for the approval gates:

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware

def graph_factory(parts):
    return create_agent(
        parts.model,
        parts.tools,
        system_prompt=parts.system_prompt,
        middleware=[*parts.middleware, HumanInTheLoopMiddleware(interrupt_on=parts.interrupt_on or {})],
        context_schema=parts.context_schema,
        checkpointer=parts.checkpointer,
    )
```

It gives up what deep agents add on top: subagents and the file tools, which skills and the
read-only routes need.

A profile without `graph.py` (such as `examples/travel/`) gets the same deep agent as the
template. The [agent version](../concepts/agent-version.md) covers `graph.py`, so editing or
replacing it flags runs paused under the old graph.

The tests build `agent/` through the default deep agent, not your `graph.py`, so replacing it
doesn't break the host and plugin tests. The template's own tests are the first section of
`tests/backend/test_graph_factory.py`: delete or adapt them when you replace `graph.py`.

Plugins add tools, middleware and subagents through hooks, not by editing `graph.py`. See
[Write a plugin](plugins.md).

## User settings

`UserSettings` in `backend/server/user_settings.py` holds per-user settings, served by
`/api/settings` (see [Architecture](../concepts/architecture.md#user-settings)). To add a field:

1. Give `UserSettings` an optional field with a default. Keep it flat and small; the module
   docstring says why.
2. Add it to the `UserSettings` type in `frontend/src/lib/api.ts`.

## Frontend

The frontend is a React, TypeScript and Vite app in `frontend/`. See
[`frontend/README.md`](../../frontend/README.md) for its commands.

- **Edit:** `src/App.tsx`, `src/plugins.ts` (interrupt renderers and credential acquirers), and
  the plugin UIs under `src/plugins/`.
- **Vendored:** `src/components/ui/`, `src/components/block/` and `src/theme/` come from the
  dr-ui shadcn registry (`@dr-ui` in `frontend/components.json`). `src/components/assistant-ui/`
  started from assistant-ui's components, adapted to dr-ui.

`npx shadcn add @dr-ui/...` overwrites a file with local edits without asking.
`src/theme/theme-provider.tsx` has local edits (it saves the theme through `/api/settings`).
Diff before you re-pull any registry item.
