# Architecture

The template runs a [LangGraph deep agent](https://github.com/langchain-ai/deepagents) behind a
FastAPI backend, with an [assistant-ui](https://www.assistant-ui.com/) chat frontend served from
the same container. The browser talks [AG-UI](https://docs.ag-ui.com/) to the backend through
the AG-UI LangGraph integration ([`ag-ui-langgraph`](https://pypi.org/project/ag-ui-langgraph/)).
Chat history and LangGraph checkpoints are stored in the DataRobot Memory Service, so a run
paused for approval survives restarts, redeploys and replica changes.

## Request path

A chat request goes from the browser through the DataRobot edge to the backend:

```mermaid
flowchart TB
  UI["Browser<br/>assistant-ui chat"]
  OAI["OpenAI clients, evaluations"]
  AG["Other agents"]
  EDGE["DataRobot edge<br/>login, identity headers"]
  UI -->|"AG-UI over SSE, REST"| EDGE
  OAI -->|"chat completions"| EDGE
  AG -->|"A2A"| EDGE
  subgraph APP["Backend (one workload)"]
    direction TB
    T["Transports<br/>/generate/stream · /chat/completions · plugin routers"]
    R["AgentRunner.run<br/>thread scoping, credentials, history, tracing"]
    G["agent/graph.py · graph_factory(parts)<br/>your prompt, tools, skills, subagents + plugins"]
    T --> R --> G
  end
  EDGE --> T
  G --> LLM["LLM Gateway"]
  G --> EXT["Tools, MCP servers, remote agents"]
  R --> ST[("Storage<br/>checkpoints · threads · documents<br/>Memory Service by default")]
```

- The edge strips `/api/v2/endpoints/workloads/<id>` (in an Enclave, its own prefix such as
  `/workloads/<id>`), enforces login and forwards the identity
  headers (`x-datarobot-user-id`, `x-user-email`, ...).
- `server.factory.create_app` builds the app with the plugins `PLUGINS` names. The graph is
  compiled once and is stateless per request; `AgentAdapter` (`ag_ui_langgraph`) runs it and
  handles interrupts.
- `backend/loader.py` loads the prompt, tools, skills and subagents from `agent/` and merges
  the plugins' into `parts`.
- The model is `langchain_openai.ChatOpenAI` on the LLM Gateway (Chat Completions).

Every transport (AG-UI, the OpenAI-compatible endpoint, and the A2A server) calls the same run
function, `AgentRunner.run` in `backend/server/runs.py`. Thread scoping, credentials, the history
mirror, telemetry and tracing work the same way on all of them.

`CheckpointStore`, `ThreadStore` and `DocStore` are interfaces; the Memory Service
implements them and can be replaced ([Storage](storage.md)).

The [LLM Gateway](https://docs.datarobot.com/en/docs/agentic-ai/genai-code/dr-llm-gateway.html) gives the agent access to hosted LLMs with your
DataRobot API token. The [Memory Service](https://docs.datarobot.com/en/docs/agentic-ai/agentic-develop/agentic-memory-service.html) stores sessions and events
in a memory space.

## Backend layout

`backend/` is in layers. A module imports from its own layer or one below it, never above.

```
backend/
  main.py        entry point (uvicorn backend.main:app)
  config.py      Settings, read by every layer
  loader.py      loads the agent directory (agent/ or AGENT_PROFILE)
  graph.py       builds the parts (profile, plugins, model, base middleware), calls the profile's
                 graph_factory(parts) and checks the graph at startup
  extensions.py  collects what plugins contribute (Extensions)
  server/        the HTTP app: factory, routes, AG-UI, chat completions, AgentRunner, live runs, user settings, RunContext, interrupts
  platform/      DataRobot integration: the Memory Service stores (checkpoints, documents, threads), identity,
                 credentials/, telemetry, tracing, LLM Gateway transport and retries
core/            contracts: hook specs, PluginContext, storage interfaces, credential vocabulary, Caller, GraphParts, the XAA token exchange, the workload token,
                 outbound HTTP helpers (proxy routes, retry delays)
plugins/         one package per plugin, at the repo root
```

`core/` sits under every layer: anyone may import it, and it imports nothing of ours.
Plugins import `core/`, not `backend/`.

- `platform/` imports only `config.py` and itself, so it can be reused without the server.
- `server/`, `graph.py`, `extensions.py` and `plugins/` build on `platform/`.
- `loader.py`, `config.py` and `server/completions.py` (the Chat Completions shapes) import
  nothing from `backend`.

Tests mirror the layout
([Development](../guides/development.md)).

### The graph contract

The host and the agent meet at a compiled graph. `graph.build_graph` builds a `GraphParts`
(`core/graph.py`; `build_parts`), calls the profile's `graph_factory(parts)` from `graph.py` (or
`graph.deep_agent` for a profile without one), and checks the result with `check_graph`: it must
be a LangGraph `StateGraph` compiled with `parts.checkpointer`. `build_services` builds the
graph, so a wrong one fails at startup, before the server listens, not at the first run.

The runner, transports, tracing and approvals work on any compiled graph. What a graph gets from
plugins and the profile (middleware, tools, subagents, routes) reaches it only through `parts`,
so a custom graph uses as much of it as it wants ([The graph](../guides/customizing.md#the-graph)). The
[agent version](agent-version.md) doesn't cover a custom graph's own code.

## Memory Service layout

The app keeps everything in one memory space, `MEMORY_SPACE_ID`, which Pulumi creates
([Resources](resources.md)).

Each record is content (prompts, answers, tool calls and results, interrupts, titles) or metadata.

| Entity | One per | Holds | Kind |
|---|---|---|---|
| `ThreadSession` (session) | user scope × AG-UI thread | Message order, pending interrupt ids, the latest [run record](runs.md) | Metadata |
| `ThreadMessage` (`message` event) | AG-UI message, and pause | The full message JSON or the pause's interrupts (body) and a readable preview (content) | Content |
| `CheckpointLog` (session) | LangGraph thread | The agent's durable state, as an append-only log | Metadata |
| `CheckpointRecord` (`status` events) | Checkpoint, channel blob or pending write | LangGraph's serialized record, split to fit the 100k content limit | Content |
| `RunLog` (session) | Run | The run's [event log](live-runs.md#event-log). Only a thread's latest run has one | Metadata |
| `RunEvent` (`status` events) | AG-UI event | The event's JSON, split to fit the 100k content limit | Content |
| `AppDoc` (session) | Namespace × scope × doc id | One `DocStore` JSON document | Content in `title`, `tool_io` and the A2A `task:<id>` documents, metadata in the others |

- Content records carry `thread_id`, `run_id`, `owner`, `retention_class` (`content`) and their creation time.
- Every record carries `layout_version`, now 1. One with 0, or none, was written by an earlier version and may
  hold content in its metadata.
- Size limits: content, 100,000 characters of event text and 65,536 bytes of JSON for the event's other fields;
  metadata, 16 KiB of JSON; a document of either kind, 15,000 characters.
- A title document is named by its session's id. Only a rename replaces it. One that outlives its thread never shows.

`MemoryDocStore` (`backend/platform/doc_store.py`), the Memory Service `DocStore`, stores app and plugin data such as user settings and
OAuth connections. It holds JSON documents per user scope or app-wide, with get, put,
merge-patch (with compare-and-swap retries), delete, read-once `take` and list. Plugins get it as
`context.store`. Its module docstring lists what each operation costs in Memory Service calls.

### User isolation

Each user gets a scope derived from a user key. `IdentityMiddleware`
(`backend/platform/identity.py`) picks the key on every request, by this rule:

1. `x-datarobot-user-id`, the stable id, when present. The DataRobot edge sets it on every
   request and overwrites a client's value, so every deployed user is keyed on it. The email and
   login headers are then ignored.
2. Otherwise the mutable headers (`x-user-email`, `x-datarobot-user-email`, `x-forwarded-email`,
   `x-forwarded-user`; other ingress or tests). If they disagree (compared case-insensitively), the
   request is refused with 403 and logged as `security_event=identity_mismatch` (header names
   only), and nothing retries it. If they agree, their value is the key, and the backend logs once
   that the key is mutable: a changed email gives that user a new, empty scope. With
   `STRICT_IDENTITY=true` such a request is refused with 401 (`mutable_identity`) instead.
3. No identity header: `DEFAULT_USER` (local runs).

The LangGraph thread id is a hash of the scope and the thread id, so
one user can't load or resume another user's thread by id. The Memory Service doesn't enforce
this itself: the app's API key can read every session in the space.

## User settings

`GET /api/settings` returns the caller's effective settings: the `UserSettings` defaults with
the stored values on top. `PATCH /api/settings` takes an RFC 7386 merge patch and returns the new
effective settings. `null` resets a key to its default.

- Each user's settings are one `DocStore` document: namespace `settings`, doc `user`, scope
  `current_scope()`.
- GET costs 1 Memory Service call and writes nothing. PATCH costs 2, plus 2 per
  compare-and-swap retry. A PATCH of only `null`s with nothing stored costs 1 and writes nothing.
- An invalid value, or an unknown key with a non-null value, returns 422 and writes nothing.
  `null` on an unknown key removes it, and every PATCH drops stored keys the model no longer has.
- The whole merged document is validated before it is written. A document over the `DocStore`'s
  15,000-character cap (`MAX_DOC_CHARS`) returns 413.
- The template ships one field, `theme` (`"light"`, `"dark"`, or `null` to follow the system).
  The browser caches it in localStorage for the first paint, and the server value wins once
  loaded.

To add a field, see [Customizing](../guides/customizing.md#user-settings).

## How it works

Checkpoints, approvals and subagents have their own pages: [Checkpoints](checkpoints.md),
[Approvals](approvals.md), [Subagents](subagents.md).

### Chat history

After each run, the final `MESSAGES_SNAPSHOT` (the conversation as the browser sees it) is diffed
into `ThreadMessage` events before `RUN_FINISHED` reaches the client. Listing threads is two range
queries per user, and reopening a thread needs no checkpoint replay. The checkpoint is the source of
truth, so a failed history write is logged and repaired by the next run.

Tool results stream before LangGraph gives the `ToolMessage` an id, so after a resumed run
assistant-ui keeps a copy keyed by the tool call id. The agent drops incoming tool results for
tool calls the checkpoint already answered, so they aren't appended twice.

### Streaming and authentication

Two details of the HTTP path keep long runs and logins working.

- The `/generate/stream` endpoint sends an SSE comment every 15 seconds while the agent is silent, so
  the DataRobot edge doesn't drop long tool or LLM calls.
- The browser never sends `Authorization`: the edge would read it as a DataRobot API key. The
  browser's DataRobot session cookie authenticates instead.

## Resilience

`backend/platform/resilience.py` holds the retry logic, wired in by `build_model`, `MemoryContext` and, for
plugins, `context.retry_transport`.
[Configuration](../reference/configuration.md#resilience) lists the settings.

- **LLM calls.** Every LLM Gateway request has a timeout to connect (`LLM_TIMEOUT`) and one for
  each wait on the model (`LLM_STREAM_TIMEOUT`). The OpenAI SDK retries
  5xx, 429 and connection errors `LLM_MAX_RETRIES` times. `ResilientChatOpenAI` restarts a
  streaming call that yields no content within `LLM_TTFT_TIMEOUT`. Role-only and usage-only
  chunks are held back until then, so a restart never shows in the UI. Once a token has gone
  out, nothing restarts: a stall mid-stream fails the run (`RUN_ERROR`) after `LLM_STREAM_TIMEOUT`
  rather than duplicating text. Each model call makes at most
  `(LLM_TTFT_RETRIES+1) × (LLM_MAX_RETRIES+1)` requests. Reasoning that `ChatOpenAI` drops
  (`reasoning_content`) doesn't count as a first token.
- **Memory Service calls.** `MemoryContext`'s transport retries connect and read errors and
  429, 502, 503 and 504 responses (`MEMORY_*` settings). Other 4xx and 500 responses are returned
  as is. Every method is retried, including writes whose response was lost. That is safe here:
  a session create re-finds its own session by dedup key and nonce, a checkpoint batch stored
  twice replays as the same keyed writes, a chat message stored twice is listed once, and a
  repeated DELETE's 404 is ignored.
- Each Memory Service retry and first-token restart logs a WARNING and counts in the
  `agent.retries` metric (`component`: `memory` or `llm`; `reason`: status code, error kind or
  `ttft`). The OpenAI SDK's own retries aren't counted. See [Telemetry](../reference/telemetry.md).

Every outbound call and its retry decision. Transient errors are connect errors and timeouts, read errors, 429
and 502-504. A call that mustn't run twice retries connect errors only (`connect_only`): nothing reached the
server. A failure 10 s or more after the first attempt isn't retried (`MEMORY_RETRY_BUDGET` for memory
calls, `A2A_CARD_TIMEOUT` for startup cards), though a 429's capped `Retry-After` can still be waited out.
Every retry logs a WARNING; those by `RetryTransport` also count in `agent.retries`.

| Call | Retried |
|---|---|
| LLM Gateway, Memory Service | See above |
| mem0 space lookup and creation, add (within `MEM0_EXTRACT_TIMEOUT`), entitlement and key checks | Transient errors |
| mem0 search | No: the recall deadline leaves no time |
| A2A cards and registry at startup | Transient errors, within `A2A_CARD_TIMEOUT`; a missed card is fetched on first use |
| A2A cards, registry and GetTask polls; MCP listing; XAA metadata and token exchanges; GitHub, Drive and Box tools; JDBC reads; platform OAuth | Transient errors |
| A2A SendMessage and CancelTask, MCP tool calls, JDBC writes | Connect errors only |
| Guardrails credential check (`account/info`) at startup | Transient errors |
| Guardrails deployment and guard lookups, custom-metric creation at startup | The datarobot SDK's own retry |
| Guardrails guard calls per run | Model-guard predictions in the dome's client; an unavailable stage runs again after each of `RETRY_DELAYS` |
| Guardrails moderation events and custom-metric uploads per run | No: logged and dropped |
| git fetch | Connection failures, 429 and 502-504; not a 403 rate limit, which resets in minutes |
| OTLP export | The exporter's own retry: 429, 502-504 and connection errors |

**Proxies.** Clients the app builds honour `HTTP(S)_PROXY` and `NO_PROXY` (`core/proxies.py`) and retry a proxied
route as the direct one: a refused tunnel counts as a refused connect, a plain-http proxy's own 502 as a response.
The LLM, Memory Service and mem0 memory clients ignore them, as do the dome's aiohttp clients (model and NIM
guards, events, custom-metric uploads).
