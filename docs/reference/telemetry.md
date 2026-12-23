# Telemetry

The agent exports OpenTelemetry metrics, traces and logs to DataRobot. All three are off until
switched on (see [Configuration](configuration.md#telemetry)); `dr start` and `.datarobot.yaml` switch
all three on. The instruments are in
`backend/platform/telemetry.py`, the spans in `backend/platform/tracing.py`, and the
runner records both in `backend/server/runs.py`. Attributes never carry user ids, emails or
message content. Prompts, completions and tool arguments and results go on spans, and in dev
into tensile envelopes, only with `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true`.

Logs follow the same rule, because they may be read outside the run's data boundary. They
carry thread, run and tool-call ids and names, counts, durations, status codes and exception
types. Expected failures log the exception type, not its message, which could echo content.
Unexpected ones (`logger.exception`) log the traceback, message included. Content capture breaks
the rule on purpose, so turn it on only where traces stay inside that boundary. Libraries' own
DEBUG logs (httpx, LangChain) and the server's access log aren't covered.

## Where it goes

The endpoint is `DATAROBOT_OTEL_ENDPOINT`, else `OTEL_EXPORTER_OTLP_ENDPOINT` (Workload API sets it
to its OTel relay), else `/otel` next to `DATAROBOT_ENDPOINT`.

DataRobot files OTLP data under an entity, sent as the `X-DataRobot-Entity-Id` header
(`otel_entity` in `backend/platform/telemetry.py`):

1. `workload-<WORKLOAD_ID>` when deployed (the platform sets `WORKLOAD_ID`).
2. Otherwise `experiment_container-<DATAROBOT_USE_CASE_ID>`, a use case: a dev run.
3. Otherwise none: OTLP export is skipped with a warning (console traces still print).

The resource carries `datarobot.workload.id` (`local` in dev) and, when the use case is the
entity, `datarobot.use_case.id`.

In dev, the use case is the dev Pulumi stack's ([Resources](../concepts/resources.md)):
`task start` creates it and writes its id to `.env` as `DATAROBOT_USE_CASE_ID`, the only one the
backend reads. With `DATAROBOT_DEFAULT_USE_CASE` set, the stack reuses that use case (a bad id
fails the update); otherwise it creates `Long-running agent [<dev stack>]`. To switch use cases, change
`DATAROBOT_DEFAULT_USE_CASE` and run `task infra:up:dev` again.

The deployed stack has a use case too, and the workload is linked to it. A deployed run's OTEL
still goes to the workload.

With `OTEL_LOGS_ENABLED=true` (set in `.datarobot.yaml`, so deployed runs send them to the
workload), a handler on the root logger, and on `uvicorn`'s (which doesn't propagate, and logs
unhandled request tracebacks), also sends records at INFO and up as OTLP logs to the same entity,
alongside the usual stdout output. The access log isn't sent. Records the OTel SDK logs about
itself (a failed export, say), and anything logged on its export threads, are not sent, so a
failing export can't feed itself. A record that can't be formatted is reported on stderr as
`--- Logging error ---`, as the stdlib handlers do, instead of raising into the caller.

## Build Studio and tensile

In dev, `task dev` starts Build Studio on the dev use case ([Development](../guides/development.md#build-studio)).
It reads what the agent exports there:

| Build Studio shows | Needs |
|---|---|
| Traces, with token counts per `chat` span | `OTEL_TRACES_ENABLED=true` |
| Prompts and completions on spans | Also `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true` |
| The run's logs | `OTEL_LOGS_ENABLED=true` |
| **Analyze trace** | Traces, logs and content capture on, tensile installed (dev), and `xp` 2.5.0+ |

[tensile](https://github.com/datarobot-oss/tensile) records each model call the OpenAI SDK makes,
request and response in full, as a `tensile.envelope` OTLP log record on the run's trace. Build
Studio shows **Analyze trace** on traces that have them; a click pulls the trace into
`.tensile/trajectories/` and opens an analysis session (it writes `.tensile/` and `.opencode/` in
the repo root; both are git- and dr-ignored).

`backend/platform/capture.py` turns it on at start-up when:

- tensile is installed. It is in the `dev` dependency group, so a deployed image has none;
- `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true`. An envelope holds full prompts and
  completions, so the content switch covers it too;
- the backend exports both traces and logs over OTLP to the dev use case: `OTEL_TRACES_ENABLED=true`,
  `OTEL_LOGS_ENABLED=true`, `otlp` in `OTEL_TRACES_EXPORTER` (the default) and
  `DATAROBOT_USE_CASE_ID` set. An envelope belongs to an exported trace, and it goes out through
  the backend's own logger provider, to the same use case. Content never leaves the process
  while traces only print to the console, and never goes to `DATAROBOT_DEFAULT_USE_CASE`;
- it's a dev run (no `WORKLOAD_ID`);
- `TENSILE_OTEL_DISABLED` isn't `1` (tensile's own off switch).

The backend log says `tensile capture active (openai)` when it is. tensile never installs a tracer
provider: spans still follow `OTEL_TRACES_ENABLED`. Each envelope is linked to the `chat` span of
its own model call, subagents' calls included: the model makes that span current while the SDK
sends the request. Once `.tensile/` exists (the first Analyze click makes it),
tensile also appends every envelope to `.tensile/trajectories/` on your machine; delete the
directory to stop that.

## Metrics

Counters are exported with DELTA temporality, as DataRobot's intake requires.

| Metric | Type | Attributes | Meaning |
|---|---|---|---|
| `agent.runs.started` | counter | | Runs started, resumes and starts refused as busy included |
| `agent.runs.succeeded` | counter | | Runs that ended with `RUN_FINISHED`, paused ones included |
| `agent.runs.failed` | counter | `error.type` | Runs that errored or were cancelled |
| `agent.runs.active` | up/down counter | | Runs in progress on this replica |
| `agent.run.duration` | histogram, s | `outcome` | Wall time of one run (one segment of a paused run) |
| `agent.run.ttft` | histogram, s | | Time to the first text token |
| `agent.runs.parked` | counter | `reason` | Runs that ended paused, once per distinct interrupt reason |
| `agent.runs.resumed` | counter | `reason` | Runs started on a paused thread, once per reason it was parked for |
| `agent.run.parked.duration` | histogram, s | `reason` | Time from the pause to the resume. Buckets from 1 s to 7 days |
| `agent.runs.stopped` | counter | `reason`, `limit` | Runs a plugin ended early with a normal reply. `run_limits` records `reason=run_limit` |
| `agent.persistence.duration` | histogram, s | `op` | Memory Service time: `run_start`, `thread_save`, `checkpoint_sync`, `checkpoint_append` |
| `agent.retries` | counter | `component`, `reason` | Retried calls. `component`: `memory`, `llm`, `mem0` or `http` (plugin clients and platform OAuth); `reason`: status code, error kind or `ttft` |
| `gen_ai.client.token.usage` | histogram | `gen_ai.token.type`, model and provider | Tokens per model call (GenAI semconv) |
| `gen_ai.client.operation.duration` | histogram, s | model, provider, `error.type` | Model call duration (GenAI semconv) |

`reason` on the park metrics is the AG-UI interrupt `reason`: `tool_approval` (approvals, also
over A2A), `credential_required` (a missing credential or OAuth consent),
`a2a_input_required` (A2A plugin), or any other
plugin's own. A paused thread that gets a
new message instead of an answer also counts as resumed. There is no "currently parked" gauge:
a per-replica count is wrong after a restart.

A run that `run_limits` stops isn't parked. "Continue" is a new run with a fresh budget, so it
counts in `agent.runs.stopped`, not in the park metrics.

## Spans

Each run is an `invoke_agent {agent}` span, the root of its trace, with a `chat {model}` span
per model call and an `execute_tool {tool}` span per tool call under it (subagents' calls nest
under `execute_tool task`). They follow the OTel GenAI semantic conventions. Plugins add their
own, such as `mem0.search`, the `guardrails.*.outcome` attributes and a
`guardrails.outcome` event per evaluation.

The `chat` and `execute_tool` spans come from a LangChain callback handler
(`GenAITracingCallbacks` in `backend/platform/tracing.py`) that `AgentRunner.run` adds to every
run's config, not from agent middleware. So any graph the runner serves gets them, a custom
`StateGraph` as well as the deep agent, and they cover every model and tool call in it:

- Model calls that middleware makes, such as summarization's, and the internals of compiled
  subagents. A model run tagged `tracing.UNTRACED_TAG` gets no span; the A2A plugin tags the
  fake model that relays the remote agent's text.
- A span per call that actually ran: a retried call gets a span per attempt, and a call that
  middleware answers from a replay gets none. A call answered with an error `ToolMessage`
  without the tool running (an unknown tool name, or middleware refusing it) gets an instant
  `execute_tool` span with `error.type=tool_error` and no arguments. Args that fail the tool's
  schema also end with `error.type=tool_error`, as the model sees an error `ToolMessage`.
- A `chat` span records the request the model got, after middleware such as mem0 changed it.
  An `execute_tool` span records the args the tool ran with (after a reviewer's edits) and the
  tool's own result or exception, before middleware such as guardrails rewrites it. A tool
  that raises `CredentialNeeded` ends its span with that `error.type`, and the retry after
  the user connects is a second span. A pause that middleware raises before the tool runs
  (a declared credential that isn't connected yet, a plugin's approval) gets no span.
- Spans are parented from LangChain's run ids, and none is made current while it runs. Spans,
  events and attributes that plugin code adds to the current span during a call land on
  `invoke_agent` (see [limitations](limitations.md)).
- A call still open when the run ends (a cancelled or abandoned run) ends with
  `error.type=CancelledError`.

`invoke_agent` attributes: `gen_ai.operation.name`, `gen_ai.agent.name`,
`gen_ai.conversation.id` and `datarobot.session_id` (both the public thread id), `gen_ai.provider.name`,
`datarobot.llm_gateway` (true when the agent's model is called through the LLM Gateway, false for
`LLM_WORKLOAD_ID` or `LLM_BASE_URL`; also on `chat` spans), `error.type`, `agent.run.refused`
(`true` for a start refused as busy, a 409: it never ran), and for runs that pause and resume:

| Attribute | On | Meaning |
|---|---|---|
| `agent.run.parked` | a segment that ends paused | The interrupt reasons it waits on |
| `agent.run.resumed` | a segment that resumes a paused thread | `true` |
| `agent.run.parked_seconds` | the same | Time since the pause |

DataRobot's trace table reads `gen_ai.prompt`, `gen_ai.completion`, `gen_ai.tool.name` and
`datarobot.session_id`, the attributes dragent (datarobot-genai) sends. `invoke_agent` carries
`gen_ai.prompt` (the run's last user message) and `gen_ai.completion` (the run's streamed text)
only with content capture on. `execute_tool` spans carry `gen_ai.agent.name` too, so DataRobot
counts each tool call for its agent. In the local E2E stage, spans go to a collector in the test
process (`DATAROBOT_OTEL_ENDPOINT`), sent as each ends (`DATAROBOT_OTEL_SPAN_PROCESSOR=simple`), and
every test checks these attributes on its runs (`tests/e2e/otel.py`). The deployment stage reads a
run's trace back from DataRobot (`test_a_run_is_traced` in `tests/e2e/test_agent.py`).

## Runs that pause and resume

A run that waits for an approval or a credential and resumes later is several HTTP requests,
so several traces: one per segment. The run record stores the first segment's W3C
`traceparent` as `trace_origin` and keeps it across every pause, so each resume's
`invoke_agent` span carries a span link to the first segment's span, with link attribute
`agent.run.link=resume`. It works across replicas, because the context lives in the Memory
Service record. A new message on a finished thread starts a new origin.

Segments are linked rather than joined into one trace: a resume parented on a span that ended
hours or days earlier gives a trace whose root is outside the viewer's time window. If a viewer
ignores links, `gen_ai.conversation.id` still groups the segments.

There are no workers that claim runs, so "one trace regardless of which worker ran which step"
reduces to the resume case. Lease and claim events belong to the platform.
