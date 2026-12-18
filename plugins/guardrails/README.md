# Guardrails plugin

Moderates prompts, responses and, optionally, tool results with [DataRobot moderations](https://docs.datarobot.com/en/docs/api/code-first-tools/moderations-library/index.html)
(`datarobot-moderations[agui]` 11.5.x, `datarobot_dome.api.ModerationPipeline`), configured by the
`guardrails` section of `workflow.yaml`.

All three stages are agent middleware, so a graph gets them when it takes `parts.middleware`:
the template's deep agent, or [`create_agent`](../../docs/guides/customizing.md#with-create_agent).
A custom `graph_factory` that ignores `parts.middleware` gets no moderation.

`guardrails` in `PLUGINS`, listed last, turns it on, so its guards wrap every other plugin's
middleware. It has no browser part.

## Configuration

The guards are the `guardrails` section of `workflow.yaml`. Both blocks use the
moderations library's `moderation_config.yaml` schema, inline. Without the section,
nothing is moderated and startup logs a warning. Env can replace a block whole, as JSON:
`GUARDRAILS_MODERATION`, `GUARDRAILS_TOOL_MODERATION`.

```yaml
guardrails:
  moderation:
    timeout_sec: 10
    timeout_action: block
    guards: []
  tool_moderation:
    timeout_sec: 10
    guards: []
```

| Key | Default | Purpose |
|---|---|---|
| `moderation` | None (no prompt or response stage) | Prompt and response guards |
| `tool_moderation` | None (no tool stage) | Its `stage: prompt` guards run on every tool result (see [Tool stage](#tool-stage)) |

Each block sets `timeout_sec`, `timeout_action` and `guards[]`, each guard with `stage: prompt`
or `stage: response`. `timeout_action` says what happens when a stage gets no verdict: `block`
or `score` (see [Unavailable](#unavailable)). Every target's guards apply. `model_dir` (NeMo
guards) is the working directory.

### The shipped guards

`workflow.yaml` has two `token_count` guards that need no judge LLM and no extra
install. Prompts over 4,000 tokens are blocked ("Your message is too long ..."). Answers over
8,000 tokens are only reported, so answers stream live. To block long answers and still stream,
in checked 500-character batches (see [Response stage](#response-stage)):

```yaml
  - name: Response Token Limit
    type: ootb
    ootb_type: token_count
    stage: response
    streaming_character_threshold: 500
    intervention:
      action: block
      message: "The response was withheld because it exceeded the length limit."
      conditions:
        - comparator: greaterThan
          comparand: 8000
```

### LLM-judge guards

LLM-judge guards need the `llm-eval` extra, plus `datarobot-sdk` for `llm_type: llmGateway` or
`datarobot`:

```bash
uv add --optional guardrails 'datarobot-moderations[agui,llm-eval,datarobot-sdk]>=11.5.3,<11.6'
```

```yaml
# Add to guardrails.moderation.guards
  - name: Task Adherence
    type: ootb
    ootb_type: task_adherence          # or agent_goal_accuracy (is_agentic: true; report only)
    stage: response
    llm_type: llmGateway
    llm_gateway_model_id: "azure/gpt-4o-2024-11-20"   # a judge other than the agent's model
    intervention:
      action: block
      message: "The answer did not follow the request."
      conditions:
        - comparator: lessThan
          comparand: 0.5
```

The `llm-eval` extra adds many packages (deepeval, llama-index, litellm, ...). Avoid the `[all]`
extra: it also adds nemoguardrails, onnxruntime and fastembed.

## How it works

Blue: this repo. Green: DataRobot. Amber: the client.

```mermaid
flowchart LR
  C["Client"]
  subgraph R["AgentRunner"]
    direction LR
    subgraph G["Graph"]
      direction TB
      BA["before_agent"] --> MN["model"]
      MN <--> TN["tools"]
      MN --> AA["after_agent"]
      MW["GuardrailsMiddleware"]
      BA & TN & AA -.- MW
    end
    H["HoldBack"]
  end
  L["LLM"]
  PIPE["ModerationPipeline"]
  C --> BA
  MN -.->|tokens| H
  AA -->|snapshot| H
  H --> C
  MN <--> L
  MW --> PIPE
  H -.->|batch checks| PIPE
  classDef ext fill:#FAEEDA,stroke:#854F0B,color:#412402
  classDef agent fill:#E6F1FB,stroke:#185FA5,color:#042C53
  classDef dr fill:#EAF3DE,stroke:#3B6D11,color:#173404
  class C ext
  class BA,MN,TN,AA,H,MW agent
  class PIPE,L dr
  style R fill:#F7FAFE,stroke:#185FA5
  style G fill:#FFFFFF,stroke:#185FA5
```

1. `before_agent` checks the new prompts. If one is blocked, the model isn't called and the
   guard's message is the reply.
2. `wrap_tool_call` checks each tool result before the model reads it.
3. `after_agent` checks the final answer and swaps it in the graph's state if a guard said so.
4. The hold-back filter lets the answer stream only as far as the response guards have seen.

### Prompt stage

Runs once per run, in `before_agent`, on every user message the request added that hasn't been
evaluated yet.

- "Added by the request" means after the newest model reply. User messages a model already
  answered are history, so turning on guardrails for a thread with history neither
  evaluates nor rewrites its old messages, and an old message can't block a new run.
- Each evaluated message is marked, so it is checked once.
- A client-supplied assistant message carries no model metadata, so it can't hide the prompts
  before it.
- Human messages deepagents writes itself (`read_file` media, a pinned `SKILL.md`, a summary;
  `additional_kwargs` `read_file_media_result` or `lc_source`) aren't user prompts. Prompt guards
  skip them, and response guards grade against the user's own newest message.
- If any message is blocked, the model isn't called. The guard's message is added as an ordinary
  assistant reply, and the run ends with `RUN_FINISHED`, so the chat shows a normal reply.
- Each blocked user message is rewritten, by id, to `[Message withheld by a guardrail.]`, so its
  text isn't kept in the checkpoint or the saved history and never reaches the model later.
- On `replace`, the user message is rewritten before the model sees it, and the stored history
  shows the rewritten text.
- A resume after an approval has no new user message, so prompt guards don't run again.

### Response stage

Runs once per run, in `after_agent`, on the final assistant message. It doesn't run on
tool-calling turns, approvals or subagent answers. On `block` or `replace`, that message is
swapped, by id, for the guard's text, so the checkpoint, the closing `MESSAGES_SNAPSHOT`, the
saved history and a reload all hold the moderated text.

- While a response guard could swap the answer (a `block` or `replace` guard, or any response
  guard under `timeout_action: block`), the hold-back filter keeps the main agent's text out of
  the stream until the run's closing `MESSAGES_SNAPSHOT`, then sends it as the snapshot has it.
  A swapped answer never streams, and chat completions returns the moderated text.
- To stream while a guard can block, give every `block` and `replace` response guard a
  `streaming_character_threshold`, as the moderations library streams. Each time the answer
  grows by that many characters (the smallest wins), the response guards check it so far: a pass
  sends it, a block or replace sends the guard's text and drops the rest. What went out stays out.
  `task_adherence` and `agent_goal_accuracy` guards grade a whole answer, so they always hold it.
- Text the model writes before a tool call isn't the final answer: it streams as soon as the
  tool call starts, unchecked.
- A run that fails before the snapshot drops the held text.
- With only `report` response guards and `timeout_action: score`, nothing is held.

### Tool stage

Runs only when `guardrails.tool_moderation` is set, in `wrap_tool_call`, on each tool result before
the model sees it. Tool *calls* already go through approval gates (`INTERRUPT_ON`);
this checks what tools return.

- It uses its own config, not the prompt guards: a prompt limit such as the shipped 4,000 tokens
  would flag ordinary file reads and search results, and the guards that suit tool output
  (injection and jailbreak classifiers) differ from those that suit user prompts. Only the
  config's `stage: prompt` guards run; `stage: response` guards are ignored.
- `block`: the result is replaced, keeping its `tool_call_id`, by
  `[Tool output withheld by a guardrail: <message>]` with `status: error`. `replace`: the model
  gets the replacement text. The checkpoint and the saved history hold what the model got.
- Unavailable: under `timeout_action: block` the result is withheld
  (`[Tool output withheld: moderation was unavailable.]`); under `score` it goes through.
- Every checked result is marked `response_metadata["guardrails"] = {"stage": "tool", ...}`.
  That marker is the provenance record for tool output (see [Limitations](#limitations)).
- It covers every tool, including MCP, JDBC, `read_file` and A2A remote agents, and subagent
  answers: deepagents' `task` tool returns a `Command`, and the tool message inside it is
  checked. A forked subagent's own tool results are checked too. A general-purpose subagent's
  own tool results aren't, because that subagent doesn't get this middleware, but its answer is.
- Results with no text (images) aren't checked.
- Streaming: the check finishes before the result is emitted, so what streams is the checked
  text.
- Latency: the check runs once per tool result, and parallel tool calls are checked
  concurrently. A `token_count` guard (tiktoken) took about 2 ms for a result of 50 to 2,000
  words and 4 ms at 20,000 words. Five parallel results took 11 ms together. An LLM-judge
  guard adds one judge call per tool result, which costs far more than the token count.
- The pipeline is built at startup like the main one, with a credential check
  (`GET /account/info/`) when its guards need DataRobot. Nothing is built without
  `guardrails.tool_moderation`.

### Reporting and telemetry

- Each stage's guard metrics go out as a `CUSTOM` AG-UI event named `datarobot_moderations`.
  Chat completions merges them into a `datarobot_moderations` field.

Guards report what they do in logs and spans.

- `report` guards change nothing.
- Every evaluation logs one INFO line, `guardrails <stage>: <action> in <latency>s {<guard metrics>}`,
  on the run's `invoke_agent` span. A guard metric can be text (a PII guard's anonymized output).
  An unavailable stage logs a WARNING instead,
  `guardrails <stage>: unavailable (<why>) after <n> tries`.
- The moderations library logs `<stage> stage: <passed|blocked|replaced> (<n> guards) in <latency>s`
  inside each `datarobot.moderation.evaluate_*` span.
- The current span gets `guardrails.prompt.outcome`, `guardrails.response.outcome` and, for the
  tool stage, `guardrails.tool.outcome`: `pass`, `block`, `replace` or `unavailable`. That is
  the run's `invoke_agent` span: GenAI spans are never current, so with several tool calls the
  last tool outcome wins. Each evaluation also adds a `guardrails.outcome` event with
  `guardrails.stage` and `guardrails.outcome` (and `gen_ai.tool.name` and `gen_ai.tool.call.id`
  for the tool stage), so every tool call's outcome is kept. Tool-stage
  log lines read `guardrails tool: ...`.
- The moderations library adds a `DataRobot Guard: <name>` span per guard, with
  `datarobot.moderation.guard.*` attributes and guard violations, under `invoke_agent`.

Metrics go out as OTel metrics (`datarobot.moderations.*`), one row per request as in the
library's full pipeline. Nothing goes to a deployment's custom metrics. They go out only when
both of these hold:

- `OTEL_EXPORTER_OTLP_ENDPOINT` is set, so the library records them. Workload API sets it. The app
  exports there unless `DATAROBOT_OTEL_ENDPOINT` is set ([Telemetry](../../docs/reference/telemetry.md#where-it-goes)).
- `OTEL_METRICS_ENABLED` is on, so the app's meter provider exists to export them.

The startup log line says which: `guard metrics on`, or `off` and why.

- Each stage reports its latency and input count.
- Per request: each guard's score and enforced count, blocked prompts and responses, and the
  violation count. A blocked prompt ends the request; otherwise the prompt waits for the
  response, across an approval too. Each tool result is its own row.
- The library's `StageMetricsReporter` exports in the background. Failures log a WARNING on
  `moderations.stage_metrics`: `Guard metrics not reported: <error type>` or `Guard metrics not
  exported` (with traceback).
- A run resumed on another replica is reported as two rows: the answer there, the prompt on the
  first replica at the thread's next prompt (or once 1,000 threads wait).
- The tool stage runs through the prompt stage, so tool results count in `total_prompts` and
  `blocked_prompts`, alongside the user's prompts.
- With mid-stream checks (`streaming_character_threshold`), each check counts in
  `total_responses` and the response latency, but only the final verdict is in the row.
- A fail-closed block that the plugin passes (a failing `report` guard under `timeout_action:
  block`) is not counted as blocked.
- At shutdown, prompts still waiting are reported alone, and exports get 5 seconds to finish.

### Unavailable

"Unavailable" means the guards gave no verdict. It is its own outcome, never a block or a pass.
A stage is unavailable when:

- its deadline, `timeout_sec + 1` seconds, fires;
- the moderations library raises; or
- a guard that enforces (`block` or `replace`) left no score. A failing `report` guard changes
  nothing.

The library gets the config's `timeout_action` unchanged:

- `score`: a failed guard lets the input through, leaving no score. The library sets no guard
  deadline, so the plugin's deadline applies.
- `block`: the library cuts guards off at `timeout_sec` and blocks fail-closed. The plugin
  treats a block from a guard with no score as unavailable; a scored guard's block stays a block.

An unavailable stage is retried twice, 1 and then 2 seconds apart. If it is still
unavailable, the config's `timeout_action` decides:

- `block`: an unchecked prompt ends the run, is withheld as a blocked
  one is, and the reply says moderation was unavailable. An unchecked answer is replaced with
  a message saying so. An unchecked tool result is withheld.
- `score` (the library's default, and `workflow.yaml`'s): the run goes ahead.

Every case marks the message `response_metadata["guardrails"]["action"] = "unavailable"`, so a
caller can tell it from a policy block. A real block at the prompt stage wins over an
unavailable one. The library's inner guard tasks aren't cancelled when the deadline fires, and
no deadline interrupts synchronous work (tiktoken, rouge) while it runs.

### Startup

The plugin checks its setup when the app starts.

- The pipeline is built once, at startup, with `DATAROBOT_ENDPOINT` and `DATAROBOT_API_TOKEN`.
  Judge calls use the service token, not the user's.
- When a configured guard needs DataRobot, the library checks the credentials with a synchronous
  `GET {DATAROBOT_ENDPOINT}/account/info/` (10-second timeout). With no network or a bad token,
  startup waits up to 10 seconds and then fails, as for a bad config. Local-only guards, including
  the shipped token-count config, skip this check.
- `token_count` guards need tiktoken's `cl100k_base`. The image holds it, and `task install`
  loads it into `.cache/tiktoken` (`TIKTOKEN_CACHE_DIR`), so no run downloads it. Without it,
  `token_count` guards are unavailable, with a startup warning.

### Cost and order

Moderation adds checkpoints and runs at a fixed place in the middleware.

- `before_agent` and `after_agent` are a graph step each: one extra checkpoint (2 Memory Service
  appends) per stage per run, even when every guard passes.
- Forked subagents (`mode: "fork"`) inherit the middleware, but both hooks do nothing inside a
  subgraph.
- Guardrails must be last in `PLUGINS`, so its guards wrap every other plugin's middleware. The
  app fails at startup otherwise.
- Profile middleware comes after plugin middleware, so a profile `after_agent` hook runs before
  the response guards.

## Local check

Needs `DATAROBOT_ENDPOINT` and `DATAROBOT_API_TOKEN` for the startup check. `--normal` also calls
the LLM Gateway.

```bash
PLUGINS=guardrails uv run uvicorn backend.main:app --port 8765
uv run python -m tests.plugins.guardrails.smoke http://localhost:8765 --normal
```

## Limitations

Keep these limits in mind when you use the plugin.

- Judges see the latest user message and the final answer only, not the tool calls in between:
  the plugin passes no agent trajectory (`pipeline_interactions`). The tool stage sees each
  tool result on its own.
- Untrusted content isn't labelled for the model. Tool output is
  compacted (deepagents moves large results to `/large_tool_results/`) and, with
  `guardrails.tool_moderation` set, gated by the tool stage. The only label is the
  `response_metadata["guardrails"]` marker on each checked result, which no model or guard
  reads. In-band delimiters (`<untrusted>...</untrusted>` plus a system-prompt line) were left
  out: they cost tokens on every result, the model can copy the tags into its output, and they
  are a prompt-level defence, which isn't enough on its own. Tracking taint across
  steps needs a design of its own.
- The held final answer reaches the client all at once, after the response guards ran. With
  `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` on, the original text is still on the
  `chat` span.
- A prompt-stage `replace` or `block` rewrites the stored user message, so the chat shows the
  original text only until the closing `MESSAGES_SNAPSHOT` arrives.
