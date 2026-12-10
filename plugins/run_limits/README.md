# Run limits plugin

Puts ceilings on each run, so a run that goes wrong stops itself: tokens, model calls, tool
calls, active wall-clock, subagent fan-out and pauses for a human. It covers the template's half
of v7 BUD-3, BUD-4, DEL-5, GOV-3 and HIT-5. Cost ceilings and tree-wide budgets stay with the
platform (see [What stays with the platform](#what-stays-with-the-platform)).

`run_limits` in `PLUGINS` turns it on. It has no browser part.

## Configuration

The `run_limits` section of `workflow.yaml` is the plugin's only setting. Without it, the defaults
below apply. Keys you set override those; the rest keep their defaults. Env overrides one key:
`RUN_LIMITS_TOKENS` for `tokens`. An unknown key, a value
that isn't a number, or a value that isn't positive fails startup.

```yaml
run_limits:
  tokens: 500000
  minutes: 20
```

| Key | Default | Counts |
|---|---|---|
| `tokens` | 1000000 | `usage_metadata.total_tokens` of every model response, in the main agent and its subagents |
| `model_calls` | 150 | Model calls, in the main agent and its subagents |
| `tool_calls` | 300 | Tool calls the model asks for, in the main agent and its subagents. A `task` call counts once, plus whatever runs inside it |
| `minutes` | 30 | Active wall-clock. Time paused for a human doesn't count |
| `parallel_subagents` | 5 | `task` calls run from one model turn. The rest are refused |
| `interrupts` | 10 | Pauses for a human in one run |

The defaults are meant never to stop a normal chat. The E2E tests (`task e2e`) finish well
inside them: their longest turn, the delegated one, takes 4 model calls.

## How it works

`RunLimitsMiddleware` counts each run's spend in graph state, and stops the run at a ceiling.

### A run

A run starts with a new user message and lasts until the final answer, across any number of
pauses for a human. A resume after an approval or a credential prompt is the same run, so its
counters carry on. The next user message starts a new run with a fresh budget.

### Counters in state

The counters live in a private state key, `run_limits`. It is checkpointed but in no input or
output schema, so neither a client nor the AG-UI state sees it. A run resumed on any replica
continues with what it has left (v7 BUD-4). Its reducer adds deltas, so parallel `task` calls
can each report their own spend in the same step.

### Stopping

The ceilings are checked before each model call. When one is reached, the model isn't called,
and the run ends with an ordinary assistant reply and `RUN_FINISHED`:

```text
Stopped: this run reached its model-call limit (150). Say *continue* to carry on.
```

- The reply carries `response_metadata["run_limits"] = {"limit": "model_calls", "used": 150, "max": 150}`,
  so a caller can tell it from a normal answer. The server logs a WARNING,
  `Run limits: stopping the run at its model_calls limit (150 of 150)`.
- The reply isn't streamed as text events. It arrives in the closing `MESSAGES_SNAPSHOT`, and the
  saved history and a reload hold it.
- "Continue" is a new run with a fresh budget, so a person decides whether to spend more.
- Nothing cancels a call in flight. A model call or tool that is running finishes, and the run
  stops at the next check. `LLM_STREAM_TIMEOUT` and the tool timeouts bound a single call.

### Wall-clock

`minutes` counts the time between boundaries (the run's start, each model call's start and end)
within one invocation of the graph. The first boundary after a resume starts a new segment, so
time paused for a human never counts.

### Subagents

Plugin middleware doesn't run inside declarative or general-purpose subagents. While a `task`
call runs, the plugin instead attaches a LangChain callback handler that every model call
inside the subagent picks up, at any depth. That includes forks, in-process `CompiledSubAgent`
graphs, and summarization's own model calls.

- The handler counts the same way as the main agent.
- Before each subagent model call, it checks the ceilings against the run's counters when the
  `task` call started plus the subagent's own spend. Past one, it aborts the subagent. The
  `task` call returns an error result, such as `Subagent stopped: this run reached its model-call limit (150).`,
  and the main agent stops at its next check.
- The subagent's spend reaches state with the `task` result.

### Fan-out and depth

Two checks keep the agent graph to what was declared (v7 DEL-5, GOV-3).

- **Fan-out:** only the first `parallel_subagents` `task` calls of one model turn run. The rest
  get an error result asking the model to run them once the others finish. A refused call runs
  nothing and doesn't stop the run. Other tools in the same turn don't count.
- **Depth:** one level of delegation, with no setting. deepagents already gives declarative and
  general-purpose subagents no `task` tool, and forks refuse to recurse. The plugin also stops a
  subagent that brings its own `SubAgentMiddleware`: when its model is called while its own
  `task` tool runs, it is aborted, and its `task` call gets
  `Subagent stopped: it tried to delegate to another subagent...`. The run carries on.
- **Declared graph:** subagents are declared in the agent profile and checked at startup. A
  model can't add one at runtime, with or without this plugin.

### Interrupts

Each resume of a run adds 1 to `interrupts`. At the cap, the run stops at its next model call,
as at any ceiling (v7 HIT-5).

- A pause can't be refused before it is raised (approvals are raised after the model call), so
  the cap means "at most N pauses, then stop". The tools approved in the last pause still run.
- Approvals for several calls in one model turn are one pause, and parallel calls that each
  pause reach the chat as one pause too. Duplicate credential prompts in one pause (the same
  connection asked for by two parallel calls) aren't merged.
- Which tools may pause for a human is fixed at startup (`INTERRUPT_ON`, `requires_credential`),
  so a model can't widen it.

### Cost and order

The plugin adds no Memory Service calls of its own beyond the `run_limits` key in each
checkpoint. Its `before_agent` hook is one graph step, so one extra checkpoint per run. Forked
subagents inherit the middleware, but its hooks do nothing inside a subgraph: the `task`
handler counts a fork's spend instead.

## Local check

```bash
PLUGINS=run_limits uv run uvicorn backend.main:app --port 8765
task e2e   # passes as without the plugin
```

With `run_limits: {model_calls: 1}` in `workflow.yaml` too, every turn of the E2E tests ends with the "Stopped" reply after
its first model call, and the stored history shows it.

## What stays with the platform

The plugin enforces limits inside one run of one agent while the run executes. These stay with
the platform:

- **Cost.** Ceilings are in tokens, not money. Cost needs platform metering.
- **Tree-wide budgets.** Limits are per run. Caps across a tree of child runs, and depth and
  fan-out across remote A2A agents, need the platform's run tree (v7 DEL-1 to DEL-4).
- **Fail-closed metering.** If a model response carries no `usage_metadata`, its tokens count as
  0. The plugin can't refuse to run when metering is unavailable.
- **Runs nobody resumes.** A run parked for a human, or orphaned by a crash, uses no budget, and
  nothing here expires it. That needs a supervisor outside the request.
- **Who may interrupt whom.** Per-tree interrupt caps and routing questions to the right person
  (v7 HIT-2).

## Limitations

Keep these limits in mind when you use the plugin.

- A remote A2A agent's own spend isn't seen. Only its `task` call counts.
- A parallel sibling's spend isn't seen live. Each subagent checks against the run's counters
  when its `task` call started plus its own spend. The siblings are summed once they return, and
  the main agent stops at its next check.
- Spend inside a subagent before it pauses for a human is lost: it reaches state only with the
  `task` result.
- `tool_calls` counts the tool calls the model asks for, so a call a human rejects still counts.
- Clarifications aren't de-duplicated (v7 HIT-7). The template has no ask-the-user tool or
  clarification interrupt, so a model's question is an ordinary reply. An agent that adds one
  should record answers in state and check them before asking again. Approvals are already
  consumed once per pause.
- Reaching a ceiling stops the run. It doesn't pause for approval to continue.
