# Long-running agents

A long-running agent works for hours or days, pauses for people and credentials, and survives
restarts in between. This page says what the template does for that case, what you turn on,
and what it leaves to the platform. Each item links to the page that has the detail.

The short answer: a run can pause for as long as it needs and resume on any replica, and its
status, spend and replays are visible and bounded. Nothing runs a task without a caller. A run
outlives the request that started it, and only a request resumes it.

## What the template covers

These are always on:

- **Durable checkpoints.** Every step is saved to the Memory Service, so a paused run resumes
  on any replica, after a restart or a redeploy. The most a crash loses is about one step
  ([Checkpoints](checkpoints.md)).
- **Run record.** Each run's status (`running`, `paused`, `completed`, `error`, `cancelled`,
  `interrupted` by a rollout, or `stale` for a run whose process died), owner, pending approvals and agent version, kept on its
  thread. Poll `GET /api/threads/{id}/run` ([Run record](runs.md)).
- **Agent version check.** A run that resumes under a different prompt, tool set, model or
  plugin set is flagged, or refused with `RUN_VERSION_MISMATCH=refuse`
  ([Agent version](agent-version.md)).
- **Telemetry across pauses.** Park and resume metrics by reason, time spent parked, and a span
  link from each resume back to where the run started
  ([Runs that pause and resume](../reference/telemetry.md#runs-that-pause-and-resume)).
- **Credentials at resume.** Tokens are resolved when a tool needs them and never stored in
  checkpoints. A run that resumes after its grant expired asks the user to connect again
  ([Token lifetime](../guides/credentials.md#token-lifetime)). Tokens that came on a request
  are kept with the thread, encrypted, until the run is over, so a resume without them still has
  them ([Where the token lives](xaa.md#where-the-token-lives)).

Turn these on for unattended or long runs:

| To | Set | See |
|---|---|---|
| Stop a run that goes wrong: ceilings on tokens, model calls, tool calls, active time, subagent fan-out and pauses | `run_limits` in `PLUGINS` | [Run limits](../../plugins/run_limits/README.md) |
| Never act as the app when a user's own credential is missing | `STRICT_IDENTITY=true` | [Strict identity](../guides/credentials.md#strict-identity) |
| Refuse to resume a run under a changed agent | `RUN_VERSION_MISMATCH=refuse` | [Agent version](agent-version.md) |
| Check tool results before the model reads them, and withhold them when moderation is down | `guardrails` in `PLUGINS`, with `guardrails.tool_moderation` (and `timeout_action: block`) | [Guardrails](../../plugins/guardrails/README.md#tool-stage) |

With these off, the template adds no middleware and no Memory Service calls for them.
[Replay safety](replay-safety.md) is always on: idempotency keys, and an ask before re-running a
tool marked unsafe.

## What it leaves to the platform

The template is one workload serving requests. These need something outside it:

- **Workers and leases.** Nothing claims a run, starts one without a request, or picks up a
  run whose process died. A killed run reads `stale` until someone resumes it.
- **Wake-ups and timers.** A run can't schedule its own resume, and a paused run that nobody
  answers stays paused.
- **Cost budgets.** The `run_limits` plugin counts tokens and calls in one run. Money, budgets across a
  tree of runs and agents, and refusing to run when metering is down need platform metering.
- **Unattended identity.** Acting for a user who isn't present, delegated or task-scoped
  grants, and revoking them. Cancelling a run or disconnecting a provider revokes nothing
  ([Cancelling and disconnecting](../guides/credentials.md#cancelling-and-disconnecting)).
- **Sandboxed execution.** Tools run in the agent's process. Running untrusted code needs an
  isolated sandbox.
- **Retention.** Threads, checkpoints and replay records are kept until they are deleted.
  There is no expiry, retention class or legal hold.
- **Running a paused run on its old version.** The template detects a version change. Keeping
  the old version running for paused runs is a deployment concern.

## Known limitations

- A client that disconnects detaches and the run carries on. It can stream the run again
  from any replica, but only the replica running it can cancel it
  ([Live runs](live-runs.md)). A chat-completions run still ends with its request.
- A rollout stops live runs. They read `interrupted` and continue on the thread's next
  message ([Shutdown](live-runs.md#shutdown)).
- Two replicas resuming the same thread at the same moment can both write to it. Only one
  should resume a thread at a time.
- Subagents run inside their parent's run. They can't pause and wake the parent on their own,
  and `run_limits`, replay safety and some guardrails don't reach inside every kind of subagent
  (see each page).
- Tokens stay cached in each replica's memory for up to `CREDENTIAL_CACHE_SECONDS` (60 s)
  ([Token lifetime](../guides/credentials.md#token-lifetime)).
- Summarization of long conversations uses deepagents' defaults, which aren't settings
  ([Context window](../reference/configuration.md#context-window)).
- Content from tools and remote agents isn't labelled as untrusted for the model
  ([Guardrails limitations](../../plugins/guardrails/README.md#limitations)).
