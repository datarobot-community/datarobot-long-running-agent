# Limitations

## Core

These limitations apply to the base app.

- With [workload identity](../concepts/workload-identity.md), PlatformOAuth and the plugins read
  the token once, at startup: restart the workload within the token's 7 days. A memory space
  `task deploy` created as you answers 404 to the workload's token.
- Only the checkpointer's async API is durable. The graph always runs async, and the inherited
  sync methods touch only the in-process cache.
- A tool call's [idempotency key](../guides/customizing.md#idempotency-key) is the same on a
  replay of that call, not when the model calls the tool again (after a crash and a new user
  message, or after the tool returned an error). The new call has a new tool call id, so a
  downstream system that dedupes on the key applies the effect again. Keying on the arguments
  instead would make two intended identical calls collide.
- Tool calls get new idempotency keys when a step's checkpoint never lands. Durability is
  `async`: a step's checkpoint is written while the next step runs, so if the Memory Service
  fails or the pod dies before it lands, every tool call made meanwhile ran under a tool call id
  that was never saved, and the next request re-runs the model step, with new ids and keys. A run
  that keeps going through a Memory Service outage runs all its tool calls this way, and the
  failed writes surface only when the run ends.
- The checkpoint log relies on Memory Service event listing being append-only and ordered by
  sequence. The app never patches or deletes individual records.
- Two runs write the same thread at once only in the cases listed under
  [Runs and replicas](#runs-and-replicas). LangGraph assumes one active run per thread, as with
  any checkpointer.
- deepagents' built-in filesystem lives in graph state (`StateBackend`), so files are stored with
  the checkpoints.
- Model, Memory Service and mem0 memory calls ignore `HTTP(S)_PROXY` and `NO_PROXY`: their clients pass
  their own transports.
- Model calls without streaming have no first-token watchdog, only `LLM_STREAM_TIMEOUT` and the SDK
  retries. The AG-UI path always streams.
- The internals of `AsyncSubAgent` subagents, which run out of process, aren't traced or
  counted in `gen_ai.client.token.usage`: only `execute_tool task` shows.
- No GenAI span is current while its call runs, so what plugin code adds to the current span
  during a model or tool call lands on `invoke_agent`: guardrails' `guardrails.tool.outcome`
  attribute (the last tool call's wins; each call's `guardrails.outcome` event, with the
  tool's name and call id, is kept), the moderation library's guard spans, A2A's `a2a.remote_cancel` event, and the link mem0's background
  jobs take.
- The general-purpose subagent gets no base middleware (reviewer edits, credential pauses)
  when the model's harness profile sets `excluded_middleware`, or sets both
  `base_system_prompt` and a general-purpose `system_prompt`. The app then leaves that
  subagent to deepagents and logs it at startup.
- After a reload, subagent attribution is best effort. A subagent message that the AG-UI
  snapshot doesn't carry, such as the tool call a subagent made before an approval, is shown from
  what is stored. A stored run whose parent tool call is gone is dropped.

## Runs and replicas

- A thread stays busy (409) for 45 seconds after its run's replica dies.
- A replica that can't refresh its run's record for 45 seconds loses the thread to the next run;
  the first run's writes aren't fenced.
- Nothing restarts a run. One stopped by a rollout reads `interrupted`, one whose process was
  killed reads `stale`; both continue only when the thread gets its next message.
- A rollout drops the model or tool call in flight. A2A tasks are stopped up to 20 seconds
  later than AG-UI runs and are recorded `canceled`.
- Only a thread's latest run keeps its event log.
- Resuming a stream from event N still reads the run's log from its start, then skips.
- `STORAGE` has one implementation, the Memory Service ([Storage](../concepts/storage.md)).

## Plugins

Each plugin's README lists its own limitations:

- [A2A](../../plugins/a2a/README.md#limitations)
- [Git repos](../../plugins/git_repos/README.md#limitations)
- [Global MCP](../../plugins/mcp/README.md#limitations)
- [Guardrails](../../plugins/guardrails/README.md#limitations)
- [JDBC](../../plugins/jdbc/README.md#limitations)
- [Mem0](../../plugins/mem0/README.md#limitations)
- [OAuth](../../plugins/oauth/README.md#limitations)
- [Run limits](../../plugins/run_limits/README.md#limitations)
