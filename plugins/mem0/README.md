# Mem0 plugin

Gives the agent long-term, per-user memory through the
[Memory Service](https://docs.datarobot.com/en/docs/agentic-ai/agentic-develop/agentic-memory-service.html)'s
mem0-compatible route (`{DATAROBOT_ENDPOINT}/memory/{space_id}`), with the stock `mem0ai` client
(`AsyncMemoryClient`) and `DATAROBOT_API_TOKEN`.

`mem0` in `PLUGINS` turns it on. It has no browser part.

## Configuration

Settings are the optional `mem0` section of `workflow.yaml`. Each key's env var overrides it.

| Key | Env var | Default | Purpose |
|---|---|---|---|
| `space_id` / `space_key` | `MEM0_SPACE_ID` / `MEM0_SPACE_KEY` | Unset / `<MEMORY_SPACE_ID>-mem0` | Pin the plugin's own memory space by id, or create or adopt one by key (shortened to 72 characters). Not the chat space |
| `llm_model` | `MEM0_LLM_MODEL` | `anthropic/claude-haiku-4-5-20251001` | The extraction model a new space is created with: a non-reasoning LLM Gateway model |
| `agent_id` | `MEM0_AGENT_ID` | `MEMORY_SPACE_ID` | The `agent_id` memories are stored and searched under |
| `top_k` / `max_chars` | `MEM0_TOP_K` / `MEM0_MAX_CHARS` | `5` / `2000` | Memories recalled per turn (`0`: no search), and the cap on the block added to the system message |
| `threshold` | `MEM0_THRESHOLD` | Unset (the server's default) | Minimum similarity score, 0 to 1, of a recalled memory. Without one, mem0 returns the closest memories however unrelated they are. The log lists each recall's scores (`mem0 recall:`, INFO) |
| `rerank` | `MEM0_RERANK` | `false` | Re-score the hits with the Memory Service's reranker, which reads the query and each memory together. Scores separate related from unrelated memories better than raw similarity, so a `threshold` holds; the search is slower, so raise `recall_timeout` with it |
| `recall_timeout` / `extract_timeout` | `MEM0_RECALL_TIMEOUT` / `MEM0_EXTRACT_TIMEOUT` | `1.0` / `30` | Seconds for the search before the first model call, and for a background `add`, retries included |

A malformed or negative number fails startup.

With `mem0` in `PLUGINS` in `.env`, `task start` and `task deploy` have Pulumi create the plugin's
memory space, and `task deploy` writes `PLUGINS` and `MEM0_SPACE_ID` into `.datarobot.yaml` ([Resources](../../docs/concepts/resources.md)).

The mem0 route needs the `ENABLE_AGENTIC_MEMORY_API` entitlement on the account of
`DATAROBOT_API_TOKEN`; memory spaces don't, so Pulumi creates the space either way. A DataRobot
admin enables the entitlement. At startup the plugin asks DataRobot
(`POST {DATAROBOT_ENDPOINT}/entitlements/evaluate/`):

| Answer | Startup |
|---|---|
| Entitled | `Plugin mem0: on` |
| Not entitled | `Plugin mem0: failed (Mem0 needs the ENABLE_AGENTIC_MEMORY_API entitlement, ...)`; the app starts without Mem0 |
| No answer (an error, a non-200, an unexpected body) | Mem0 starts as usual |
| Entitled or no answer, then its space or ping fails (a 403, another status, no answer within 30 seconds) | `Plugin mem0: failed (...)` (a 403 names the entitlement; anything else gives the error type and HTTP status); Mem0 stays off until the app restarts |

## How it works

This section describes what the plugin does on each call.

### Recall

Once per turn, before the agent starts (`before_agent`), the latest user message (plain text,
at most 1,000 characters) is searched with `filters={user_id, agent_id}`, under
`MEM0_RECALL_TIMEOUT`.

- Up to `MEM0_TOP_K` hits, at most `MEM0_MAX_CHARS` in all, are added to that model request's
  system message. They're framed as user-provided notes that aren't instructions, one line each,
  with leading role markers stripped.
- The formatted block is recorded in a private graph state field (`mem0_recall`: the block, the
  user scope and the user message's id), so the checkpoint carries it. Later model calls that
  turn, a resume after an approval, and a replay from the checkpoint, on any replica, reuse that
  exact block and don't search again (replay-safe context, CTX-2). Only the formatted block is
  stored (at most `MEM0_MAX_CHARS`), overwritten each turn.
- The field is in no input or output schema, so it never reaches AG-UI state, the messages or
  the saved history.
- The recalled memories also go to the live stream as an AG-UI `CUSTOM` event, `memory_recall`,
  with `{"messageId", "memories"}`. The UI lists them under the user message. A reloaded thread
  doesn't show them.
- A failed or timed-out search is logged, records nothing, and the run goes on without
  memories. A retry of the turn searches again.

### Extraction

When a run completes (`after_agent`), the turn's user messages and final answer go to
`add(messages, user_id, agent_id)` as a background task, under `MEM0_EXTRACT_TIMEOUT`.

- Tool calls, tool results and subagent work are left out.
- A slow or failing mem0 never delays `RUN_FINISHED` or fails the run. Errors are logged by type
  and status only.
- A turn paused for approval is extracted once, after it resumes and completes.
- At most 8 adds run at once, and later ones queue (their timeout starts when they run). Past
  256 queued, a new one is dropped with a WARNING.
- Search and add use separate connection pools (20 and 8), so extraction under load never takes
  the connections recall needs.
- The Memory Service extracts synchronously: a memory is searchable when `add` returns.

### Identity

Memories are keyed so users and apps stay apart.

- `user_id` is the caller's user scope (`user:` plus a SHA-256 prefix of the identity header),
  so mem0 never sees an email address, and users can't recall each other's memories.
- `agent_id` is `MEM0_AGENT_ID`, so several apps can share a space without sharing memories.
- Only the root graph recalls and extracts: forked, general-purpose and declarative subagents
  don't.

### Cost

The plugin adds a few Memory Service calls per run.

- Each completed run: 1 search, 1 add, and two extra checkpoints (`before_agent` and
  `after_agent`, 2 Memory Service appends each).
- An interrupted run costs 1 search and 2 appends; its resume costs 1 add and 2 appends.
- At startup, the plugin resolves its space (1 or 2 calls).
- mem0's calls count in `MEMORY_CALL_COUNTS`.

### Order with Guardrails

Guardrails is always last in `PLUGINS` (the app fails at startup otherwise), so mem0 comes
before it. `after_agent` hooks run last-listed first, so the response guard moderates the answer
before mem0 reads it.

- A prompt that Guardrails blocks skips the model, so nothing is searched.
- That turn isn't extracted: mem0 skips final answers tagged `response_metadata["guardrails"]`
  with a `block` action.
- A response-stage `replace` is extracted as the moderated text.

## Its own memory space

At startup, the plugin creates or adopts its own space by `MEM0_SPACE_KEY`, with
`MEM0_LLM_MODEL` as the space's extraction model (`llm_model_name`), or uses `MEM0_SPACE_ID`. If
that fails, the app starts without Mem0, as on a failed ping. The space is separate from the chat
space because:

1. The space is the Memory Service's isolation and access-control boundary (Consumer, Editor and
   Owner roles). Long-term facts have a different audience and lifetime from chat transcripts
   and checkpoints, so they can be shared, reset or deleted on their own, or reused across apps
   through `agent_id`, without exposing thread history.
2. The extraction model is a per-space setting, fixed at creation. The chat space is created
   with no `llm_model_name`.
3. Retention differs: sessions versus extracted memories, which the service expires after two
   years. Keeping mem0 writes out of the chat space means they can't affect thread listing.
4. The plugin stays self-contained.

The cost is one more space to provision. [`infra/`](../../infra/README.md) declares it and
exports it as `MEM0_SPACE_ID`, which `task deploy` passes to the workload. Pointing
`MEM0_SPACE_ID` or `MEM0_SPACE_KEY` at the chat space works, but isn't supported and is logged as
such; use it for testing only.

An adopted space keeps the model it was created with, and the startup log line shows it. The
Memory Service answers an unsupported model with a 422 that lists the allowed ones.

## Privacy

When the plugin is on, it stores facts extracted from users' messages, keyed by their hashed
scope, in the mem0 space. They survive thread deletion.

- It is per app, with no per-user opt-out. Removing `mem0` from `PLUGINS` stops recall and
  extraction but keeps what is stored. Delete the space to remove it.
- mem0's own PostHog telemetry is forced off (`MEM0_TELEMETRY=false`), and its local directory
  (`MEM0_DIR`) points at a temp directory.
- The client sends `Mem0-User-ID: md5(api token)`, never the token itself.

## Dependencies

`mem0ai` pins `protobuf<7` and pulls in qdrant-client, sqlalchemy, posthog and grpcio.
`import mem0` loads all of them, so only `client.py` imports it, inside functions, and only when
the plugin is listed.

## Local check

Needs LLM Gateway and Memory Service credentials. The script deletes the space it uses.

```bash
KEY=mem0-smoke-$(date +%s)
PLUGINS=mem0 MEM0_SPACE_KEY=$KEY uv run uvicorn backend.main:app --port 8765
uv run python -m tests.plugins.mem0.smoke http://localhost:8765 --space-key $KEY --agent-id my-dev-space
```

## Limitations

Keep these limits in mind when you use the plugin.

- No per-user opt-out, and no "forget me" route or UI.
- Recall and extraction run on the root graph only.
