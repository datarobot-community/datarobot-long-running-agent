# Replay safety

When a run stops partway through a tool call, because the process was killed or a replica was
replaced, the call can run again later. The backend makes that safe for tools that declare it,
or at least visible (`backend/server/replay_safety.py`). It is always on, and costs nothing until
a tool declares itself unsafe.

**What it guarantees: at-least-once with detection, not exactly-once.** A tool call that may
already have run is detected and, for a tool marked unsafe, isn't run again without asking the
user. Exactly-once in effect needs the downstream system to honour the tool call's
[idempotency key](../guides/customizing.md#idempotency-key). The template can't give that on its
own.

## How a call gets re-run

A tool call can run again in two ways:

1. **Resume with no new input** (`ainvoke(None)` on the thread, as a worker resuming a killed
   run would). LangGraph re-runs the **same** tool call, with the same tool call id, from the
   top. Without replay safety, a tool that sent an email before the kill sends it again.
2. **A new user message on the same thread** (what the chat UI does after a crash). Nothing is
   re-run. deepagents answers the unfinished call with "did not complete", and the model may
   call the tool again under a **new** tool call id.

A tool that pauses itself, for example for a credential mid-call, also re-runs from the top on
resume. Pauses that happen before the tool starts (`requires_credential`, tool approval) are
harmless.

## Declaring a tool

A tool declares itself in LangChain's own tool metadata. There is no new base type.

```python
@tool
async def send_email(to: str, body: str, runtime: ToolRuntime[RunContext]) -> str:
    """Send an email."""
    key = runtime.context.idempotency_key(runtime.tool_call_id)
    await mail.send(to, body, headers={"Idempotency-Key": key})
    return "sent"


send_email.metadata = {**(send_email.metadata or {}), "replay_safe": False}
```

| Declaration | Recorded | Retried on a transient error | On replay with an unknown outcome |
|---|---|---|---|
| `replay_safe: False` | Yes | No | Asks the user |
| `replay_safe: True` | No | Yes, up to 2 times | Runs again |
| Not declared | No | No | Runs again |

## Idempotency keys

A tool gets its key from the run context
([Idempotency key](../guides/customizing.md#idempotency-key)), and passes it to the downstream
system: an `Idempotency-Key` header, a client request id, a dedupe column. It is the same on
every replay of the same call and on every retry, because the checkpoint keeps the tool call id.

Replay safety keys its own records with its own key: a hash of the caller's scope, the thread id,
the tool call id and the tool name (32 hex characters). It also puts that key on
`runtime.config["metadata"]["idempotency_key"]`, not in an injected tool argument, because
LangGraph strips those from the call before the tool runs.

**Limit:** on path 2 above, the model's new call gets a new key
([Limitations](../reference/limitations.md#core)).

### MCP and A2A

The key isn't passed on to MCP or A2A calls today, because no remote side we use reads it.
Where a remote can, carry it like this:

- **MCP:** in the request's `params._meta`, for example
  `{"io.datarobot/idempotency-key": "<key>"}`. The MCP spec reserves `_meta` for this kind of
  metadata.
- **A2A:** derive the message's `message_id` from the key instead of a random UUID, so a server
  that dedupes on message id sees the same id on replay.

## What happens on replay

For a recorded call, replay safety writes an **intent** before the tool runs (tool, key, a hash of
the arguments) and an **outcome** after it (`ok`, `error` or `paused`), copied onto the intent. A text
result of up to 8,000 characters that fits one document (15,000 characters of JSON) is stored just before
the outcome. The arguments are never stored here. On a replay it reads them:

| Found | Path 1 (same call re-run) | Path 2 (new message) |
|---|---|---|
| No intent | Never started: record and run | deepagents' "did not complete" text stands |
| Intent with other arguments | Idempotency conflict: not run, the model gets an error | n/a |
| Outcome with a result | The recorded result is returned, the tool isn't run | The model reads the recorded result |
| Outcome `paused` (the tool paused itself) | Runs again, with the outcome set to `resumed` first | deepagents' text stands |
| Outcome `resumed` (stopped, or raised, in a run that followed the user's answer), unsafe tool | Not run again: the model is told to ask the user. A card can't ask here, because LangGraph would answer it with the earlier answer | The model reads "started, outcome unknown, not safe to repeat: ask the user", with the key |
| Outcome `ok` or `error` without a result (too long, not text or missing), unsafe tool | Not run again: the model is told it finished but its result wasn't kept | The model reads "finished, result not kept", with the key |
| Intent, no outcome (or the tool raised), unsafe tool | Asks the user on the tool-approval card: approve runs it with the same key, reject skips it | The model reads "started, outcome unknown, not safe to repeat: ask the user", with the key |

On path 2 only the model request changes. The saved history keeps deepagents' text.

If the intent can't be written, or on a replay the record can't be read or `resumed` can't be written,
an unsafe tool isn't run (the model is told to say so), because a later replay couldn't be detected. If the
outcome can't be written, it is only logged.

## Retries

A call to a tool declared `replay_safe: True` is retried up to 2 times, with backoff (about 1 s,
then 2 s), on transient errors only: connection errors, timeouts, and HTTP 429 or 5xx. Every
attempt uses the same key, and one intent and one outcome cover them all. Interrupts and
credential prompts are never retried. Unsafe and undeclared tools are never retried.

Model calls aren't retried here. `ResilientChatOpenAI` already retries 5xx, 429 and connection
errors at the client (`LLM_MAX_RETRIES`). Retrying a stream that failed midway would repeat
tokens the user has already seen.

## Cost

Memory Service calls per tool call, measured in `tests/backend/server/test_replay_safety.py`:

| Recorded call (unsafe tool) | Other call | Replay of a recorded call |
|---|---|---|
| 5 | 0 | 1–3 reads, plus the writes if it runs |

The calls are sequential and on the tool's path, so each recorded call adds about five
Memory Service round trips, and resuming one that paused itself eleven. Path 2 adds 1–3 reads per
unfinished call, once per process.

## Storage

Records are `DocStore` documents in the caller's scope, with the key as doc id: `<key>` and `<key>:out` in the
`replay` namespace, and `<key>` in `tool_io` for the result. The Memory Service has no expiry, so
they grow by up to three documents per recorded call. To purge, delete both namespaces'
documents per scope. Keeping them only as long as a run could be resumed is a platform concern.

## Not covered

- Subagents. Replay safety comes after the plugins' middleware, which isn't installed on
  subagent graphs: declarative and general-purpose subagents get only the base middleware, and a
  `CompiledSubAgent` builds its own graph. Tool calls made inside one get no key, no record and no ask. Forked subagents
  (`mode: "fork"`) inherit the main agent's middleware, so they are covered.
- Resuming killed runs is the platform's job. Replay safety makes the resume safe, it doesn't
  start one.
