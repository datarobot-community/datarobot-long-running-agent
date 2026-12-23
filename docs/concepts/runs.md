# Run record

Every run is recorded on its thread before the agent starts, and the record is kept current
until the run ends. A reader can tell a paused run from a finished, failed or dead one without
replaying the checkpoint. The code is in `backend/platform/threads.py` (`start_run`,
`run_status`), `backend/server/runs.py` and `backend/server/run_version.py`.

AG-UI and A2A runs are both recorded, because every transport goes through `AgentRunner.run`.
An A2A run is on the thread named by its `contextId`.

## What is recorded

The record is the thread's `ThreadSession` metadata (see
[Memory Service layout](architecture.md#memory-service-layout)). It holds the thread's latest
run only. The next run on the thread overwrites it.

| Field | Meaning |
|---|---|
| `status` | `running`, `paused`, `completed`, `error`, `cancelled` or `interrupted`. Readers also see `stale` (below) |
| `run_id` | The AG-UI run id |
| `owner` | The caller's user scope, the boundary the thread is keyed by. No user id or email |
| `started_at` / `heartbeat_at` / `finished_at` | UTC ISO timestamps |
| `interrupt_ids` | The ids of the pending approvals, when `paused`: why the run is parked. The route below returns the approvals as `interrupt`, `null` while a run is `running` or when they can't be read |
| `resumed` | For a resume, the answers it carried: `interruptId` and `status` |
| `error_type` | For `error`, the error code or exception type. Never the message |
| `agent_version` | The [agent version](agent-version.md) the run started under |
| `version_mismatch` | `{from, to}` when the run resumed a thread paused under another version |
| `trace_origin` | The W3C `traceparent` of the first run since the thread last finished, kept across pauses, so a resume's trace links back to it ([Telemetry](../reference/telemetry.md#runs-that-pause-and-resume)). Empty with tracing off |

The run's new user message is posted as a `ThreadMessage` event at submission, so the input is
durable before the first checkpoint. The end-of-run history save matches it by id and doesn't
write it twice. If the start write fails, the run ends with `RUN_ERROR` code `RUN_RECORD_FAILED`
and the agent never runs.

## Statuses

- `running`: written at submission.
- `paused` / `completed`: written by the history save at the end of the run.
- `error`: the run yielded `RUN_ERROR` or raised.
- `cancelled`: the run stopped without either: it was cancelled, or a chat-completions client
  disconnected. The write is shielded from the cancellation.
- `interrupted`: the server shut down under the run (a rollout). The checkpoint holds every
  finished step, so the next message on the thread carries on from there. See [Shutdown](live-runs.md#shutdown).
- `stale`: derived when read, never stored. A `running` record whose `heartbeat_at` is more than
  45 seconds old. While a run is live, the runner refreshes `heartbeat_at` every 5 seconds.

`stale` means the process stopped refreshing the record, most likely because it was killed. It
doesn't mean the run made no progress. Only the thread's next message acts on it: its run takes
the thread over.

## Reading it

- `GET /api/threads/{id}/run` returns the record, for the caller's own threads only (404
  otherwise). Poll it for a run's status. No webhook or push is needed.
- `GET /api/threads` includes `status` in each entry, at no extra Memory Service call.
- A2A clients keep using `tasks/get`.

## Live runs

A run outlives its request, can be streamed from any replica, and is stopped cleanly on a
rollout: see [Live runs](live-runs.md).

## Cost

Measured with `MEMORY_CALL_COUNTS` against the in-memory fake (`test_run_record.py` pins these):

| Run | Calls before | Calls after |
|---|---|---|
| New thread | 15 | 24 |
| Follow-up | 16 | 24 |
| Follow-up that pauses | 15 | 22 |
| Resume (deny) | 11 | 19 |

Of these, the record costs 2 to 4 calls and the [event log](live-runs.md#event-log) 3 or 4. Add one
batch per second while the run streams, one PATCH every 5 seconds for the heartbeat, and one when
a run ends in `error`, `cancelled` or `interrupted`.

## What it doesn't do

These parts stay with the platform:

- Detecting a crashed run as it happens, and acting on it: there is no sweeper, re-dispatch or
  timeout. A killed run reads `stale` until the thread runs again.
- Resuming without a caller, or acting for the recorded `owner` without one.
- Running a paused run on the agent version it started under. The template only detects the
  change.
- Retention. The record lives as long as the thread and is deleted with it. There is no TTL
  or legal hold, and earlier runs on a thread aren't kept.
