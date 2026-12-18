# Live runs

What happens to a run while it is running: who can stream it, who can cancel it, and what a
rollout does to it. Its status is in the [run record](runs.md).

An AG-UI or A2A run outlives the request that started it. A client that disconnects only
detaches: the run carries on and its record shows how it ended. A chat-completions run still
ends with its request, because its wire has no id to come back with.

- `GET /api/threads/{id}/run/events` streams the thread's latest run: its AG-UI events from
  the start, then live until it ends. The chat UI does this when you reopen the thread. On
  the replica running the run the events come from memory. On any other replica, or after
  the run ended, they come from the run's event log in storage, about a second behind. A2A
  clients use `tasks/resubscribe` (`SubscribeToTask` in v1.0).
- `?after=N` on that route skips the first N events, for a client that already has them.
  Each SSE event's `id` is its index in the run, so `Last-Event-ID` works too.
- `POST /api/threads/{id}/run/cancel` stops it, from any replica ([Cancel](#cancel)). A body
  `{"run_id": ...}` stops only that run.
- `POST /generate/stream` on a thread with a run in progress gets 409, from any replica.

The code is in `backend/server/live.py` and `AgentRunner.stream`.

What works from which replica:

| | Replica running the run | Any other replica |
|---|---|---|
| Read the record, the history | ✅ | ✅ |
| Stream the run (`/run/events`) | ✅ from memory | ✅ from the event log, about 2s behind |
| Cancel, A2A `tasks/cancel` | ✅ | ✅ at the run's next heartbeat |
| 409 for a second run on the thread | ✅ | ✅ |
| A2A `tasks/resubscribe` | ✅ | ❌ |

## Event log

The runner writes every AG-UI event of a run to the run's log in storage, so the run can be
streamed from any replica, during the run and after it.

```mermaid
sequenceDiagram
  autonumber
  participant C as Client
  participant A as Replica A (runs the run)
  participant S as Storage
  participant B as Replica B
  C->>A: POST /generate/stream
  A-->>C: events (SSE, from memory)
  loop every 50 events or 1s
    A->>S: append events
  end
  Note over C,A: client disconnects, the run carries on
  C->>B: GET /api/threads/{id}/run/events
  B->>S: read events from the start
  B-->>C: replay
  loop every 1s while the record is running
    B->>S: read events after the cursor
    B-->>C: new events
  end
```

- Only the thread's latest run keeps its log. The next run deletes it; so does deleting the
  thread.
- A failed write is retried with the next batch, and a reader skips an event it already has.
  If storage stays down, at most 10,000 events wait; older ones are dropped.
- The replica running a run keeps its latest 2,000 events in memory. A reader further behind
  gets the log.

## When a stream drops

The chat UI continues a run whose stream broke (a network blip, a rollout): it asks for the
events after the ones it has, from whichever replica answers. Meanwhile it shows "Connection
lost. Reconnecting…". It gives up after 15 tries that bring nothing, about a minute.

The open thread is in the page URL (`#/t/<thread id>`), so a reload comes back to it and
follows its run again.

## How a run stops

Every stream ends with a final event. A run that ended without one gets a `RUN_ERROR` that
says why, and the UI shows it under the partial answer.

| What happened | Record | The user is told | What the user reads (`code`) |
|---|---|---|---|
| Rollout or Ctrl+C (SIGTERM, SIGINT) | `interrupted` | when the page reconnects, seconds | The server restarted while the agent was working. Send a message to continue. (`RUN_INTERRUPTED`) |
| Process killed (`kill -9`, OOM, node loss) | `running`, read as `stale` | up to 45 seconds after the kill | The agent stopped responding. Send a message to continue. (`RUN_STALE`) |
| Cancel (the stop button, `POST /run/cancel`) | `cancelled` | at once, or at the run's next heartbeat | The run was cancelled. (`RUN_CANCELLED`) |
| The run failed | `error` | at once | The run failed. (`RUN_ERROR`) |

In every case:

- The checkpoint keeps every finished step. A model or tool call in flight is dropped.
- Nothing restarts the run. It continues when the thread gets its next message.
- Reopening the thread replays the run and ends with the same message.
- The event log is complete, except after a kill, which can lose up to its last second.

### Shutdown

On SIGTERM (a rollout) or SIGINT the process takes no new runs (`POST /generate/stream` gets
503 with `Retry-After`), stops its live runs and ends their streams, so no open request holds
the server. It exits in a few seconds.

```mermaid
sequenceDiagram
  autonumber
  participant C as Chat UI
  participant A as Process A
  participant S as Storage
  participant B as Process B
  A-->>C: events 0..8
  Note over A: SIGTERM
  A->>A: refuse new runs (503), cancel live runs
  A->>S: flush the event log, record = interrupted
  A--xC: stream ends, no final event
  Note over C: "Connection lost. Reconnecting…"
  C->>B: GET /run/events?after=9
  B->>S: read record and log
  B-->>C: RUN_ERROR (RUN_INTERRUPTED)
```

The image also sets `--timeout-graceful-shutdown 20`, which cuts off any other request still
open, inside the pod's 30-second grace period.

### Kill

A killed process records nothing, so the record still says `running`. A live run refreshes
its heartbeat every 5 seconds; a reader treats a heartbeat older than 45 seconds as `stale`.

```mermaid
sequenceDiagram
  autonumber
  participant C as Chat UI
  participant A as Process A
  participant S as Storage
  participant B as Process B
  A->>S: heartbeat every 5s, log flush every 1s
  A-->>C: events 0..8
  Note over A: kill -9
  A--xC: connection drops
  Note over C: "Connection lost. Reconnecting…"
  C->>B: GET /run/events?after=9
  loop until the heartbeat is 45s old
    B->>S: read record: running
  end
  B-->>C: RUN_ERROR (RUN_STALE)
```

### Cancel

The process lives on; only the run ends.

| Answer | When |
|---|---|
| 200 | An AG-UI run live on this replica: stopped at once |
| 202 | Any other run in progress: the [run record](runs.md) is marked, and the run's replica stops it at its next heartbeat (every 5 seconds) |
| 404 | No run in progress, or not the named one |

```mermaid
sequenceDiagram
  autonumber
  participant C as Chat UI
  participant A as Process A
  participant S as Storage
  A-->>C: events 0..8
  C->>A: POST /run/cancel
  A->>A: cancel the run's task
  A->>S: flush the event log, record = cancelled
  A--xC: stream ends, no final event
  C->>A: GET /run/events?after=9
  A-->>C: RUN_ERROR (RUN_CANCELLED)
```
