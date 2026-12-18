# Storage

The runner and plugins reach storage through three interfaces in `core/storage.py`. The
DataRobot Memory Service is the default implementation. A deployment with its own storage
replaces the three classes and nothing else.

```mermaid
classDiagram
  direction TB
  class CheckpointStore {
    <<LangGraph BaseCheckpointSaver>>
  }
  class DocStore {
    <<Protocol>>
    get() put() patch()
    take() delete() list()
  }
  class ThreadStore {
    <<Protocol>>
    start_run() heartbeat() finish_run()
    request_cancel()
    save() history() run_record()
    append_events() read_events()
    list_threads() rename() delete()
  }
  AgentRunner --> ThreadStore
  AgentRunner --> CheckpointStore
  routes --> ThreadStore
  routes --> DocStore
  plugins --> DocStore
  CheckpointStore <|.. MemoryCheckpointStore
  DocStore <|.. MemoryDocStore
  ThreadStore <|.. MemoryThreadStore
```

| Interface | Holds | Memory Service class |
|---|---|---|
| `CheckpointStore` | The agent's LangGraph state, the source of truth for a run | `backend/platform/checkpointer.py` |
| `DocStore` | Small JSON documents for app features and plugins (`context.store`) | `backend/platform/doc_store.py` |
| `ThreadStore` | Per thread: the [run record](runs.md), the chat history and the latest run's [event log](live-runs.md#event-log) | `backend/platform/threads.py` |

## What callers rely on

- **Read your writes.** Once a call returns, any process sees its effect.
- **`DocStore.patch`** is a JSON merge applied to a fresh read on every retry, so concurrent
  patches all land. A document is at most 15,000 characters.
- **`DocStore.take`** reads once: of concurrent callers, exactly one gets the document.
- **`ThreadStore`** scopes everything by user: another user's thread reads as missing.
- **`ThreadStore.start_run`** raises `RunBusy`, writing nothing, while the record is `running`
  and not `stale`: of concurrent starts on one thread, from any process, exactly one wins.
- **`ThreadStore.request_cancel`** marks the record's run (or the named one) while it is
  `running`; otherwise it writes nothing and returns False.
- **`ThreadStore.read_events`** returns only whole events, with a cursor to continue from.
  Only a thread's latest run keeps its log.
- **`CheckpointStore`** is LangGraph's own interface, so LangGraph's savers fit as they are.
  The runner also calls `adelete_thread`.

No interface gives transactions across records, or locks. One run writes a thread at a time.

## Add an implementation

1. Write the three classes in `backend/platform/`. Only that package may import a storage SDK.
2. Add them to `STORAGES` in `tests/backend/platform/test_storage_contract.py`. The suite
   runs every interface against every entry, including two processes over one storage.
3. Pick them in `build_services` (`backend/server/factory.py`) by the `STORAGE` setting.
   `memory` is the only value today.
