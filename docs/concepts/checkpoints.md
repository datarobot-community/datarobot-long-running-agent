# Checkpoints

The agent's state is saved after every step, so a run can pause, move to another replica or
survive a restart. The checkpoint is the source of truth; chat history is a mirror of it.

The checkpointer, `MemoryCheckpointStore`, subclasses LangGraph's `InMemorySaver`, which handles
checkpoints, versioning and delta history. It appends every record it stores to one
`CheckpointLog` per thread. Before each read, it replays only the log events it hasn't seen yet:
a fresh replica rebuilds a thread from the start, and a warm one fetches the tail, usually in one
call. `CACHED_THREADS` sets how many threads stay replayed in memory (LRU).

deepagents keeps `messages` in a LangGraph `DeltaChannel`, so restoring state walks the
checkpoint parent chain. One log per thread keeps that to a few calls instead of several per
ancestor. Nothing is pruned: dropping ancestors would break delta replay, and delta channels keep
each checkpoint small, so storage grows roughly linearly with turns.

**Durability.** Persistence is always on, in one mode: LangGraph's default, `async`. The
template doesn't set or expose another mode. Each step's checkpoint is appended to the Memory
Service while the next step runs, and finished tool calls are saved as pending writes as they
complete. A run that ends or pauses for an interrupt waits until every write has landed.

If the process dies mid-run, the work lost is at most the step in flight (its model call, or
the tool calls that hadn't finished), plus the previous step if its checkpoint hadn't landed
yet. Those steps run again when the thread resumes. Their model calls are billed again, and
their tools run again unless [replay safety](replay-safety.md) stops them. A killed run reads
`stale` in the [run record](runs.md). Nothing resumes it on its own.
