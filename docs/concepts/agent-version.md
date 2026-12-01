# Agent version

A paused run can resume days later, under a changed agent. The backend fingerprints the agent
and records the fingerprint on every [run](runs.md), so a resume under another version is
flagged or refused.

At startup the backend computes `agent_version`, a 16-character sha256 prefix, and logs it.
It covers what defines the agent's behaviour:

- the system prompt;
- every tool's name, description and argument schema;
- every subagent's spec;
- `interrupt_on`, the approval policy;
- `LLM_MODEL`;
- the names of the plugins loaded from `PLUGINS`, including any that are switched off, so adding or removing a plugin changes the version;
- the graph: the profile's `graph.py` (its `graph_factory` and the file's source), or the default deep agent for a profile without one.

Endpoints, tokens, timeouts and other settings aren't covered, so an unrelated config change
flags nothing. Also not covered: tool code behind an unchanged schema, skill files, plugin
settings such as guardrail thresholds, and code that `graph.py` imports from other modules.

When a run starts on a thread whose record is `paused` under another version,
`RUN_VERSION_MISMATCH` decides what happens:

- `flag` (default): log a warning, set `version_mismatch` on the record, and run.
- `refuse`: end the run with `RUN_ERROR` code `RUN_VERSION_MISMATCH` before anything is
  written, so the thread stays paused. It can still be deleted.
