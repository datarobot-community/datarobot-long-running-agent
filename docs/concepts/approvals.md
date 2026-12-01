# Approvals

A tool marked in `INTERRUPT_ON` pauses the run before it executes, until a person approves,
edits or denies the call. The pause is a checkpoint, so the answer can come days later, on any
replica. To set a tool's policy, see [Approval policy](../guides/customizing.md#approval-policy).

```mermaid
sequenceDiagram
  autonumber
  participant U as User
  participant B as Backend
  participant G as Graph
  participant S as Storage
  U->>B: message
  B->>G: run
  G->>G: model calls a gated tool
  G->>S: checkpoint, interrupt
  B-->>U: RUN_FINISHED (outcome: interrupt), approval card
  Note over U,S: any time later, any replica
  U->>B: resume: approved, edited args or denied
  B->>G: Command(resume)
  G->>S: load checkpoint
  G->>G: run the tool, or skip it with the reason
  B-->>U: the rest of the run
```

## How it works

A tool's `INTERRUPT_ON` entry installs LangChain's `HumanInTheLoopMiddleware`, which raises a
LangGraph `interrupt()` and resumes from the checkpoint with `Command(resume=...)`.
`ag-ui-langgraph` ends the run with `RUN_FINISHED(outcome=interrupt)` and accepts
`RunAgentInput.resume[]`, the AG-UI standard.

- `ToolApprovalHandler`, an `InterruptHandler`, shows each pending tool call as its own AG-UI
  interrupt, answered with `{approved, reason?, args?}`. It folds the answers back into the
  middleware's `{"decisions": [...]}`.
- `args` holds the reviewer's edited arguments. They become LangChain's `edit` decision, with
  the tool name pinned to the original, only when the policy allows `"edit"` and the args pass
  the policy's `args_schema`. Without a schema, the edit may name only arguments the call already
  had. Anything else with `args` is a rejection with a reason, never an approval of the original
  call.
- Every decision is one the policy lists. A plain approval on a gate without `approve` becomes an
  `edit` with the call's own args. A refusal on a gate without `reject` is refused before
  resuming: the run ends with an error and the approval stays pending.
- `args_schema` `$ref`s resolve only inside the schema. Remote refs are never fetched. Build a
  tool's schema with `args_schema_for(tool)` from `backend.server.interrupts` rather than by hand.
- `ApprovalEditMiddleware`, first in the base middleware of the main agent and subagents, gives
  every outer `wrap_tool_call` (credentials, plugin checks) and the tool's `execute_tool` span
  the edited args.
- The model's `AIMessage` keeps its original call. The `ToolMessage` starts with the
  middleware's notice naming the call that ran.
- A plugin that raises its own approval request and lists `edit` must handle
  `{"type": "edit", "edited_action": ...}` itself.
- Answers and their arguments are never logged.

## The approval UI

Approval requests carry no tool call id, so the frontend doesn't use assistant-ui's built-in
approval gate. `InterruptPanel` answers interrupts with `useAgUiSubmitInterruptResponses` and
renders `tool_approval` with `ApprovalRenderer`:

- Each call's exact arguments show as plain text, never truncated: one labelled field per
  argument, lists as bullets, nested values as JSON. A string that could be misread without
  quotes (empty, blank, spaces at either end, control characters, or a JSON number, boolean or
  null such as `false` or `3`) shows as JSON, and keys whose labels would collide show as the
  raw keys. Zero-width and bidi characters show as `\uXXXX`, in labels too (such a key is its
  own label). A reopened thread shows them in the order of the tool call, as the live run did
  (the thread store doesn't keep object key order). The cards scroll together, so Approve and
  Deny stay on screen.
- When the policy allows `edit`, an editor appears: one field per string argument, or JSON,
  checked against `args_schema`. Its Approve sends `{approved: true, args}` and shows what it
  sends. Closing the editor discards the edits.
- Deny is disabled when the call's policy doesn't list `reject`.
