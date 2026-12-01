# Subagents

How a subagent's work reaches the client and the stored history. To define a subagent, see
[Subagents](../guides/customizing.md#subagents).

With `AGENT_SUBAGENT_VISIBILITY=attributed` (the default), `ag-ui-langgraph` streams a
subagent's work (the `task` tool) as `SUBAGENT_STARTED`, `SUBAGENT_FINISHED` and
`SUBAGENT_ERROR`, plus events tagged with `subagentRunId`. The frontend nests each run under its
`task` tool call, and `SubagentGroup` renders it as a block with the subagent's name, its tool
calls and text, and a running, done, waiting or failed state. An approval inside a subagent
pauses the run as usual (`SUBAGENT_FINISHED` with a `suspended` outcome) and resumes under the
same run id.

- An `HttpAgent` middleware in the frontend drops the tagged subagent messages the server
  appends to `MESSAGES_SNAPSHOT`, so they don't show as top-level messages.
- The agent drops incoming tool results for calls the conversation never made, because the
  client folds a subagent's tool calls into the parent message.
- The history mirror stores each subagent message's run (`subagent`: name, description,
  `parentToolCallId`) and keeps it across later runs, so a reopened thread nests it again.
- `backend/platform/subagent_middleware.py` gives every declarative subagent the base
  middleware (reviewer edits, credential pauses). The module docstring describes how it builds
  the `general-purpose` subagent. Tracing doesn't depend on it: the runner's callbacks see every
  subagent's calls, whose `chat` and `execute_tool` spans nest under `execute_tool task`.
