# Chat completions

The backend serves an OpenAI-compatible `POST /chat/completions` over `AgentRunner.run`, so
OpenAI-style clients can call the agent: the [`evaluations/`](../../evaluations/README.md) harness,
the OpenAI SDKs, and other eval tools. The chat UI keeps using AG-UI (`/generate/stream`).

It is built in and always on, like `/generate/stream`: it is not a plugin, and there is no
setting to turn it off. The route is `completions_router` in `backend/server/routes.py`; the
request and response shapes are in `backend/server/completions.py`.

```bash
curl -s localhost:8765/chat/completions -H 'content-type: application/json' \
  -d '{"model": "agent", "messages": [{"role": "user", "content": "What time is it in UTC?"}]}'
curl -sN localhost:8765/chat/completions -H 'content-type: application/json' \
  -d '{"model": "agent", "stream": true, "messages": [{"role": "user", "content": "Hi"}]}'
```

## How it works

This section describes what the endpoint does on each call.

- **Stateless.** Each request is one run on a fresh thread (`openai-<uuid>`), deleted when the
  run ends, even if the client disconnects mid-stream. Nothing shows in the caller's thread
  list, and a request can't read or continue a chat thread.
- **Messages.** `user` and `assistant` messages are the conversation, and the last one must be a
  `user` message (400 otherwise). `system` and `developer` messages reach the agent as system
  messages, after its own prompt. `tool` messages, assistant `tool_calls` and non-text content
  parts are dropped.
- **Reply.** Without streaming, `choices[0].message.content` is the main agent's last text
  message. With `stream: true`, the reply is SSE `chat.completion.chunk` events (a role chunk,
  content deltas, a `finish_reason: "stop"` chunk), ending in `data: [DONE]`. A stream carries
  all of the main agent's text as it is produced, including text before a tool call, with a blank
  line between messages. Subagent text is left out of both. Silent stretches get the same
  `: keepalive` comment as `/generate/stream`; OpenAI SDKs skip it.
- **Usage.** Best effort: the main agent's model calls, summed from the thread's
  `usage_metadata` before it is deleted. Subagent and guardrail model calls aren't counted, and
  `usage` is left out when no call reported any. Streaming sends it in a last chunk (with empty
  `choices`) only when `stream_options.include_usage` is set.
- **Moderation.** With the [guardrails plugin](../../plugins/guardrails/README.md), the guards'
  metrics are in a `datarobot_moderations` field: on the response, or on the stop chunk when
  streaming.
- **Ignored.** `model` is echoed back. `temperature`, `top_p`, `max_tokens`,
  `max_completion_tokens`, `n` (always one choice), `stop`, `tools`, `tool_choice`,
  `response_format`, `seed`, `logprobs` and `user` have no effect: the agent uses its own LLM
  settings and tools.
- **Errors.** 502 when the run fails. 409 when it pauses for approval (a gated tool such as
  `send_message`): this endpoint can't answer an approval, so the call is never made and the
  thread is deleted. Once a stream has started, a failure is a `data: {"error": {...}}` event
  followed by `data: [DONE]`, with no stop chunk.
- **Access.** The caller comes from the same identity headers as `/generate/stream`
  (`IdentityMiddleware` wraps the whole app), and the run goes through the same
  `AgentRunner.run`, so thread scoping, credentials, tools, approvals and guardrails are the
  same. It adds a URL, not access. Behind the DataRobot edge, every path under the workload is
  authenticated the same way.
