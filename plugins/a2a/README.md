# A2A plugin

Speaks [A2A](https://a2a-protocol.org) JSON-RPC over HTTP, with a2a-sdk 1.2.x types,
dispatcher and client. It has two halves:

- the [server](#server) serves this agent to other A2A clients;
- the [client](#client) lets this agent delegate to remote A2A agents, as subagents.

`a2a` in `PLUGINS` turns it on: it always serves, and calls remote agents only when the
`a2a` section of `workflow.yaml` lists `agents`. `frontend/src/plugins/a2a/` adds one renderer, for `a2a_input_required`.

## Configuration

Settings are the `a2a` section of `workflow.yaml`. Each key's env var overrides it; a list in env is JSON.

```yaml
a2a:
  name: Travel desk
  skills:
    chat:
      name: Chat
      description: Answers questions
  agents:
    planner:
      card_url: https://agents.example.com/planner/.well-known/agent-card.json
      auth: xaa
    travel:
      auth: {kind: token, provider: travel}
      registry: {workload_id: wl-1}
```

| Key | Env var | Default | Purpose |
|---|---|---|---|
| `name` / `description` | `A2A_NAME` / `A2A_DESCRIPTION` | The agent's name / generic | The agent card's name and description |
| `skills` | `A2A_SKILLS` (JSON) | One `chat` skill | The agent card's skills by id: `{name?, description?, tags?, examples?}`; name, description and tags default to the id |
| `public_url` | `A2A_PUBLIC_URL` | Derived per request (see Server) | The JSON-RPC URL the agent card advertises, e.g. `https://app.datarobot.com/api/v2/endpoints/workloads/<id>/a2a/` |
| `external_id` | `A2A_EXTERNAL_ID` | Empty | The card's external identity extension (catalog id) |
| `public_card` / `public_card_skills` | `A2A_PUBLIC_CARD` / `A2A_PUBLIC_CARD_SKILLS` | `false` / `false` | A caller without user identity gets the redacted card instead of 404; the redacted card keeps the skills (see Server) |
| `task_ttl_days` | `A2A_TASK_TTL_DAYS` | `30` | Task records older than this are "not found", and deleted when read |
| `agents` | `A2A_AGENTS` (JSON) | None | Remote A2A agents to use as subagents (see [Client](#client)) |
| `agents.<name>` | `A2A_AGENTS_<NAME>_<KEY>` | | The subagent's name is the key: lowercase letters, digits and `_` |
| `agents.<name>.url` / `card_url` / `registry` | | One required | The agent's A2A base URL, its card URL, or a registry id `{workload_id \| external_id \| deployment_id: id}` |
| `agents.<name>.description` | | The card's | Used when the card has none |
| `agents.<name>.auth` | | `none` | `none`, `datarobot`, `xaa`, or `{kind: token, provider, scopes?}` |
| `timeout` / `card_timeout` | `A2A_TIMEOUT` / `A2A_CARD_TIMEOUT` | `120` / `5` | Seconds per remote call, polling included; seconds for all startup card fetches together |
| `registry_cache_ttl` | `AGENT_CARD_REGISTRY_CACHE_TTL` | `86400` | Seconds an old registry card may be served when the registry fails; `0` turns caching off |
| `registry_soft_cache_ttl` | `AGENT_CARD_REGISTRY_SOFT_CACHE_TTL` | The cache TTL | Seconds a registry card is reused without asking the registry |
| `registry_timeout` | `AGENT_CARD_REGISTRY_TIMEOUT` | `30` | Seconds per registry request |
| `registry_source` | `AGENT_CARD_REGISTRY_SOURCE` | `datarobot_endpoint` | `prefer_enclave`: `https://$DR_WORKLOAD_EXTERNAL_URL_HOST/api/v2` when that and `DR_WORKLOAD_EXTERNAL_URL_PREFIX` are set |
| `registry_path` | `AGENT_CARD_REGISTRY_PATH` | `/agentCards/` | The registry path after the `/api/v2` base. On the Agent Runtime Grid, `/discovery/agentCards/` (agent-discovery's), unless the grid also routes `/api/v2/agentCards/` there |

`auth: xaa` also needs the agent's Okta key (`IDP_AGENT_ID`, `IDP_AGENT_PRIVATE_KEY_JWK`) and the
`xaa` section: [XAA settings](../../docs/concepts/xaa.md#settings).

## Server

The agent card is at `/a2a/.well-known/agent-card.json`, and also at the workload root's
`/.well-known/agent-card.json`, where A2A clients fall back to. What a caller gets, as in v1:

| Caller | Card |
|---|---|
| With user identity (`x-datarobot-user-id`, which the gateway sets; email or login headers don't count) | The full card |
| Without, `A2A_PUBLIC_CARD` off (the default) | 404 `{"detail": "Not Found"}`, the same as for no agent; the reason is logged |
| Without, `A2A_PUBLIC_CARD=true` | Redacted: no identity extensions, no skills unless `A2A_PUBLIC_CARD_SKILLS=true`; the auth and XAA blocks stay |

Deployed, see [A public agent card](../../docs/guides/deployment.md#optional-a-public-agent-card).

The JSON-RPC `agent/getAuthenticatedExtendedCard` (`GetExtendedAgentCard` in 1.0) returns the full
card to a caller with user identity, and an error to one without. Locally there is no gateway, so
another agent reaching this one has no identity: set `A2A_PUBLIC_CARD=true` there, for the local
run only (`A2A_PUBLIC_CARD=true task dev`). In `.env` or `workflow.yaml` it makes the deployed card
public too: `task deploy` reads the same settings.

The card advertises JSON-RPC at
`<scheme>://<host><prefix>/a2a/`, with `capabilities.streaming=true` and no push notifications:

- Through the DataRobot edge, the scheme, host and prefix come from the `X-Forwarded-*` headers.
- A deployed request without `X-Forwarded-Prefix` didn't come through the edge. The Workload
  API's agent-card sync is one: it fetches the card from the container on the in-cluster host. The
  card then names `DATAROBOT_ENDPOINT`'s scheme and host plus `ROOT_PATH` (the workload prefix),
  because that card is the one the agent-card registry stores. In an Enclave that routes the
  workload itself, `https://$DR_WORKLOAD_EXTERNAL_URL_HOST` plus `DR_WORKLOAD_EXTERNAL_URL_PREFIX`
  instead: the Hub route doesn't serve it there.
- Locally (no `ROOT_PATH`), the request's own scheme and host.
- `A2A_PUBLIC_URL` overrides all three.

The card uses the A2A 0.3 layout (`url`, `preferredTransport: JSONRPC`, `protocolVersion: 0.3.0`)
and omits 1.0's `supportedInterfaces`. DataRobot's agent-card registry validates cards against
0.3 and rejects unknown keys, so a card with `supportedInterfaces` is never registered.
a2a-sdk 1.x clients read the 0.3 layout as one 0.3 JSON-RPC interface. The endpoint still
takes the 1.0 methods from clients that send them.

To have the card registered, deploy as a `type: agent` workload with `a2aEnabled: true`; see
[Deployment](../../docs/guides/deployment.md#optional-publish-an-agent-card).

`POST /a2a/` (or `/a2a`) takes the v1.0 methods `SendMessage`, `SendStreamingMessage`
(SSE), `GetTask`, `CancelTask` and `SubscribeToTask` (send the `A2A-Version: 1.0` header), and
the v0.3 names `message/send`, `message/stream`, `tasks/get`, `tasks/cancel` and
`tasks/resubscribe`.

Each message is one `AgentRunner.run(caller, RunAgentInput)`, so thread scoping, credentials,
the history mirror, telemetry and tracing work as they do for AG-UI.

- `contextId` is the public thread id; it shows in `/api/threads` for that caller. A message
  without one starts a new thread.
- A message without `taskId` starts a task. The `taskId` of an `input-required` task resumes it.
- The caller comes from the identity headers, as for AG-UI (`DEFAULT_USER` locally). A task
  belongs to its caller: another identity's `tasks/get`, resume or cancel gets "task not found".
- The main agent's text streams as the `reply` artifact (first chunk `append: false`, last
  `lastChunk: true`). `RUN_FINISHED` is `completed`. `RUN_ERROR` or an exception is `failed`,
  with the message in the status.

### Task records

Task records are stored in the `DocStore` (`a2a` namespace, per caller): context, state, pending
interrupts and reply.

- They're cut to fit the document limit by encoded JSON size: the reply to about 7,000 escaped
  characters; interrupts lose `metadata`, then `responseSchema`, then message text, keeping ids,
  with `interrupts_truncated: true`. The live response and the thread keep everything.
- They're written only on A2A requests: at submit, when a resume claims the task, and at the
  end. The AG-UI path's Memory Service calls are unchanged.
- They expire after `A2A_TASK_TTL_DAYS`. `tasks/get` and resume work on any replica.
- A pause also marks the record once, when the client is first known to have seen it.

### Approvals and other input

A run that pauses ends its task in `input-required`. The status message holds the interrupt
messages as text, and the pending AG-UI interrupts as a DataPart:

```jsonc
// v0.3 (message/send)                                // v1.0 (SendMessage): the same object as
{"kind": "data", "data": {"interrupts": [{            // {"data": {"interrupts": [...]}}; state
  "id": "1f0c…:0", "reason": "tool_approval",         // is "TASK_STATE_INPUT_REQUIRED" and
  "message": "Send this message?",                     // numbers come back as floats (protobuf)
  "responseSchema": {"type": "object", "properties": {"approved": {"type": "boolean"},
                     "reason": {"type": "string"}}, "required": ["approved"]},
  "metadata": {"action": {"name": "send_message", "args": {…}}, "allowed_decisions": […]}}]}}
```

Answer with a message carrying the same `taskId` and either:

- a DataPart `{"resume": [{"interruptId": "1f0c…:0", "status": "resolved", "payload": {"approved": true}}]}`.
  `"status": "cancelled"` declines. Every pending interrupt needs an entry.
- the text `approve` or `reject`, when every pending interrupt is a `tool_approval`.

A wrong answer is a JSON-RPC error (-32602), and the task stays `input-required`. A
`tool_approval` payload may carry the reviewer's edited arguments
(`{"approved": true, "args": {…}}`). The server applies them to the same tool only if that tool's
`allowed_decisions` include `edit`. Otherwise it rejects the call; it never runs the original
instead.

### Answers are bound to the pause

A blocking `message/send` lasts the whole run and can outlive the client's timeout, so a retry
must not answer whatever the run paused on next.

- A DataPart names its interrupt ids.
- The text shortcut names nothing, so it is accepted only for a pause that was delivered to the
  caller: in the response of the message that reached it (a blocking response whose client was
  still connected, or a stream that sent its final event), in a `tasks/get`, or in a cancel's
  reply. For a pause reached after the client left, or an adopted one (below), call `tasks/get`
  first, or send a DataPart.
- A message whose `messageId` already resumed the task is refused.
- Each pause is a new generation of the task record, and a resume claims only the generation it
  was checked against, so a resume that races the run can't claim the pause that run reaches.

### Long runs

`message/stream` sends an SSE comment (`: ping`) after every 15 seconds of silence, because the
stream carries only the main agent's events, and a long tool call or delegation is otherwise
silent. A blocking `message/send` is one JSON response and can't carry a keepalive. Behind an
edge idle timeout, use `message/stream`, or send with `returnImmediately` (v1.0; `blocking: false`
in v0.3) and poll `tasks/get`.

### Errors

Errors are JSON-RPC errors, never HTTP 500.

| Code | When |
|---|---|
| -32001 | Unknown task |
| -32602 | A task not awaiting input (completed, resumed by another message, or answered over AG-UI, which cancels it), a wrong answer, or an answer while the context has a run in progress |
| -32002 | Not cancelable |

A new message on a context whose thread awaits input is -32602 and isn't processed. The error
names the task that owns the input: `taskId=…` in the message and `{"taskId": …}` in its
ErrorInfo metadata. When no A2A task owns it (the thread was paused over AG-UI, or its task
expired or never recorded its end), a new `input-required` task adopts it. Answer that task,
then resend.

### Cancel

`tasks/cancel` stops a running task on any replica, or cancels an `input-required` task by
answering its interrupts `cancelled` through the run function. A tool approval is rejected, and
the agent's reply becomes the canceled task's artifact.

- If that run fails before the input is resolved, the cancel is -32002 and the task stays
  `input-required`.
- If the agent asks for new input on the way, the cancel returns the task `input-required` again.
- A task running on another replica is returned as it stands, and that replica stops it at its
  next heartbeat (every 5 seconds). Before its run is recorded, the cancel is -32002.

## Client

`a2a.agents` lists remote agents. Each becomes a deepagents subagent named after its entry, so
the main agent delegates with the standard `task` tool, and subagent attribution (the nested
block in the UI, the history mirror) applies:

```yaml
a2a:
  agents:
    b: {url: http://localhost:8096/a2a, description: Remote assistant B}
    hr: {card_url: https://…/a2a/.well-known/agent-card.json, auth: datarobot}
    sales: {registry: {workload_id: <id>}, auth: xaa}
```

- `url` is the agent's A2A base (its card is `<url>/.well-known/agent-card.json`), or give
  `card_url`. A deployment's URL works too. The subagent's description is the card's, else the
  entry's.
- A card whose OAuth2 scheme lists several flows (a v1 agent with `server_auth` and XAA) keeps
  `clientCredentials` only, as v1 does: a2a-sdk accepts one flow.
- `registry` takes one of `workload_id`, `external_id` or `deployment_id`. The card comes from
  DataRobot's agent card registry (`GET <DATAROBOT_ENDPOINT>/agentCards/`), as in v1. The RPC
  URL is the card's. Nothing goes to the remote before the call. How the lookup works:
  [Registry](#registry).
- Cards are fetched at startup, concurrently, within `A2A_CARD_TIMEOUT` seconds in all. A card
  URL gets no credentials then. An unreachable card, or one behind auth, is logged (WARNING) and
  fetched again on first use. It never fails startup.
- On first use a card URL gets the caller's credential, as in v1: the DataRobot token for
  `datarobot`, the caller's raw IdP token for `xaa` (the exchange needs the card). The token's
  `aud` is this agent, so whoever runs that URL can call this agent as the user until the token
  expires. It goes only to the configured URL, never to one from a card. A remote that checks the
  audience (`IDP_AGENT_ID` at its gateway, or `xaa.claim_validation`) answers 401. To keep the
  token from the remote, use `registry` (it goes to DataRobot instead), or turn on the remote's
  public card (`A2A_PUBLIC_CARD`): the redacted card keeps the XAA block.
- Each delegation is a new remote context, with no memory across `task` calls, like any
  subagent. Calls are non-streaming `SendMessage` within `A2A_TIMEOUT`. A remote that answers
  `working` is polled with `GetTask`. The remote's reply streams as the subagent's message.
- Remote `failed`, `rejected`, `canceled`, `auth-required`, network errors and timeouts become
  the `task` tool's result text, so the main agent can recover. They don't fail the run. The
  text is the error type and a category (HTTP status and host, timeout, network error), never
  the raw message, which may echo a token or the IdP's answer.
- A run cancelled while a remote task is still `working` (the client disconnects) sends that
  task `CancelTask`, waiting at most 5 s, and logs the outcome at INFO (`canceled`, `not
  cancelable`, `timeout` or `error: <type>`; also an `a2a.remote_cancel` span event). Not covered:
  a cancel before the remote returns a task id, and a run parked at a forwarded remote question
  (it has already ended, so nothing cancels it; declining the question does).

### Registry

`plugins/a2a/registry.py`, as in v1:

- An `xaa` agent's lookup sends the caller's IdP token first, then `DATAROBOT_API_TOKEN`. Any
  other agent sends `DATAROBOT_API_TOKEN` only.
- A card is reused for `AGENT_CARD_REGISTRY_SOFT_CACHE_TTL`, and refreshed in the background at
  half that (at least 60 s, +/-50 % jitter, doubling after each failure up to 15 minutes).
- A failed refresh keeps the old card until `AGENT_CARD_REGISTRY_CACHE_TTL`. An answer without
  the card drops it.
- After a failure with the app token, lookups skip the registry for 30 to 60 s. A 401 or 403
  holds only app-token lookups; caller ones go on.
- Cards are also kept in the app's store (namespace `a2a_registry_cards`). A card not in memory
  is read from there first (waiting at most 0.2 s), then from the registry. So a restart or a new
  replica has them while the registry is down. The startup fetch reads the registry only, within
  `A2A_CARD_TIMEOUT`.
- The startup fetch and the background refresh batch their ids: one request per id kind and 20
  ids, 100 entries a page, following `next`.
- The answer's entry must carry the id asked for. An entry has a primary id (deployment or
  workload) and may have an external id. The card is kept under both, so one fetch serves both.

The `registry_*` keys are in [Configuration](#configuration).

### Auth

Each remote agent entry sets `auth` to one of these values:

- `none` (default).
- `datarobot`: the caller's DataRobot token from the credential chain, else
  `DATAROBOT_API_TOKEN` (logged at INFO, without the value). With `STRICT_IDENTITY=true` there
  is no fallback: the call fails when the chain has no token for the caller.
- `{"kind": "token", "provider": "<name>"}`: the chain's token. A token the user must supply
  pauses with `credential_required`.
- `xaa`: the caller's IdP token exchanged for one scoped to the remote agent
  ([XAA](../../docs/concepts/xaa.md#outbound-a2a)). Needs `IDP_AGENT_ID` and
  `IDP_AGENT_PRIVATE_KEY_JWK`, checked at startup.

The token is sent as `Authorization: Bearer` per call, never on the shared client, and only to
the configured origin (for a registry card, the card's own URL). A card interface URL that is an `http` downgrade of the configured
`https` host is rewritten to the configured origin. One on another host or port is called without
`Authorization` (WARNING).

### Remote input

A remote `input-required` pauses the local run with one interrupt per remote interrupt, in turn.

- A remote `tool_approval` keeps its reason, so the approval card answers it. An edit is
  forwarded as `{approved: true, args}`, and the remote applies its own policy. If the remote's
  metadata lacks `allowed_decisions` (for example, trimmed from a very large task record), the
  edit is rejected here.
- Any other reason, or a plain question without a DataPart, becomes `a2a_input_required`,
  answered with `{"text": …}`. The original reason is in `metadata.a2a.original_reason`.
- Other reasons aren't forwarded as themselves, because their renderers act on this instance. A
  remote `credential_required` would make this app acquire the credential for its own user,
  which the remote never sees, so the prompt would loop.
- `metadata.a2a` names the agent, the remote task and the remote interrupt. The answer goes back
  to the same remote `taskId` as a `resume` DataPart.

## Cross-application access (XAA)

The card's auth blocks, the audience check and `auth: "xaa"`:
[Cross-application access](../../docs/concepts/xaa.md).

## Local check

Two local instances, with the real LLM Gateway and Memory Service. Distinct `DEFAULT_USER`s keep
them apart in a shared dev space:

```bash
PLUGINS=a2a A2A_PUBLIC_CARD=true DEFAULT_USER=a2a-smoke-b \
  uv run uvicorn backend.main:app --port 8096
# with a2a.agents {b: {url: http://localhost:8096/a2a}} in workflow.yaml
PLUGINS=a2a AGENT_PROFILE=travel DEFAULT_USER=a2a-smoke-a \
  uv run uvicorn backend.main:app --port 8095
uv run python -m tests.plugins.a2a.smoke --b http://localhost:8096 --a http://localhost:8095
```

A runs the `travel` profile, which has no `send_message` of its own, so the approval it shows can
only come from B.

## Limitations

Keep these limits in mind when you use the plugin.

- JSON-RPC only: no gRPC or HTTP+JSON bindings, push notifications, signed or extended cards,
  or `tasks/list`.
- Resubscribe works on the replica running the task only ([Live runs](../../docs/concepts/live-runs.md)).
- The outbound client doesn't stream, so a remote reply arrives whole.
- A message on a thread with a run in progress fails its task, with no busy error code.
- The A2A routes add no auth scheme of their own; they use the identity headers, as AG-UI does.
  The card advertises one (see [XAA](../../docs/concepts/xaa.md)), and the gateway enforces it.
- Locally, a remote instance sees every delegating user as its `DEFAULT_USER` (the delegating
  app forwards no identity), so their tasks share one scope there.
- Task records outlive a deleted thread until they expire, and an expired record that is never
  read stays in storage.
- The remote subagent's own model and tool calls aren't traced here (it is a `CompiledSubAgent`).
- Several remote interrupts are asked one at a time.
- A remote agent's `credential_required` can't be satisfied from the delegating app. It shows as
  `a2a_input_required`, any answer reaches the remote as a decline, and the credential has to be
  connected on the remote instance.
- A task whose run was cut off without recording its end (a crash; a clean shutdown records it
  `canceled`) stays `working` until it expires. Its context stays busy until the thread's record
  reads `stale` (45 seconds); then a new task adopts its open input on the next message.
- Numbers in DataParts come back as floats (protobuf `Value`).
