# Global MCP plugin

Gives the agent the tools of [DataRobot Global MCP](https://docs.datarobot.com/en/docs/agentic-ai/agentic-mcp/agentic-mcp-overview.html),
or of any streamable-HTTP MCP server. For example, Global MCP's datastore tools
`catalog_list_datastores`, `catalog_browse_datastore` and `catalog_query_datastore`.

`mcp` in `PLUGINS` turns it on, and it needs `MCP_SERVERS`. It has no browser part.

## Configuration

Set these environment variables to configure the plugin.

| Env var | Default | Purpose |
|---|---|---|
| `MCP_SERVERS` | Required | Comma list of `name=url`, or `global` (`GLOBAL_MCP_URL`, default `{DATAROBOT_ENDPOINT}/genai/globalmcp/mcp`) |
| `MCP_FORWARD_PROVIDERS` | Empty | Providers whose tokens are forwarded as `x-datarobot-<provider>-access-token`. One no credential resolver can serve fails at startup ([Startup check](../../docs/guides/credentials.md#startup-check)) |
| `SESSION_SECRET_KEY` | Empty | HS256 key for `X-DataRobot-Authorization-Context`, at least 32 bytes. Empty leaves the header out. Shared with the app ([Configuration](../../docs/reference/configuration.md#credentials)) |
| `MCP_TIMEOUT` | `30` | Seconds per MCP tool call (the whole call) and per HTTP read |
| `MCP_XAA_SERVERS` | Empty | Comma list of `MCP_SERVERS` names whose calls carry an [XAA](../../docs/concepts/xaa.md) token. Needs `IDP_AGENT_ID` and `IDP_AGENT_PRIVATE_KEY_JWK` |
| `MCP_FORWARD_INBOUND_HEADERS` | Off | `true` also sends `MCP_XAA_SERVERS` the caller's `x-datarobot-*` request headers, as v1's `forward_inbound_headers` |
| `MCP_XAA_TRUSTED_ISSUER` / `MCP_XAA_EXCHANGE_AUDIENCE` / `MCP_XAA_TOKEN_URL` / `MCP_XAA_TOKEN_AUDIENCE` / `MCP_XAA_SCOPES` | Empty | Pin the XAA settings instead of reading the server's metadata. Same names as the MCP server's |

## How it works

This section describes what the plugin does on each call.

- Each run lists each server's tools once, on its first model call, with the same headers as
  its calls (below). So each user sees the tools their own credentials open. The headers (an
  XAA exchange) come first; then the listing waits at most 10 seconds for all servers together.
  A server that fails either has no tools that run.
- `McpToolsMiddleware` adds the tools at model-call time, because they're listed per run. A
  registered tool wins over an MCP tool with the same name.
- Each call is its own MCP session: initialize, initialized, `tools/call`, and a `tools/list`
  that the MCP client sends to check structured output.

### Headers

Every request of a call carries the caller's headers, in the order drmcputils expects:

| Header | Value |
|---|---|
| `x-datarobot-<provider>-access-token` (`X-DataRobot-External-Access-Token` for `EXTERNAL_TOKEN_PROVIDER`) | Only for `MCP_FORWARD_PROVIDERS`, and only when the credential chain resolves that provider, for example through `CREDENTIAL_HEADER_PROVIDERS`. Never prompts the user |
| `Authorization: Bearer` | The chain's `token`/`datarobot` credential, else `DATAROBOT_API_TOKEN`. The fallback is private to this plugin, so other tools that ask for that spec still get `credential_required`. `STRICT_IDENTITY=true` turns the fallback off |
| `X-DataRobot-Authorization-Context` | A JWT the agent signs (HS256, `SESSION_SECRET_KEY`) with `AuthCtx` claims: user id, email and name from the identity headers, and a 5-minute `exp`. It has no `api_key`. drmcputils' `AuthContextHeaderHandler` reads it. Without a key, the header is left out and a warning is logged |

### Errors

Errors are tool results, never run failures.

- An `isError` result keeps the server's text.
- For a data connection the caller has no credential for, Global MCP answers with a 422
  ("Credentials were not provided and default credentials were not found."). The plugin adds a
  hint to add the credential in DataRobot. It isn't mapped to `credential_required`:
  data-connection credentials live in DataRobot, so the agent has nothing to acquire.
- HTTP 401 or 403: "rejected the credential", not worth retrying. From an XAA server, its token
  for the run is dropped and the model may call once more.
- Connect errors, 5xx, or a call longer than `MCP_TIMEOUT`: temporarily unavailable.
- A server that is down: its tools are missing from the runs that list while it is. Listing
  retries transient errors (`RetryTransport`); tool calls don't. An XAA
  server's metadata is read on first use; a failed read is tried again after 60 s.

### Cross-application access (XAA)

A server in `MCP_XAA_SERVERS` gets `Authorization: Bearer` with the caller's exchanged IdP
token: [Cross-application access](../../docs/concepts/xaa.md#outbound-mcp). With
`MCP_FORWARD_INBOUND_HEADERS=true` it also gets the caller's `x-datarobot-*` request headers,
except `X-DataRobot-External-Access-Token`. Off by default: those headers can carry the caller's
identity and per-provider tokens (`x-datarobot-<provider>-access-token`).

## Local check

Runs against the stub in `tests/plugins/mcp/mock_server.py`:

```bash
MOCK_SESSION_SECRET_KEY=$SECRET uv run uvicorn tests.plugins.mcp.mock_server:app --port 8767 2>&1 | tee stub.log
PLUGINS=mcp MCP_SERVERS=stub=http://localhost:8767/mcp SESSION_SECRET_KEY=$SECRET MCP_FORWARD_PROVIDERS=probe \
  CREDENTIAL_HEADER_PROVIDERS=probe LOG_LEVEL=DEBUG uv run uvicorn backend.main:app --port 8765 2>&1 | tee app.log
uv run python -m tests.plugins.mcp.smoke http://localhost:8765 --mock http://localhost:8767 --grep app.log stub.log
```

Against the real Global MCP, set `MCP_SERVERS=global`, then pass `--live --datastore <id>` or
`--nocred-datastore <id>` to the smoke test.

## Limitations

Keep these limits in mind when you use the plugin.

- Only the main agent gets the MCP tools (their descriptions say so), because the
  general-purpose subagent doesn't inherit `McpToolsMiddleware`.
- Every server's full tool list goes into every model call. There is no allowlist. Global MCP
  has many tools, so this costs tokens on each call.
- Per-caller gallery tools (`ENABLE_MCP_TOOLS_GALLERY_SUPPORT`) aren't picked up.
- At `LOG_LEVEL=DEBUG`, the MCP client logs whole responses, including query rows.
