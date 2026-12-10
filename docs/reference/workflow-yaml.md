# workflow.yaml

`workflow.yaml`, at the repo root, describes the agent: its tools, guards, limits and card. Env
describes where it runs: endpoint, tokens, ids, values that differ per environment. Every key can
be set in the file, and its env var overrides it.

The name comes from the NAT-based agents in
[datarobot-genai](https://github.com/datarobot-oss/datarobot-genai), which are configured through a
`workflow.yaml`. The structure is new. NAT's file wires components together by `_type` and name.
This one only holds settings: the graph, tools and LLM are Python and env vars. See
[Coming from NAT](#coming-from-nat).

## Where it lives

One file at the repo root, read from the working directory (`/app` in the image). It applies to
whichever agent package `AGENT_PROFILE` picks; the package holds the code and prompts, the file the
settings.

The file ships in the image, so changing it needs a rebuild. Env vars change per deployment
without one.

## Loading

The backend reads the file and env once at startup and validates them as one model.

- **Precedence:** env, then the file, then the default. An empty env var counts as unset.
- **Env names:** a top-level key reads its name in capitals (`llm_model`: `LLM_MODEL`). A section
  key reads the section and key (`xaa.trusted_issuer`: `XAA_TRUSTED_ISSUER`, `mcp.timeout`:
  `MCP_TIMEOUT`). A few keep an older name; [Configuration](configuration.md) lists each one.
- **Named blocks are maps, never lists:** `mcp.servers`, `a2a.agents`, `a2a.skills`,
  `oauth.providers` and `jdbc.sources` are keyed by name (`jira: {url: ...}`, not
  `- name: jira`). A key is lowercase letters, digits and `_`, so each has one env name. A list of
  blocks fails startup, in a plugin's section too. Lists hold plain values only (`scopes: [read]`).
- **Env inside a named block:** `MCP_SERVERS_JIRA_URL` sets `mcp.servers.jira.url`, down to any
  depth (`MCP_SERVERS_JIRA_XAA_TOKEN_AUDIENCE`). It works for blocks the file has; a new block
  comes from env as JSON (`MCP_SERVERS='{"docs": {"url": "https://..."}}'`), merged by name.
- **Lists from env:** JSON (`CREDENTIALS_HEADER_PROVIDERS='["github"]'`) or a comma list
  (`CREDENTIALS_RESOLVERS=env,headers`). Env replaces a list whole.
- **Env only:** secrets (`datarobot_api_token`, `session_secret_key`, `idp_agent_private_key_jwk`)
  and `plugins`, which `dr start` and `infra/` read from `.env`. Setting one in the file fails startup.
- **`${VAR}`** in a file value is replaced by that env var: `id: ${GITHUB_OAUTH_PROVIDER_ID}`.
  Keys are not expanded.
- Strings are stripped, so a value read from a secret file loses its trailing newline.
- An unknown key, an unknown `version`, a bad value or an unset or blank `${VAR}` fails startup. The error
  names the file or the env var.
- A plugin's section is read only when the plugin is in `PLUGINS`. Another plugin's section is
  skipped, `${VAR}`s and all.

## Seeing what it runs with

At startup the app logs each key set in the file or env, with its value and where it came from;
secrets show as `***`. An env var that overrides a key in the file gets its own line.

`task config` prints the same without starting the app; `task config -- --all` adds the defaults.

## Example

```yaml
version: 1
slash_builtins: all

credentials:
  resolvers: [env, headers, stored, platform_oauth, signin]
  header_providers: [external]

xaa:
  trusted_issuer: ${OKTA_ISSUER}
  exchange_audience: ${OKTA_ISSUER}
  token_url: ${XAA_TOKEN_URL}
  token_audience: api://my-agent
  scopes: [read]
  claim_validation: true

oauth:
  providers:
    github:
      id: ${GITHUB_OAUTH_PROVIDER_ID}
      display_name: GitHub

mcp:
  servers:
    global: {}
    jira:
      url: https://mcp.example.com/jira/mcp
      auth: xaa
      xaa:
        token_url: ${JIRA_TOKEN_URL}
        token_audience: api://jira-mcp

a2a:
  agents:
    planner:
      registry: {deployment_id: 64a1b2c3d4e5f6a7b8c9d0e1}
      auth: xaa

guardrails:
  moderation:
    timeout_sec: 60
    guards: []
```

## Keys

Every setting is a key here: [Configuration](configuration.md) lists them with their env vars.

## Coming from NAT

NAT's `workflow.yaml` names components and connects them: `_type` picks an implementation, and
blocks refer to each other by name (`llm_name`, `tool_names`, `auth_provider`). Here the agent is
code. The file has no `_type` and no cross-references; each block carries its own settings.

| NAT `workflow.yaml` | Here |
|---|---|
| `general.front_end` (`dragent_fastapi`, `step_adaptor`) | None. The backend is the server |
| `general.front_end.a2a.server.name`, `.description` | `a2a.name`, `a2a.description` |
| `general.front_end.a2a.skills` | `a2a.skills` |
| `...a2a.cross_application_access.token_exchange.trusted_issuer` | `xaa.trusted_issuer` |
| `...token_exchange.audience` | `xaa.exchange_audience` |
| `...token_request.token_url`, `.audience`, `.scopes` | `xaa.token_url`, `xaa.token_audience`, `xaa.scopes` |
| `...a2a.oauth_claim_validation` | `xaa.claim_validation` |
| `...a2a.external.id`, `.url` | `a2a.external_id`, `a2a.public_url` |
| `...a2a.enable_unauthenticated_well_known_route`, `redacted_agent_card.enable_skills` | `a2a.public_card`, `a2a.public_card_skills` |
| `general.telemetry.tracing` | `otel_*` ([Telemetry](configuration.md#telemetry)) |
| `llms` | `llm_model`, `llm_workload_id`, `llm_base_url`, `llm_*` timeouts |
| `function_groups` with `_type: datarobot_mcp_client` | `mcp.servers`, one block per server, keyed by name as in NAT. `global` is the DataRobot MCP server |
| `authentication` with `_type: datarobot_mcp_auth` | `auth: datarobot` on the MCP server (the default) |
| `function_groups` with `_type: authenticated_a2a_client` | `a2a.agents`, one block per agent, keyed by name, with `url` or `registry` (`deployment_id`, `external_id` or `workload_id`) |
| `authentication` with `_type: datarobot_api_key` / `okta_cross_app_access` | `auth: datarobot` / `auth: xaa` on the agent or MCP server |
| `middleware` with `_type: datarobot_moderation`, its `moderation` block | `guardrails.moderation`, same dome schema |
| `functions`, `workflow` (`_type`, `llm_name`, `tool_names`) | Python: `agent/graph.py`, `agent/tools/` ([Customize the agent](../guides/customizing.md)) |
| `memory` with `_type: dr_mem0_memory`, and the `streaming_memory_agent` workflow | `mem0` in `PLUGINS`, and the `mem0` section (`plugins/mem0/README.md`) |

Env vars NAT read, such as `IDP_AGENT_ID`, `IDP_AGENT_PRIVATE_KEY_JWK` and the
`AGENT_CARD_REGISTRY_*` variables, keep their names here.
