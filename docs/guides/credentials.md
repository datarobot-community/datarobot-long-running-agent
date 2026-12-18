# Credentials

Tools declare which credential they need, never where it comes from. The code is in
`backend/platform/credentials/`. `RunContext` and `server/factory.py` connect it to the app.

For the platform side, see DataRobot's docs on
[credentials](https://docs.datarobot.com/en/docs/api/dev-learning/python/admin/credentials.html)
and [OAuth connections](https://docs.datarobot.com/en/docs/platform/acct-settings/manage-oauth.html).

## Declare a credential

Declare the credential a tool needs with a `CredentialSpec`, and read it from the run context:

```python
from core.credentials import CredentialSpec, CredentialRejected, requires_credential

GITHUB = CredentialSpec("token", "github")      # kinds: token, basic, fields, datarobot_credential

@requires_credential(GITHUB)                    # resolved before the tool runs
@tool
async def list_repos(runtime: ToolRuntime[RunContext]) -> str:
    token = (await runtime.context.credential(GITHUB)).token   # or: await runtime.context.token("github")
    ...                                         # on a 401: raise CredentialRejected(GITHUB)
```

- `requires_credential` resolves the credential before the tool runs, so the run can pause
  before any side effect.
- On resume, LangGraph re-runs the interrupted tool call from the top. Parallel calls that
  finished keep their results. Declare the spec, or resolve it first, before side effects
  (see [Replay safety](../concepts/replay-safety.md) for tools that can't be re-run).
- `TokenUnavailable` is `CredentialUnavailable`, which also catches `CredentialNeeded`. Catch it
  only to degrade, or the run never asks the user.

## Resolver chain

Resolvers run cheapest first, in the order `credentials.resolvers` in
[workflow.yaml](../reference/workflow-yaml.md) sets (default
`[env, headers, stored, platform_oauth, signin]`). Plugin resolvers from `app_credential_resolvers` that aren't
listed there go last. The first credential found wins. A resolver that can get the credential
only with the user's help raises `CredentialNeeded`, which is held until no other resolver has
the credential.

### `env`

Reads `<PROVIDER>_ACCESS_TOKEN`, or `<PROVIDER>_<FIELD>` for other kinds. This covers DataRobot
credentials the workload injects (`source: dr-credential` in `.datarobot.yaml`).
These credentials are shared by every user. Under [strict identity](#strict-identity) it skips
tokens for providers that have a per-user source.

### `headers`

Reads `X-DataRobot-External-Access-Token` (the caller's identity provider token, set by the
DataRobot gateway) as provider `EXTERNAL_TOKEN_PROVIDER` (default `external`). Reads
`x-datarobot-<provider>-access-token` only for providers listed in
`credentials.header_providers`, because clients can send those headers themselves.

### `stored`

Serves what `headers` serves, from an earlier request on the same thread: the runner stores the
request's tokens, encrypted with a key derived from `SESSION_SECRET_KEY`, when a run starts, and
drops them when it completes, fails or is cancelled. Off without `SESSION_SECRET_KEY`. See
[Where the token lives](../concepts/xaa.md#where-the-token-lives).

### `platform_oauth`

Uses DataRobot OAuth providers, configured in `oauth.providers`
(`{github: {id: <provider id>}}`). When there are none, this resolver is off and `datarobot.auth` is never imported.
`dr start` sets up Google, GitHub and Box providers: [OAuth apps](oauth-apps.md).

```mermaid
flowchart TD
  U[User browser] --> API
  U -->|consent popup| P
  subgraph AGENT[Agent workload]
    API[API server] --> R[Runner]
    API --> OP[oauth plugin routes]
    R --> TOOL[Tool]
    TOOL --> CH[Credential chain]
    CH --> PO[platform_oauth resolver]
  end
  OP --> DS[(Agent State Service<br/>authorization ids)]
  PO --> DS
  OP --> P[DataRobot OAuth providers<br/>tokens and refresh]
  PO --> P
  P --> IDP[Provider, such as GitHub]
  TOOL --> T[Third-party API]
  classDef agent fill:#dbeafe,stroke:#1d4ed8,color:#111
  classDef dr fill:#dcfce7,stroke:#15803d,color:#111
  classDef ext fill:#fef3c7,stroke:#b45309,color:#111
  style AGENT fill:none,stroke:#1d4ed8
  subgraph KEY[Key]
    K1[Agent]:::agent
    K2[DataRobot]:::dr
    K3[External]:::ext
  end
  class API,R,CH,TOOL,OP,PO agent
  class DS,P dr
  class U,IDP,T ext
```

- Only provider types DataRobot OAuth supports can be connected. The agent has no OAuth client
  of its own; another provider needs a resolver that runs the flow and keeps the refresh token.

- It keeps only the authorization id per user and provider in the `DocStore` (namespace `oauth`).
  The [OAuth plugin](../../plugins/oauth/README.md) writes it.
- Each replica caches the token with its authorization id, and checks the id on every resolve
  (one store read), so a disconnect or reconnect on any replica takes effect at once.
  `forget(scope, provider)` drops the local entry.
- Dropping an authorization is best effort: if the store delete fails, the user is still asked
  to consent again.
- With no authorization, it raises `CredentialNeeded` with `acquire.method: oauth`, so the run
  pauses with [`credential_required`](#the-credential_required-interrupt).

### `signin`

Last, for the `EXTERNAL_TOKEN_PROVIDER` only: when nothing above has the caller's IdP token, it
raises `CredentialNeeded` with `acquire.method: signin`, so the run pauses instead of failing.
There is no browser acquirer: the answer is a new request, which has the token only from a
client that sends it ([Who has an IdP token](../concepts/xaa.md#who-has-an-idp-token)).

## Strict identity

`STRICT_IDENTITY=true` stops a shared or app token from standing in for the user's own. It is
off by default, and nothing changes while it is off. When it is on:

- `env` serves no token for a provider that has a per-user source: one in `oauth.providers` or
  `credentials.header_providers`, the `EXTERNAL_TOKEN_PROVIDER`, and `datarobot`. A provider
  configured only through `env` (a `dr-credential` service account, say) is app-scoped by
  declaration and is still served, as are non-token credentials.
- The A2A plugin's `auth: datarobot` and the MCP plugin's `Authorization` header (on tool
  listing and calls) don't fall back to `DATAROBOT_API_TOKEN`.
- A request identified only by a mutable header (email or login, no `x-datarobot-user-id`) is
  refused with 401 (`mutable_identity`). See "User isolation" in
  [architecture.md](../concepts/architecture.md).

A user credential the user can supply (an `oauth.providers` provider) then pauses the run with
[`credential_required`](#the-credential_required-interrupt). One a request may lack (a header
provider) fails the tool call with "No datarobot credential for this user", say, instead of
running as the app. One no resolver serves at all, such as the caller's `datarobot` token on a
deployed workload today, stops the app at startup (see [Startup check](#startup-check)).

## Startup check

When the app starts, every credential its configuration needs is checked against the chain:

- each tool's `requires_credential` spec;
- what plugins report through the `app_credential_specs` hook: each A2A agent's `auth` token
  (and `datarobot` when no app token stands in, under `STRICT_IDENTITY` or with no
  `DATAROBOT_API_TOKEN`), each MCP server's `forward_providers` (and the caller's `datarobot`
  token under `STRICT_IDENTITY`), and each `jdbc.sources` source's credentials.

If no resolver can ever serve one, `create_app` fails with one error naming each owner and
credential, e.g. `A2A agent 'hr' needs the 'github' token credential`. "Can serve" means: `env`
has every variable set (and, under strict, the provider isn't per-user), `headers` has the
provider opted in or as `EXTERNAL_TOKEN_PROVIDER`, `platform_oauth` has it in
`oauth.providers`. A plugin resolver without a `serves(spec)` method counts as able to serve
anything. `git_repos` isn't checked: public repositories need no credential.

The check covers routes only: whether a request will carry a header, or the user will grant
consent, is known only at run time. Issuer, audience and token-type compatibility between
providers are the platform's (OAuth service, token exchange), not the template's.

## Rejected credentials

A tool raises `CredentialRejected(spec)` when the service rejects the credential, for example on
a 401.

1. The middleware invalidates the credential that call used (not a newer one a parallel call
   already fetched) and retries once. For `platform_oauth`, that refreshes the token and keeps
   the authorization.
2. If the retried credential is rejected too, `platform_oauth` drops the authorization and the
   same call asks for `credential_required`. Other resolvers end in an error `ToolMessage`.

Rejections in different calls or runs never count together.

## Token lifetime

Credentials are resolved when a tool needs them. Each in-memory cache reuses a token for at most
`CREDENTIAL_CACHE_SECONDS` (default 60) after obtaining it, and never within 60 s of its expiry:

- `platform_oauth` keeps each access token in process memory, per replica. It is keyed by user
  scope and provider, and used only while the stored authorization id still matches. A restart
  or `forget` drops it.
- `RunCredentials` keeps each resolved credential for the run.
- An exchanged XAA token is reused within its run:
  [The exchange](../concepts/xaa.md#the-exchange).
- Tokens never go into checkpoints, interrupts, resume payloads or logs.

So a token outlives the call that used it by up to a minute, not "no token cached beyond the
call that needed it". `CREDENTIAL_CACHE_SECONDS=0` meets that, at the cost of a platform round
trip on every tool call.

### Refresh and grant lifetimes

The template refreshes a token only when a tool needs one, never to keep a grant alive. An
idle run therefore doesn't count as use. A run that stays paused longer than the provider's
idle or absolute refresh-token expiry resumes into a `credential_required` interrupt, and the
user connects again.

The lifetimes themselves aren't the template's. Each provider sets them, and the DataRobot
OAuth provider's configuration may limit them further. Look them up there.

### Cancelling and disconnecting

Neither one revokes anything:

- **Cancelling a run** stops that run from resolving credentials. Grants stay in place, and
  other runs keep using them.
- **Disconnecting** (`DELETE /api/oauth/{name}` in the [OAuth plugin](../../plugins/oauth/README.md))
  deletes the app's record of the authorization. Every replica stops using its cached token on
  the next resolve. The DataRobot OAuth authorization stays in place, and tokens the provider
  already issued stay valid until they expire.

Full revocation (at the provider, and of the DataRobot OAuth authorization) and offboarding a
user are platform procedures that the template can't carry out.

## The `credential_required` interrupt

When only the user can supply a credential, `CredentialMiddleware`
(`backend/platform/credentials/middleware.py`) pauses the run with this interrupt:

```json
{
  "reason": "credential_required",
  "credential": {"kind": "token", "provider": "snowflake", "target": "sales_wh", "scopes": [], "fields": []},
  "source": "sales_wh",
  "provider": "snowflake",
  "acquire": {"method": "oauth", "provider": "snowflake"},
  "tool": "sql_query",
  "tool_call": "call_abc",
  "tool_call_id": "call_abc",
  "message": "Connect your snowflake account to continue.",
  "response_schema": {
    "type": "object",
    "properties": {"acquired": {"type": "boolean"}, "credential": {"type": "object"}},
    "required": ["acquired", "credential"]
  }
}
```

| Field | Meaning |
|---|---|
| `credential` | The identity of the credential asked for: `{kind, provider, target, scopes, fields}`. No secret. |
| `source` | The spec's target, else its provider |
| `acquire` | What the browser does to get it. `method` picks the frontend acquirer, such as `oauth` |
| `tool`, `tool_call`, `tool_call_id` | The tool call that needs it. `ag-ui-langgraph` reads `tool_call_id` |
| `message` | Text for the prompt |
| `response_schema` | The shape of the answer |

The answer is `{"acquired": true | false, "credential": {...}}`, echoing the `credential` it was
asked for. An answer counts only for the credential it names.

The secret never goes through the interrupt, the resume payload or the checkpoint. The browser
stores it elsewhere (for OAuth, through the OAuth callback), and on resume the chain resolves
the credential again.

### Rules

The middleware asks for each credential at most once per tool call.

- At most one prompt per tool call. Declined, still missing after "acquired", rejected twice, or
  rejected right after the user connected: each is an error tool result. It arrives in the
  messages snapshot, not as a streamed tool result.
- A tool that declares credential A and resolves credential B in its body gets an error naming B
  on the resumed pass, because LangGraph replays A's answer at interrupt index 0. The model's
  retry, a fresh tool call, asks for B.
- The middleware takes its answer at index 0 first on every resumed pass, so a tool's own
  `interrupt()` after the credential gets its own answer.

### In the browser

`frontend/src/components/credential-required.tsx` renders the interrupt. Frontend plugins add
acquirers by `acquire.method` (`credentialAcquirers` in `src/plugins.ts`). The OAuth plugin
adds `oauth`, which opens the consent popup. Without an acquirer for the method, the prompt
offers Retry and Cancel.

## Check it locally

`tests/e2e/test_credentials.py` runs pause, resume, decline and 401 retry over AG-UI with a real
model. It starts its own server with a probe plugin (`tests/e2e/credential_probe.py`):

```bash
task e2e -- tests/e2e/test_credentials.py
```
