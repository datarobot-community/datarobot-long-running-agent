# Cross-application access (XAA)

XAA lets the agent call another agent or an MCP server as the user. The agent swaps the user's
IdP token for a token scoped to the target, using Okta's ID-JAG flow
([draft-ietf-oauth-identity-assertion-authz-grant](https://datatracker.ietf.org/doc/draft-ietf-oauth-identity-assertion-authz-grant/)).
It is configured with env vars.

## Pieces

```mermaid
flowchart TD
  C[Caller] --> GW[DataRobot gateway]
  GW --> AC
  subgraph AGENT[Agent workload]
    AC[AudienceCheck] --> API[API server]
    API --> R[Runner]
    R --> A2A[a2a client]
    R --> MCP[mcp client]
    A2A --> CH[Credential chain]
    MCP --> CH
    A2A --> EX[XAA exchange]
    MCP --> EX
  end
  API --> DS[(Agent State Service)]
  CH --> DS
  EX --> OKTA[Okta]
  A2A --> RA[Remote agent]
  MCP --> MS[MCP server<br/>the customer's own]
  classDef agent fill:#dbeafe,stroke:#1d4ed8,color:#111
  classDef dr fill:#dcfce7,stroke:#15803d,color:#111
  classDef ext fill:#fef3c7,stroke:#b45309,color:#111
  style AGENT fill:none,stroke:#1d4ed8
  subgraph KEY[Key]
    K1[Agent]:::agent
    K2[DataRobot]:::dr
    K3[External]:::ext
  end
  class AC,API,R,A2A,MCP,CH,EX agent
  class GW,DS dr
  class C,OKTA,RA,MS ext
```

Blue is the agent, green is DataRobot, amber is external. The MCP server is external here: with
XAA it is the customer's own. DataRobot's Global MCP takes a DataRobot token, not XAA.

| Piece | File | Does |
|---|---|---|
| Audience check | `backend/platform/audience.py` | Rejects an IdP token issued for another agent, on every API |
| Stored tokens | `backend/platform/credentials/stored.py` | Keeps the request's tokens with the thread, encrypted |
| Exchange | `core/xaa.py` | Two token requests, signed with the agent's key. Shared by both plugins |
| Card | `plugins/a2a/xaa.py` (`add_auth`) | Publishes this agent's XAA settings |
| Outbound A2A | `plugins/a2a/client.py` (`RemoteAgent.xaa_headers`) | Reads the remote card, exchanges, calls |
| Outbound MCP | `plugins/mcp/xaa.py` | Reads the server's metadata, exchanges, lists tools and calls |

## Settings

The exchange settings are in [workflow.yaml](../reference/workflow-yaml.md); the key and
the identity settings are env vars.

```yaml
xaa:
  trusted_issuer: ${OKTA_ISSUER}       # required for any XAA
  exchange_audience: ${OKTA_CUSTOM_AS} # with token_url: this agent's own flow, for its card
  token_url: ${OKTA_CUSTOM_AS}/v1/token
  token_audience: api://my-agent
  scopes: [read_data]
  claim_validation: true
  token_exchange_impl: okta_sdk
```

| Setting | Purpose |
|---|---|
| `xaa.trusted_issuer` | Org authorization server. The only one the agent sends a user's token to; required for outbound XAA |
| `xaa.exchange_audience` | Custom authorization server, the ID-JAG's audience |
| `xaa.token_url` | Custom authorization server's token endpoint |
| `xaa.token_audience` | What callers' tokens are issued for |
| `xaa.scopes` | Default `[read_data]` |
| `xaa.token_endpoint_auth_method` | Only `private_key_jwt` |
| `xaa.claim_validation` | `true` turns the audience check on |
| `xaa.token_exchange_impl` | `okta_sdk` (default) or `http` |
| `a2a.agents.<name>.auth: xaa` | XAA for one remote agent |
| `mcp.servers.<name>.auth: xaa` | XAA for one MCP server |
| `mcp.servers.<name>.xaa` | Pinned settings instead of the server's metadata |
| `mcp.servers.<name>.forward_inbound_headers` | Also send that server the caller's `x-datarobot-*` headers |
| `A2A_EXTERNAL_ID` | External identity extension on the card |
| `A2A_PUBLIC_URL` | The card's URL |
| `A2A_PUBLIC_CARD`, `A2A_PUBLIC_CARD_SKILLS` | The redacted card for callers without identity: [a2a plugin](../../plugins/a2a/README.md#server) |
| `IDP_AGENT_ID`, `IDP_AGENT_PRIVATE_KEY_JWK` | The agent's Okta workload principal and RSA key (JWK, base64 or JSON) |
| `SESSION_SECRET_KEY` | Encrypts the stored tokens. `dr dotenv setup` generates it |

`exchange_audience` and `token_url` go together: both or neither. `trusted_issuer` alone is fine:
an agent that only calls out needs it, not a card.

## Who has an IdP token

The gateway sets `X-DataRobot-External-Access-Token` only when the caller sent its IdP token as
`Authorization: Bearer`: an API or A2A client. It drops a copy the client sends itself. A browser
session (cookie) never gets one, so XAA doesn't work for a user of the built-in UI on their own
request; it works when their thread still has a stored token from an API or A2A request.

On enclave clusters the Envoy gateway sets the header only for routes of workload type `agent`
or `mcp`.

## The card

With `xaa.exchange_audience` and `xaa.token_url` set, the A2A card publishes the token endpoint and scopes in
`securitySchemes.oauth2`, and the rest in an extension:

```json
{
  "securitySchemes": {"oauth2": {"type": "oauth2", "flows": {"clientCredentials": {
    "tokenUrl": "https://org.okta.com/oauth2/aus1/v1/token", "scopes": {"read_data": "Permission: read_data"}}}}},
  "security": [{"oauth2": ["read_data"]}],
  "capabilities": {"extensions": [{"uri": "urn:ietf:params:oauth:grant-type:jwt-bearer", "params": {
    "ref": {"scheme": "oauth2", "flow": "clientCredentials"},
    "tokenEndpointAuthMethod": "private_key_jwt",
    "tokenExchange": {"grantType": "urn:ietf:params:oauth:grant-type:token-exchange",
      "requestedTokenType": "urn:ietf:params:oauth:token-type:id-jag",
      "trustedIssuer": "https://org.okta.com", "audience": "https://org.okta.com/oauth2/aus1"},
    "tokenRequest": {"grantType": "urn:ietf:params:oauth:grant-type:jwt-bearer",
      "audience": "https://agents.example/my-agent"}}}]}
}
```

- Without them: `securitySchemes.bearerAuth` (a DataRobot API token) instead.
- Deployed: `urn:datarobot:agent:identity:internal` with `workload_id`.
- `A2A_EXTERNAL_ID`: `urn:datarobot:agent:identity:external` with `id`.
- The extension carries `"required": false`, the A2A default.

## Inbound: the audience check

The gateway has already checked the token's signature. The agent checks only that the token is
for this agent. It runs on every API, so any run that may exchange the token was checked. It
reads `X-DataRobot-External-Access-Token` only; `Authorization` carries DataRobot credentials
and is never read.

```mermaid
%%{init: {"themeCSS": "rect.actor[name=AC], rect.actor[name=API] { fill: rgba(59,130,246,0.25); stroke: #1d4ed8; } rect.actor[name=GW] { fill: rgba(34,197,94,0.25); stroke: #15803d; } rect.actor[name=C] { fill: rgba(245,158,11,0.25); stroke: #b45309; }"}}%%
sequenceDiagram
  autonumber
  participant C as Caller
  participant GW as Gateway
  participant AC as AudienceCheck
  participant API as API server
  C->>GW: request with IdP token
  GW->>GW: check signature, issuer, expiry
  GW->>AC: X-DataRobot-External-Access-Token
  alt no IdP token
    AC->>API: pass, a DataRobot API token
  else aud has xaa.token_audience
    AC->>API: pass
  else another aud
    AC-->>C: 401
  else not a JWT
    AC-->>C: 422
  end
```

## Where the token lives

Request tokens exist only while their request does. A run can need them later: a run started
over A2A with the user's IdP token, paused, then approved from the browser, which sends none.
So the API server keeps them with the thread, encrypted, in the Agent State Service (the Memory
Service; in-process locally) when it starts the run. The runner that picks the run up, on any
replica, reads them from there.

```mermaid
%%{init: {"themeCSS": "rect.actor[name=API], rect.actor[name=R] { fill: rgba(59,130,246,0.25); stroke: #1d4ed8; } rect.actor[name=DS] { fill: rgba(34,197,94,0.25); stroke: #15803d; } rect.actor[name=U], rect.actor[name=OKTA], rect.actor[name=T] { fill: rgba(245,158,11,0.25); stroke: #b45309; }"}}%%
sequenceDiagram
  autonumber
  participant U as User
  participant API as API server
  participant R as Runner
  participant DS as Agent State Service
  participant OKTA as Okta
  participant T as Remote agent or MCP server
  U->>API: request with IdP token
  API->>DS: store the IdP token, encrypted
  API->>R: start the run
  R->>R: IdP token from the chain, the request header
  R->>OKTA: token exchange, signed with the agent key
  OKTA-->>R: ID-JAG
  R->>OKTA: JWT bearer grant
  OKTA-->>R: access token for this target
  R->>T: call with the access token
  R-->>U: paused, waiting for approval
  Note over U,R: later, the approval comes without the IdP token
  U->>API: approval
  API->>R: resume the run, on any replica
  R->>DS: IdP token from the chain, the stored one
  DS-->>R: ciphertext, decrypted by the runner
  R->>OKTA: exchange again, as above
  R->>T: call with the new access token
  R->>DS: run completed, delete the stored token
```

- Why the IdP token, not exchanged ones: an exchanged token is per target, with the audience and
  scopes from that target's card or metadata, and a run finds its targets as it goes. So the
  exchange happens at each call.
- What is stored: every token `ForwardedHeaders` serves, that is the IdP token and the providers
  in `credentials.header_providers`. One document per user and thread, namespace `request_tokens`.
- Encryption: AES-GCM with a key derived from `SESSION_SECRET_KEY` (HKDF-SHA256, info
  `run-token-encryption`), separate from the cookie and signing keys. The user scope, thread id
  and provider are the associated data, so a ciphertext copied elsewhere doesn't decrypt.
- Order: a token on the current request wins. The stored one is the chain's `stored` resolver,
  right after `headers`.
- Lifetime: the token's JWT `exp`, else one hour. Deleted when the run completes, fails or is
  cancelled. A paused or interrupted run keeps it.
- Rotation: `SESSION_SECRET_KEY_PREVIOUS` still decrypts. A short key fails at startup. No
  `SESSION_SECRET_KEY`: nothing is stored.
- Each use is logged at INFO, with the provider and thread, never the value.

## Outbound: A2A

```mermaid
%%{init: {"themeCSS": "rect.actor[name=RUN], rect.actor[name=CL] { fill: rgba(59,130,246,0.25); stroke: #1d4ed8; } rect.actor[name=RA], rect.actor[name=ORG], rect.actor[name=CAS] { fill: rgba(245,158,11,0.25); stroke: #b45309; }"}}%%
sequenceDiagram
  autonumber
  participant RUN as Runner
  participant CL as a2a client
  participant RA as Remote agent
  participant ORG as Okta org AS
  participant CAS as Okta custom AS
  RUN->>CL: delegate, auth xaa
  CL->>CL: IdP token from the chain, header or stored
  opt card not fetched at startup
    CL->>RA: GET agent card at the configured URL, Bearer IdP token
    RA-->>CL: card
  end
  CL->>CL: settings from the card, oauth2 scheme and XAA extension
  CL->>ORG: step 1, token exchange with IdP token and client assertion
  ORG-->>CL: ID-JAG
  CL->>CAS: step 2, JWT bearer grant with ID-JAG and client assertion
  CAS-->>CL: access token for the remote
  CL->>RA: SendMessage, Bearer access token
  RA-->>CL: task
```

On first use the card URL gets the caller's raw IdP token, as in v1. A registry lookup sends it
to DataRobot instead. The risk: [a2a client](../../plugins/a2a/README.md#client).

With no IdP token on the request or stored, the run pauses with `credential_required`
(`acquire.method: signin`). The answer is a new request: with the token on it, the call goes on;
without, it ends with an error result. It asks once per call. A failed step is logged with the
step and Okta's reason, never a token; the model gets only the error type.

## Outbound: MCP

Every server's tools are listed once per run, with the caller's headers, so each user sees what
their own credentials open. An XAA server gets the exchanged token for the listing and for each
call, and nothing else. The run exchanges once per server ([The exchange](#the-exchange)).

```mermaid
%%{init: {"themeCSS": "rect.actor[name=RUN] { fill: rgba(59,130,246,0.25); stroke: #1d4ed8; } rect.actor[name=MS], rect.actor[name=OKTA] { fill: rgba(245,158,11,0.25); stroke: #b45309; }"}}%%
sequenceDiagram
  autonumber
  participant RUN as Runner
  participant MS as MCP server
  participant OKTA as Okta
  Note over MS: the customer's own server
  Note over RUN,MS: per run, on its first model call
  opt settings not read yet
    RUN->>MS: GET /.well-known/oauth-protected-resource
    MS-->>RUN: cross_application_access and scopes_supported
  end
  RUN->>OKTA: steps 1 and 2 with the caller's IdP token
  OKTA-->>RUN: access token for the server
  RUN->>MS: tools/list, Bearer access token
  Note over RUN,MS: per tool call, same run
  RUN->>MS: tools/call, Bearer the same access token
```

- The settings come from the server's protected resource metadata
  ([RFC 9728](https://www.rfc-editor.org/rfc/rfc9728)). The server's `xaa` set: no metadata fetch.
- The scopes are `scopes_supported`: what the exchange and the tools need. The block's own
  `token_request.scopes` alone gives a token that opens no tool.
- The metadata is read on the first run that needs it, then kept. A failed read leaves the server
  out of the runs in the next 60 s, with a warning; the run after that reads again.
- The metadata read, both exchange steps (`http` and `okta_sdk`), the MCP tool listing and the
  first-use A2A card and registry fetches retry transient errors (connect errors, timeouts, 429, 502 to 504) with the app's `RetryTransport`.
  A2A messages and MCP tool calls retry connect errors only: a repeated call could do the work twice.
- With no IdP token, the run pauses with `credential_required` before the model sees any tool,
  as for A2A. Answered without a token, or after a failed listing, that server has no tools for
  the run.

## The exchange

```mermaid
%%{init: {"themeCSS": "rect.actor[name=R] { fill: rgba(59,130,246,0.25); stroke: #1d4ed8; } rect.actor[name=ORG], rect.actor[name=AS], rect.actor[name=T] { fill: rgba(245,158,11,0.25); stroke: #b45309; }"}}%%
sequenceDiagram
  autonumber
  participant R as Runner
  participant ORG as Okta org AS
  participant AS as Target's AS
  participant T as Target agent or MCP server
  R->>ORG: token exchange (RFC 8693), user's IdP token
  ORG-->>R: ID-JAG for the target's audience
  R->>AS: JWT bearer grant (RFC 7523), the ID-JAG
  AS-->>R: access token
  R->>T: call with Authorization Bearer
```

Blue is the agent, amber is external.

1. [RFC 8693](https://www.rfc-editor.org/rfc/rfc8693) token exchange at
   `{trusted_issuer}/oauth2/v1/token`: the user's IdP token for an ID-JAG.
2. [RFC 7523](https://www.rfc-editor.org/rfc/rfc7523) JWT bearer grant at the target's token
   endpoint: the ID-JAG for an access token.

Both steps are signed with a `private_key_jwt` client assertion
([RFC 7523 section 2.2](https://www.rfc-editor.org/rfc/rfc7523#section-2.2)): `iss` and `sub`
are `IDP_AGENT_ID`, `aud` is the token endpoint.

An expired IdP token counts as none: the chain skips it, and the run pauses for sign-in. The
exchange also refuses a token more than 30 s past its `exp` (`SubjectTokenExpired`), without
calling Okta.

| `xaa.token_exchange_impl` | Sends | Step 2 endpoint |
|---|---|---|
| `okta_sdk` (default) | okta-client-python `CrossAppAccessFlow` | Found by discovery on the exchange audience |
| `http` | Two form posts | `tokenUrl` from the card or metadata |

A run keeps the access token for a target (remote agent or MCP server) in memory for at most
`CREDENTIAL_CACHE_SECONDS` (60 s) after the exchange, and never within 60 s of its `exp`; then the
next call exchanges again. A token with no readable `exp` is not reused. An expired caller token
gets no reused token: the check above runs first. Nothing exchanged is stored or shared between
runs. A token the target rejects (401 or 403) is dropped, and only that target's: that call
gets an error result, and the next one exchanges again.

## Limitations

- An exchanged token lives up to a minute after the call that needed it, not "no token cached
  beyond the call" (IDN-7). `CREDENTIAL_CACHE_SECONDS=0` exchanges on every call: two Okta
  requests with `http`, six with the SDK (two discoveries, two JWKS fetches, two token posts).
- The okta-client-python calls time out after 30 seconds each, like the `http` ones.
