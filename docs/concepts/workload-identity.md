# Workload identity

Without `DATAROBOT_API_TOKEN`, the app calls DataRobot as its workload. An Agent Runtime Grid has no
API keys, so this is how the agent authenticates there. `Settings.app_token` returns
`DATAROBOT_API_TOKEN` when it is set, else the workload's token from `core/workload_token.py`.

## Pieces

```mermaid
flowchart LR
  WAPI[Workload API] --> LRS[LRS operator]
  WAPI --> HYD[Hydra]
  LRS --> API
  LRS --> R
  subgraph AGENT[Agent workload]
    API[API server] --> WT[WorkloadToken]
    R[Runner] --> WT
  end
  WT --> HYD
  API --> GW[Gateway]
  R --> GW
  GW --> MEM[(Memory Service)]
  GW --> LLM[LLM Gateway]
  GW --> OT[OTel collector]
  classDef agent fill:#dbeafe,stroke:#1d4ed8,color:#111
  classDef dr fill:#dcfce7,stroke:#15803d,color:#111
  style AGENT fill:none,stroke:#1d4ed8
  class API,R,WT agent
  class GW,WAPI,HYD,LRS,MEM,LLM,OT dr
```

Blue: the agent. Green: DataRobot.

| Piece | Role |
|---|---|
| Workload API | With `WORKLOAD_IDENTITY_ENABLED` and `private_key_jwt`, creates a Hydra client per workload and a key per pod. Gives every container `DATAROBOT_CLIENT_PRIVATE_KEY`, `DATAROBOT_CLIENT_KEY_ID`, `DATAROBOT_CLIENT_KEY_ALG` |
| LRS operator | Gives every container `DATAROBOT_CLIENT_ID`, and `DATAROBOT_OAUTH_TOKEN_ENDPOINT` / `DATAROBOT_OAUTH_CLIENT_ASSERTION_AUDIENCE` when its config sets them |
| `WorkloadToken` | One per process. Gets the token from Hydra and renews it |
| Gateway, Memory Service, LLM Gateway, OTel collector | Take the token as `Authorization: Bearer` (OTLP: `X-DataRobot-Api-Key`) |

## Getting and renewing the token

```mermaid
%%{init: {"themeCSS": "rect.actor[name=A], rect.actor[name=WT] { fill: rgba(59,130,246,0.25); stroke: #1d4ed8; } rect.actor[name=WAPI], rect.actor[name=LRS], rect.actor[name=HYD], rect.actor[name=GW] { fill: rgba(34,197,94,0.25); stroke: #15803d; }"}}%%
sequenceDiagram
  autonumber
  participant WAPI as Workload API
  participant LRS as LRS operator
  participant A as API server, Runner
  participant WT as WorkloadToken
  participant HYD as Hydra
  participant GW as Gateway
  WAPI->>HYD: create the workload's client
  WAPI->>LRS: start the pod, with the key
  LRS->>A: env with client id and key
  A->>WT: app_token, on a call to DataRobot
  opt token endpoint not set
    WT->>HYD: OIDC discovery for token_endpoint
  end
  WT->>WT: sign a private_key_jwt assertion
  WT->>HYD: client_credentials, audience the public API
  HYD-->>WT: token, sub the workload, lives 7 days
  WT-->>A: token
  A->>GW: call with Bearer token
  Note over A,WT: later calls reuse the token
  alt the token is an hour old
    WT-->>A: the held token
    WT->>HYD: renew as above, in the background
  else renewal fails
    WT-->>A: the held token until it expires, then an error, retry after 30 s
  end
```

- The LLM, Memory Service and OTLP clients read `app_token` on each call, so they get the renewed
  token. PlatformOAuth and the plugins read it once, at startup: a workload that uses them must
  restart within the token's 7 days.
- Only a call with no valid token waits for Hydra: the first one, or one after the token expired.
- Calls are as the workload, not the user. Each user's memory stays separate because the app keys
  it by the caller's `x-datarobot-user-id` ([User isolation](architecture.md#user-isolation)).
- The Memory Service shows a space only to its creator. A space created as a person (`task deploy`
  runs Pulumi as you) answers 404 to the workload's token.

## Deploying

One manifest deploys to both. On DataRobot SaaS, Workload API has workload identity off, and
`- source: api-key` gives the agent its token. On an Agent Runtime Grid, which has no API keys,
Workload API skips that entry and the agent uses its workload token.
