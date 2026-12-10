# Resources

Which DataRobot resources the app has, who creates each one, and how their ids reach the app.

## The rule

- **`dr workload` owns the agent.** It builds the image, creates the workload, rolls a new
  version, promotes, stops, starts and diagnoses it. That is a lifecycle, and Pulumi has no
  commands for one.
- **Pulumi owns what the agent depends on.** The use case and the memory space are created once,
  outlive every deploy, and are described well as desired state.
- **The app creates nothing.** It reads ids and fails at start-up without them.

```mermaid
flowchart LR
  subgraph P["Pulumi (infra/)"]
    UC[Use case]
    MS[Memory space]
  end
  subgraph W["dr workload"]
    A[Artifact] --> WL[Workload]
  end
  UC -- "useCaseId" --> M[.datarobot.yaml]
  MS -- "MEMORY_SPACE_ID" --> M
  M --> WL
  UC -- "DATAROBOT_USE_CASE_ID" --> E[.env]
  MS -- "MEMORY_SPACE_ID" --> E
  E --> L[Local run]
```

Ids flow one way, from Pulumi to the app. Nothing flows back.

## What exists

| Resource | Owner | Created by | Reaches the app as | Deleted by |
|---|---|---|---|---|
| Use case | Pulumi | `task start`, `task deploy` | `useCaseId` in `.datarobot.yaml`; `DATAROBOT_USE_CASE_ID` in `.env` | `task infra:down` |
| Memory space | Pulumi | `task start`, `task deploy` | `MEMORY_SPACE_ID` | `task infra:down`, with all its threads |
| Mem0 memory space | Pulumi, if `PLUGINS` in `.env` lists `mem0` | the same | `MEM0_SPACE_ID` | `task infra:down`, or the next update after `mem0` leaves `PLUGINS` |
| Example API token credential | Pulumi, if `apiToken` is set | the same | `API_TOKEN_CREDENTIAL_ID` | `task infra:down` |
| `SESSION_SECRET_KEY` credential | Pulumi, if `SESSION_SECRET_KEY` is in `.env` | the same | `SESSION_SECRET_KEY` (a `dr-credential:` reference) | `task infra:down` |
| Artifact and image | `dr workload` | `task deploy` | | `dr workload delete --purge` |
| Workload | `dr workload` | `task deploy` | `WORKLOAD_ID`, set by the platform | `dr workload delete` |

`DATAROBOT_DEFAULT_USE_CASE` in `.env` makes the stack reuse an existing use case. Pulumi then
only reads it and never deletes it.

## One stack per environment

Local runs and the deployment never share a memory space or a use case.

| Stack | Name | Updated by | Ids written to |
|---|---|---|---|
| Dev | `INFRA_DEV_STACK`, default `dev` | `task start` | `.env` |
| Deployed | `INFRA_STACK`, default `prod` | `task deploy` | `.datarobot.yaml` |

A second deployment is a second stack: set `INFRA_STACK` and give the workload its own name.

The LLM is the same in both: `task deploy` passes `LLM_MODEL` and `LLM_WORKLOAD_ID` from `.env` to
the workload, through the stack's outputs.

## Local set-up

```mermaid
sequenceDiagram
  autonumber
  participant U as You
  participant T as task start
  participant P as Pulumi
  participant D as DataRobot
  U->>T: dr start
  T->>T: dr dotenv setup, install
  T->>P: pulumi up (dev stack)
  P->>D: create use case, memory space
  P->>P: write DATAROBOT_USE_CASE_ID, MEMORY_SPACE_ID to .env
  U->>T: task dev
  Note over T: the backend reads .env
```

`dr start` checks that Pulumi is installed (`.datarobot/cli/versions.yaml`) and opens Pulumi's
login when you are not logged in. With a local backend (`pulumi login --local`) it asks for a
passphrase and keeps it in `.env`.

## Deploy

```mermaid
sequenceDiagram
  autonumber
  participant U as You
  participant T as task deploy
  participant P as Pulumi
  participant C as dr workload up
  participant D as DataRobot
  U->>T: task deploy
  T->>P: pulumi up (deployed stack)
  P->>D: create or update use case, memory space
  P->>P: write useCaseId and MEMORY_SPACE_ID into .datarobot.yaml, PLUGINS into .deploy.env
  T->>C: dr workload up
  C->>D: build the image, create or roll the workload, link it to the use case
```

A second `task deploy` with nothing changed changes nothing: Pulumi finds no difference, the
manifest is rewritten to the same text, and `dr workload up` reports "Already up to date".

Commit `.datarobot.yaml` after the first deploy. It holds the `workloadId`, `useCaseId` and the
infra outputs block, so other clones deploy the same workload on the same resources. Pulumi's
state is not in the repo: use a shared backend (Pulumi Cloud, or a bucket) for a team.

### Build settings

`dr workload up` builds the image from the uploaded tree, without build args, and uploads neither
`.env` nor `.datarobot.yaml`. So a value the build needs goes in `.deploy.env`: Pulumi writes it in
`task deploy`, git ignores it, and the upload includes it. It holds `PLUGINS` (which plugins'
libraries the image installs) and never a secret. A changed value changes the tree, so the next
deploy rebuilds. The build fails without the file: deploy with `task deploy`, not a bare
`dr workload up`.

## The use case link

`useCaseId` at the top of `.datarobot.yaml` links the workload to the stack's use case.

- dr 0.22.0 and later check the link on every deploy and add it to a workload that already
  exists. Earlier releases send `useCaseId` only when the workload is first created.
- A use case that has Enclaves refuses the link until the manifest sets
  `runtime.enclaveSelectionPolicy`.
- With `WORKLOAD_REQUIRE_USE_CASE` on for the organization, a workload without a use case can't
  be created without the Hub permission. The link is why this template deploys there.

Memory spaces and credentials can't be linked to a use case: neither the provider nor the API
has a field for it.

## Passing a new resource to the app

Declare it in `infra/__main__.py` and add its id to `outputs` under an env-var-shaped name:

```python
outputs["MY_THING_ID"] = thing.id
```

The next `task deploy` exports it and writes it between `# >>> infra outputs` and
`# <<< infra outputs` in `.datarobot.yaml`. Removing it removes the variable. Export ids, never
secrets: store a secret as a DataRobot credential and export the credential's id.

## Cleaning up

```bash
task teardown                   # the workload, then the deployed stack: the two lines below
dr workload delete --purge      # the workload, its artifact and image
task infra:down:prod    # the deployed stack: use case, memory spaces, their data
task infra:down:dev     # the dev stack
task infra:down         # both
```

Delete the workload first: it is linked to the use case.

## Not covered

- **The Mem0 plugin** can still create its space by `MEM0_SPACE_KEY` when it runs without
  `MEM0_SPACE_ID`. The supported way is `mem0` in `PLUGINS` in `.env`: Pulumi creates the space and
  `task deploy` passes `PLUGINS` and the id to the workload.
- **Memory spaces from before this change** were adopted by `MEMORY_SPACE_KEY`. The stack creates
  a new, empty one; nothing is migrated.
