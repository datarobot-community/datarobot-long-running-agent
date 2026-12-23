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
  UC -- "DATAROBOT_USE_CASE_ID" --> D[task deploy]
  MS -- "MEMORY_SPACE_ID" --> D
  D -- "env of dr workload up" --> M[".datarobot.yaml ($NAME)"]
  M --> WL
  UC -- "DATAROBOT_USE_CASE_ID" --> E[.env]
  MS -- "MEMORY_SPACE_ID" --> E
  E --> L[Local run]
```

Ids flow one way, from Pulumi to the app. Nothing flows back.

## What exists

| Resource | Owner | Created by | Reaches the app as | Deleted by |
|---|---|---|---|---|
| Use case | Pulumi | `task start`, `task deploy` | `useCaseId: $DATAROBOT_USE_CASE_ID` in `.datarobot.yaml`; `DATAROBOT_USE_CASE_ID` in `.env` | `task infra:down` |
| Memory space | Pulumi | `task start`, `task deploy` | `MEMORY_SPACE_ID` | `task infra:down`, with all its threads |
| Mem0 memory space | Pulumi, if `PLUGINS` in `.env` lists `mem0` | the same | `MEM0_SPACE_ID` | `task infra:down`, or the next update after `mem0` leaves `PLUGINS` |
| OAuth providers (Google, GitHub, Box) | Pulumi, if `PLUGINS` in `.env` lists `oauth`, one per provider whose client ID and secret are in `.env` | the same | `OAUTH_PROVIDERS` | `task infra:down`, or the next update without its ID and secret or after `oauth` leaves `PLUGINS`, with every user's connection |
| Example API token credential | Pulumi, if `apiToken` is set | the same | `API_TOKEN_CREDENTIAL_ID`, once you add an entry for it | `task infra:down` |
| `SESSION_SECRET_KEY` credential | Pulumi, if `SESSION_SECRET_KEY` is in `.env` | the same | `SESSION_SECRET_KEY`, from the `SESSION_SECRET_KEY_CREDENTIAL` output (a `dr-credential:` reference) | `task infra:down` |
| Artifact and image | `dr workload` | `task deploy` | | `dr workload delete --purge` |
| Workload | `dr workload` | `task deploy` | `WORKLOAD_ID`, set by the platform | `dr workload delete` |

`DATAROBOT_DEFAULT_USE_CASE` in `.env` makes the stack reuse an existing use case. Pulumi then
only reads it and never deletes it.

## One stack per environment

Local runs and the deployment never share a memory space or a use case.

| Stack | Name | Updated by | Ids reach the app through |
|---|---|---|---|
| Dev | `<agent name>-dev`, or `INFRA_DEV_STACK` | `task start` | `.env`, written by Pulumi |
| Deployed | `<agent name>-prod`, or `INFRA_STACK` | `task deploy` | the environment of `dr workload up`, which fills `$NAME` in `.datarobot.yaml` |

The agent's name is `name` in `.datarobot.yaml`. `dr start` asks for it and creates both stacks, still empty. If either
exists, it stops: another agent on your Pulumi account has the name, so pick a different one. In another clone, give
`dr start` the same name: it stops on a different one.

- Developers of one agent who share a Pulumi organization share its dev stack too. For a dev stack of your own, set
  `INFRA_DEV_STACK` in `.env`.
- `task deploy` stops when `.datarobot.yaml` has a `workloadId` but the deployed stack is not found: a new stack would
  move the agent to an empty memory space. Log in to the Pulumi account that has the stack. After a rename, set
  `INFRA_STACK` to the old stack's name wherever you deploy from.
- Start a new agent from the template, not from a copy of a deployed agent: the copy deploys over the original.

The LLM is the same in both: `.datarobot.yaml` reads `LLM_MODEL` and `LLM_WORKLOAD_ID` from `.env`,
which `task deploy` loads.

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
  P->>P: write PLUGINS into .deploy.env
  T->>P: pulumi stack output (the ids)
  T->>C: dr workload up, with the ids in its environment
  C->>C: fill $NAME in .datarobot.yaml
  C->>D: build the image, create or roll the workload, link it to the use case
```

A second `task deploy` with nothing changed changes nothing: Pulumi finds no difference, and
`dr workload up` fills in the same ids and reports "Already up to date". No deploy writes an id to
a tracked file: `.datarobot.yaml` holds `$NAME` references, never values.

Commit `.datarobot.yaml` after the first deploy, which writes its `workloadId`, so other clones
deploy the same workload. They get the same resources from the same Pulumi stack, so Pulumi's
state must be shared too: use a shared backend (Pulumi Cloud, or a bucket) for a team.

A bare `dr workload up` fails on the unset `$MEMORY_SPACE_ID` and `$DATAROBOT_USE_CASE_ID`: deploy
with `task deploy`, which sets them, and preview with `task deploy:plan`.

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

Then give the workload an entry for it in `.datarobot.yaml`, under `environmentVars`:

```yaml
- source: string
  name: MY_THING_ID
  value: $MY_THING_ID
```

`task deploy` puts every output in the environment of `dr workload up`, which fills in the value.
An unset `$NAME` fails the deploy; write `${MY_THING_ID:-}` for an output that can be missing.
Export ids, never secrets: store a secret as a DataRobot credential and export the credential's
id.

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
