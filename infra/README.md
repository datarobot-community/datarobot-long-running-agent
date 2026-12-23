# infra/: the use case and the memory space

A [Pulumi](https://www.pulumi.com/) project (Python, uv) for what the agent depends on and
doesn't own. `dr workload` owns the agent itself. The design, with diagrams, is in
[Resources](../docs/concepts/resources.md); this page is how to work in the project.

You don't run Pulumi by hand: `task start` updates the dev stack and `task deploy` the deployed
one. Both load `../.env`, so the provider gets `DATAROBOT_ENDPOINT` and `DATAROBOT_API_TOKEN`.

| Task | Stack | Does |
|---|---|---|
| `task infra:up:dev` (in `task start`) | `<agent name>-dev` | `pulumi up`, which writes the use case and memory space ids into `../.env` |
| `task infra:up:prod` (in `task deploy`) | `<agent name>-prod` | `pulumi up`, which writes `PLUGINS` into `../.deploy.env`. `task deploy` then reads the outputs with `pulumi stack output` |
| `task infra:down:prod` | `<agent name>-prod` | `pulumi destroy`: the use case and memory spaces, with their data |
| `task infra:down:dev` | `<agent name>-dev` | the same, for the dev stack |
| `task infra:up`, `task infra:down` | both | the `-dev` task, then the `-prod` one |

[`stack.py`](stack.py) names the stacks ([One stack per environment](../docs/concepts/resources.md#one-stack-per-environment)).
`infra:up` creates a missing stack, except the prod stack of a deployed agent. `infra:down` removes the stack with its
`Pulumi.<stack>.yaml`. Both run without asking. They need Pulumi logged in
(`pulumi login`, or `pulumi login --local`); `PULUMI_CONFIG_PASSPHRASE` in `../.env` is the
passphrase of a local backend's stacks, and may be empty.

Every `pulumi up` first checks the DataRobot against the API contract (`contract.toml`, checked by
`contract.py`) and stops, before creating anything, if an API or feature flag is missing:
[API contract](../docs/reference/api-contract.md).

Stack settings, set with `pulumi config set --stack <stack>` in this directory:

```bash
pulumi config set --secret apiToken ...    # optional: creates the example ApiTokenCredential
pulumi config set mem0LlmModel ...         # optional: the mem0 space's extraction model
```

## Outputs

| Output | Becomes |
|---|---|
| `DATAROBOT_USE_CASE_ID` | `useCaseId` in the manifest, which links the workload; `DATAROBOT_USE_CASE_ID` in `.env`, where local runs export OTEL |
| `MEMORY_SPACE_ID` | The app's memory space, on the workload and in `.env`. Required by the app |
| `MEM0_SPACE_ID` | The mem0 plugin's space when `PLUGINS` in `../.env` lists `mem0`, else empty. On the workload and in `.env` |
| `OAUTH_PROVIDERS` | The OAuth providers' ids as JSON when `PLUGINS` in `../.env` lists `oauth`, else empty (also empty with no provider). On the workload and in `.env` |
| `API_TOKEN_CREDENTIAL_ID` | Only with `apiToken` set. The id of the example credential; add a manifest entry to use it |
| `SESSION_SECRET_KEY_CREDENTIAL` | A `dr-credential:<id>/apiToken` reference to the credential holding `SESSION_SECRET_KEY` from `../.env`, else empty. The workload's `SESSION_SECRET_KEY` |

`__main__.py` collects these in `outputs` and exports them. For the dev stack it writes the ids to
`../.env` once `pulumi up` resolves them, with `write_dotenv` from `stack_outputs.py` (tests:
`task test:infra`). For the deployed stack, `task deploy` reads every output with
`pulumi stack output --json` (turned into shell exports by `stack.py`) and runs `dr workload up` with them in its environment; the manifest
reads each one as `$NAME`. No deploy writes an id to `../.datarobot.yaml`; it writes only the agent card routes ([public_card.py](public_card.py)).

- Names must look like env vars (`^[A-Z][A-Z0-9_]*$`), or the update fails.
- An output reaches the workload only through a manifest entry that reads it (`value: $NAME`).
- An output that can be missing is exported empty instead, as `MEM0_SPACE_ID` is, so the deployed
  stack's empty value replaces whatever `../.env` holds under that name.
- Export ids, never secrets: store the secret as a DataRobot credential and export its id, as
  `API_TOKEN_CREDENTIAL_ID` does.

## The use case

The stack reuses the use case in `DATAROBOT_DEFAULT_USE_CASE` (from `../.env`; Pulumi only reads
it, and a bad id fails the update) or else creates `Long-running agent [<stack>]`.
`pulumi destroy` deletes a use case the stack created, with its traces and logs.

## mem0 space

When `PLUGINS` in `../.env` lists `mem0`, the stack creates the mem0 plugin's dedicated long-term
memory space and exports `MEM0_SPACE_ID`. Removing `mem0` from `PLUGINS` deletes the space, with its memories, on
the next update. The space is created with `llm_model_name`: the stack's `mem0LlmModel`, else
`MEM0_LLM_MODEL` from `../.env`, else `anthropic/claude-haiku-4-5-20251001` (a non-reasoning
model, which the Memory Service recommends for extraction). The model is fixed when the space is
created. `MEM0_SPACE_ID` wins over `MEM0_SPACE_KEY`.

## OAuth providers

When `PLUGINS` in `../.env` lists `oauth`, the stack creates a DataRobot OAuth provider for each of
Google, GitHub and Box whose `<P>_CLIENT_ID` and `<P>_CLIENT_SECRET` are in `../.env`
([OAuth apps](../docs/guides/oauth-apps.md)), and exports their ids as `OAUTH_PROVIDERS`, such as
`{"google": {"id": "...", "display_name": "Google"}}`. Removing a provider's ID and secret from
`../.env`, or deploying from a `.env` without them, deletes that provider, with every user's
connection, on the next update. Removing `oauth` from `PLUGINS` deletes them all and exports
`OAUTH_PROVIDERS` empty.

The stack's `Pulumi.<stack>.yaml` files are git-ignored. `infra/` is also in `../.drignore`,
so editing it never uploads code to the workload or rebuilds it.
