# infra/: the use case and the memory space

A [Pulumi](https://www.pulumi.com/) project (Python, uv) for what the agent depends on and
doesn't own. `dr workload` owns the agent itself. The design, with diagrams, is in
[Resources](../docs/concepts/resources.md); this page is how to work in the project.

You don't run Pulumi by hand: `task start` updates the dev stack and `task deploy` the deployed
one. Both load `../.env`, so the provider gets `DATAROBOT_ENDPOINT` and `DATAROBOT_API_TOKEN`.

| Task | Stack | Does |
|---|---|---|
| `task infra:up:dev` (in `task start`) | `INFRA_DEV_STACK`, default `dev` | `pulumi up`, which writes the use case and memory space ids into `../.env` |
| `task infra:up:prod` (in `task deploy`) | `INFRA_STACK`, default `prod` | `pulumi up`, which writes `useCaseId` and the outputs block into `../.datarobot.yaml` |
| `task infra:down:prod` | `INFRA_STACK`, default `prod` | `pulumi destroy`: the use case and memory spaces, with their data |
| `task infra:down:dev` | `INFRA_DEV_STACK`, default `dev` | the same, for the dev stack |
| `task infra:up`, `task infra:down` | both | the `-dev` task, then the `-prod` one |

Each creates its stack if it is missing and runs without asking. They need Pulumi logged in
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
| `LLM_MODEL`, `LLM_WORKLOAD_ID`, `PLUGINS` | Copied from `../.env` when set, so the workload runs what local runs use |
| `MEM0_SPACE_ID` | Only when `PLUGINS` in `../.env` lists `mem0`. The mem0 plugin's space, on the workload and in `.env` |
| `API_TOKEN_CREDENTIAL_ID` | Only with `apiToken` set. The id of the example credential, on the workload |
| `SESSION_SECRET_KEY` | Only with `SESSION_SECRET_KEY` in `../.env`. A `dr-credential:<id>/apiToken` reference to the credential that holds it, on the workload |

`__main__.py` collects these in `outputs`, exports them, and writes them once `pulumi up` resolves
them, with `write_dotenv` and `write_manifest` from `stack_outputs.py` (tests: `task test:infra`). `INFRA_OUTPUTS`,
set by the tasks above, picks the file; `pulumi preview` and a `pulumi up` by hand write nothing.
Every entry of `outputs` becomes an environment variable of the workload:

- Names must look like env vars (`^[A-Z][A-Z0-9_]*$`), or the update fails.
- Removing an entry removes its variable on the next deploy.
- Non-scalar values are left out.
- Secret outputs are skipped with a warning: the manifest stores literals. Store the secret as a
  DataRobot credential and export its id, as `API_TOKEN_CREDENTIAL_ID` does.
- The update fails, and the manifest stays as it was, if the markers are missing or a name in the
  block is also declared elsewhere in `environmentVars`.
- It logs what it added, changed and removed. Commit the result with the `workloadId`.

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

The stack's `Pulumi.<stack>.yaml` files are git-ignored. `infra/` is also in `../.drignore`,
so editing it never uploads code to the workload or rebuilds it.
