# Deployment

The app deploys as one DataRobot workload with the `dr` CLI, on a use case and a memory space
that Pulumi creates ([Resources](../concepts/resources.md)). The
[Workload API](https://docs.datarobot.com/en/docs/api/reference/public-api/workloads.html) runs
containers on DataRobot, and `dr workload up` builds the image server-side from the repo's
`Dockerfile`. For platform tasks, see the [`dr` CLI docs](https://docs.datarobot.com/en/docs/agentic-ai/cli/index.html)
and the [DataRobot agent skills](https://github.com/datarobot-oss/datarobot-agent-skills).

## Prerequisites

Deploying needs the `dr` CLI, Pulumi and DataRobot credentials.

- `dr` CLI 0.22.0 or later, with `DATAROBOT_CLI_FEATURE_WORKLOAD=true`.
- `DATAROBOT_ENDPOINT` in the `/api/v2` form, such as `https://app.datarobot.com/api/v2`, and
  `DATAROBOT_API_TOKEN` ([API keys](https://docs.datarobot.com/en/docs/platform/acct-settings/api-key-mgmt.html)),
  or a `dr auth login`.
- [Pulumi](https://www.pulumi.com/docs/install/), logged in (`pulumi login`, or `pulumi login --local`
  with `PULUMI_CONFIG_PASSPHRASE` in `.env`). `dr start` sets this up.

## The manifest

`.datarobot.yaml` declares the workload: the artifact spec, env vars, probes and sizing. After
the first deploy, it also holds the CLI-managed `workloadId`. `dr workload up` compares the
manifest and the working tree with what is running. It rebuilds when code changed, and only rolls
the workload when an env var, probe or sizing changed.

Before your first deploy, rename `my-agent` in `.datarobot.yaml`: the workload name and the
artifact name. `task deploy` writes `useCaseId` and `MEMORY_SPACE_ID` into the file from the
Pulumi stack.

### Env vars

Settings reach the workload as environment variables in the manifest.

- Add settings from [Configuration](../reference/configuration.md) as `environmentVars` entries.
- Write `source: string` on every literal entry, as the committed ones do.
- The `api-key` source injects `DATAROBOT_ENDPOINT` and `DATAROBOT_API_TOKEN`.
- A `dr-credential` source injects a DataRobot credential, which the `env` credential resolver
  reads (see [Credentials](credentials.md#env)).
- `SESSION_SECRET_KEY` comes from `.env`: `task deploy` stores it as a DataRobot credential and
  writes a `dr-credential:<id>/apiToken` reference into the infra outputs block, never the key.
- The lines between `# >>> infra outputs` and `# <<< infra outputs` belong to `task deploy`,
  which rewrites them from the Pulumi stack on every deploy. Don't edit them, and don't declare
  those names elsewhere (see [Resources](../concepts/resources.md#passing-a-new-resource-to-the-app)).

## Deploy

Preview the change, then deploy:

```bash
task deploy:plan        # dr workload up --dry-run --diff; creates and changes nothing
task deploy             # pulumi up the deployed stack, then dr workload up
dr workload status
dr workload endpoint
```

Both tasks load `.env` and set `DATAROBOT_CLI_FEATURE_WORKLOAD`. Pass `-- --yes` to `task deploy`
(or set `DATAROBOT_CLI_NON_INTERACTIVE=true`) to skip the prompts.

`task deploy` first runs `pulumi up` on the deployed stack (`INFRA_STACK`, default `prod`),
which creates the use case and the memory space on the first run, and writes their ids into
`.datarobot.yaml`. `task deploy:plan` only copies the ids of a stack that already exists.

Then run the smoke test through the edge:

```bash
task smoke URL="$(dr workload endpoint)"
```

### First deploy

The first `dr workload up` creates the workload and writes its `workloadId` into
`.datarobot.yaml`. Commit it: later deploys use it to find the workload. Without it, every `up`
creates a new workload, because `dr` doesn't adopt one by name.

### Deploy from a fresh clone

Once the `workloadId` is committed, `dr workload up --yes` from any clone deploys onto the same
workload. A repeat `up` with nothing changed prints "Already up to date".

`.datarobot/workload/` is local sync state and is git-ignored. A checkout without it, or whose
state is older than another checkout's deploy, uploads all project files and rebuilds the image
on its first `up`, even when the code is unchanged.

### Drafts

The artifact is a draft: the workload stops 8 hours after a deploy. `dr workload up` starts a
stopped workload and updates it in the same run. `dr workload promote` (or `up --promote`) locks
the artifact to make it permanent. Locking can't be undone.

### What is uploaded

`.drignore` keeps `infra/`, `.github/`, `docs/` and `.cache/` out of the upload, so editing
them never rebuilds the workload.

## Rollouts

On a rollout each pod gets SIGTERM and 30 seconds. The app stops its live runs, records them
`interrupted` and exits in a few seconds; users see the answer stop and continue it with their
next message. See [Shutdown](../concepts/live-runs.md#shutdown).

## Optional: publish an agent card

Deployed as a `type: agent` workload with A2A on, the app is registered in DataRobot's agent-card
registry, where A2A clients and agent discovery find it. The template deploys as `type: service`;
the agent type is opt-in.

1. List `a2a` in `PLUGINS` in `.env` (`task deploy` passes it to the workload). In
   `.datarobot.yaml`, set `artifact.type: agent` and uncomment `a2aEnabled: true` under
   `artifact.spec`.
2. Deploy with `dr workload up`. No `routes` are needed.

Once the workload passes its readiness check, the Workload API fetches the card from the container
at `/a2a/.well-known/agent-card.json` and stores it in the registry. It re-registers it whenever a
new version goes ready. The app publishes nothing itself. To check the row, with the workload
owner's token:

```bash
# <workload id> is the workloadId in .datarobot.yaml
curl -H "Authorization: Bearer $DATAROBOT_API_TOKEN" \
  "$DATAROBOT_ENDPOINT/agentCards/?workloadIds=<workload id>"
```

The row's `agentCard` is the served card.

Things to know before you switch:

- **Feature flag.** Creating an `agent` artifact needs `ENABLE_WORKLOAD_API_AGENT` for your user.
  Without it, the first deploy fails with a 403 "Agent artifacts are not available for the current
  user".
- **A new workload.** An existing workload can't change type, and an artifact keeps the type it was
  created with. To move a `service` deployment to `agent`, give the workload and artifact new names,
  remove the `workloadId` line, deploy, and then delete the old workload. The memory space stays
  the stack's, so threads and app data carry over.
- **No scale-to-zero.** Default scale-to-zero applies only to `service` workloads, so an `agent`
  workload runs all the time.
- **The card's URL.** The registry stores the card the Workload API fetched in-cluster, without the
  edge's forwarded headers. The app then advertises `DATAROBOT_ENDPOINT`'s host plus the workload
  prefix. Set `A2A_PUBLIC_URL` if callers reach the agent at another address.
- **A rejected card leaves no trace.** If the registry rejects the card (it validates against
  A2A 0.3), there's no row, and the workload shows no error. Keep `A2A_SKILLS` small: the card
  must stay under 20 KiB. See the [A2A plugin](../../plugins/a2a/README.md#server).

## Monitoring

With `OTEL_METRICS_ENABLED` and `OTEL_TRACES_ENABLED` set (the committed manifest sets both),
the workload sends metrics and traces to DataRobot. See
[Configuration](../reference/configuration.md#telemetry) and DataRobot's
[agent monitoring docs](https://docs.datarobot.com/en/docs/agentic-ai/agentic-monitor/index.html).
