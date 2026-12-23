# Deployment

The app deploys as one DataRobot workload with the `dr` CLI, on a use case and a memory space
that Pulumi creates ([Resources](../concepts/resources.md)). The
[Workload API](https://docs.datarobot.com/en/docs/api/reference/public-api/workloads.html) runs
containers on DataRobot, and `dr workload up` builds the image server-side from the repo's
`Dockerfile`. For platform tasks, see the [`dr` CLI docs](https://docs.datarobot.com/en/docs/agentic-ai/cli/index.html)
and the [DataRobot agent skills](https://github.com/datarobot-oss/datarobot-agent-skills).

## Prerequisites

Deploying needs the `dr` CLI, Pulumi and DataRobot credentials.

- `dr` CLI 0.26.0 or later, with `DATAROBOT_CLI_FEATURE_WORKLOAD=true`.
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

`dr start` asks for the agent's name and writes it as the workload and artifact name, in place of
`my-agent`. Commit it. Ids such as `useCaseId` and `MEMORY_SPACE_ID` stay `$NAME` references in the
file: `task deploy` sets them from the Pulumi stack, and `dr workload up` fills them in.

### Env vars

Env-var settings reach the workload through the manifest. `workflow.yaml` is in the image; a
`${VAR}` in it reads an env var set here.

- Add settings from [Configuration](../reference/configuration.md) as `environmentVars` entries.
- Write `source: string` on every literal entry, as the committed ones do.
- The platform injects `DATAROBOT_ENDPOINT`. The `api-key` source injects `DATAROBOT_API_TOKEN`.
- An Agent Runtime Grid has no API keys: Workload API skips the `api-key` entry there, and the app
  calls DataRobot as its workload ([Workload identity](../concepts/workload-identity.md)).
- A `dr-credential` source injects a DataRobot credential, which the `env` credential resolver
  reads (see [Credentials](credentials.md#env)).
- A `$NAME` or `${NAME}` value is read from the environment of `dr workload up` (dr 0.26.0 or
  later): the stack's outputs from `task deploy`, and `.env`. An unset one fails the deploy;
  `${NAME:-}` sends an empty value instead, which the app reads as unset. `$$` is a literal `$`.
- `SESSION_SECRET_KEY` comes from `.env`: `task deploy` stores it as a DataRobot credential, and
  the entry reads a `dr-credential:<id>/apiToken` reference to it, never the key.
- To pass a new stack output, see [Resources](../concepts/resources.md#passing-a-new-resource-to-the-app).
- The lines between `# >>> infra routes` and `# <<< infra routes` belong to `task deploy`
  (see [A public agent card](#optional-a-public-agent-card)).

## Deploy

```bash
task deploy             # pulumi up the deployed stack (checks the API contract first), then dr workload up
task deploy:plan        # before a later deploy: dr workload up --dry-run --diff; creates and changes nothing
dr workload status
dr workload endpoint
```

Both tasks run `dr dotenv update` (a fresh token from your `dr` login), load `.env` and set
`DATAROBOT_CLI_FEATURE_WORKLOAD`. `task teardown` and the `infra:` tasks refresh the token too.
Pass `-- --yes` to `task deploy` (or set `DATAROBOT_CLI_NON_INTERACTIVE=true`) to skip the prompts.

`task deploy` first runs `pulumi up` on the deployed stack ([its name](../concepts/resources.md#one-stack-per-environment)),
which creates the use case and the memory space on the first run. `task deploy:plan` needs that stack, so it works
after the first `task deploy`.

Then run the E2E tests through the edge:

```bash
task e2e URL="$(dr workload endpoint)"
```

### First deploy

The first `dr workload up` creates the workload and writes its `workloadId` into
`.datarobot.yaml`. Commit it: later deploys use it to find the workload. Without it, every `up`
creates a new workload, because `dr` doesn't adopt one by name.

### Deploy from a fresh clone

Once the `workloadId` is committed, `task deploy -- --yes` from any clone deploys onto the same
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
2. Deploy with `task deploy`.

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
  remove the `workloadId` line, set `INFRA_STACK` in `.env` to the current stack's name, deploy, and then
  delete the old workload. The memory space stays the stack's, so threads and app data carry over.
- **No scale-to-zero.** Default scale-to-zero applies only to `service` workloads, so an `agent`
  workload runs all the time.
- **The card's URL.** The registry stores the card the Workload API fetched in-cluster, without the
  edge's forwarded headers. The app then advertises `DATAROBOT_ENDPOINT`'s host plus the workload
  prefix. Set `A2A_PUBLIC_URL` if callers reach the agent at another address.
- **A rejected card leaves no trace.** If the registry rejects the card (it validates against
  A2A 0.3), there's no row, and the workload shows no error. Keep `a2a.skills` small: the card
  must stay under 20 KiB. See the [A2A plugin](../../plugins/a2a/README.md#server).

### On the Agent Runtime Grid

The grid has no monolith: its registry is the agent-discovery service, which the Workload API
registers cards with as above, and which the gateway serves at `/api/v2/discovery/agentCards/`.
Subagents looked up by `registry` (`a2a.agents.<name>.registry`) ask `DATAROBOT_ENDPOINT` +
`/agentCards/` by default, which the grid serves only when agent-discovery also claims that path
(its chart's `apiGateway.claimAgentCardsPath`). Otherwise set the path in `.env`; local runs read
it from there, and `task deploy` passes it to the workload (`.datarobot.yaml` lists it as
`${AGENT_CARD_REGISTRY_PATH:-}`):

```bash
AGENT_CARD_REGISTRY_PATH=/discovery/agentCards/
```

The other `AGENT_CARD_REGISTRY_*` settings reach the workload only if you add an entry for them to
`.datarobot.yaml` the same way.

To check the row there, use the same path: `"$DATAROBOT_ENDPOINT/discovery/agentCards/?workloadIds=<workload id>"`.

## Optional: a public agent card

By default only callers with a DataRobot token get the agent card; anyone else gets 404, as if
there were no agent. To let an A2A client without a token discover the agent:

1. List `a2a` in `PLUGINS` and set `a2a.public_card: true` in `workflow.yaml`, or
   `A2A_PUBLIC_CARD=true` in `.env`, which wins and is passed to the workload. A caller without a
   token then gets the redacted card, with the skills only if `public_card_skills` is on.
2. Deploy with `task deploy`. With the setting on, it writes the card's two paths,
   `/a2a/.well-known/agent-card.json` and the root `/.well-known/agent-card.json` A2A clients fall
   back to, as workload routes with `auth: optional` between the `infra routes` markers in
   `.datarobot.yaml`. The gateway then lets a call without a token through on those paths only,
   and still authenticates one with a token. With it off (the default), the block stays empty,
   and a manifest without the markers deploys as it is.

Check it without a token:

```bash
curl "<workload URL>/.well-known/agent-card.json"
```

What the platform has to allow:

- **Workload routes.** Where they are disabled, the deploy fails with a 403 "Route configuration
  is disabled on this cluster". Leave the public card off for that environment
  (`A2A_PUBLIC_CARD=false` in the `.env` you deploy from).
- **Anonymous discovery at the prediction gateway**, where one serves the workload
  (`$DATAROBOT_ENDPOINT/endpoints/workloads/<workload id>/`). It refuses a call without a token on
  its own unless its keyless discovery is on, an administrator setting
  (`component.gateway.keylessDiscovery.enabled` on the prediction gateway, self-managed installs
  only). The workload's routes still apply behind it.

The registry (`/agentCards/`) is a separate API and always needs a token.

## Monitoring

With `OTEL_METRICS_ENABLED` and `OTEL_TRACES_ENABLED` set (the committed manifest sets both),
the workload sends metrics and traces to DataRobot. See
[Configuration](../reference/configuration.md#telemetry) and DataRobot's
[agent monitoring docs](https://docs.datarobot.com/en/docs/agentic-ai/agentic-monitor/index.html).
