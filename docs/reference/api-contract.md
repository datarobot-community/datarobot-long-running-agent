# DataRobot API contract

The template needs certain DataRobot APIs and feature flags. It doesn't pin a DataRobot version.
It declares what it calls in `infra/contract.toml`, and `infra/contract.py` checks the
target DataRobot against that list. Any DataRobot release that has everything on the list works.

## When it runs

| Command | When |
|---|---|
| `task start` (`dr start`) | after `.env` is written, before `task install`, so a gap shows up before the long install |
| `pulumi up` of the stack (`task infra:up:dev`, `task infra:up:prod`, so `task start` and `task deploy`) | first thing in `infra/__main__.py`, before any resource is created |
| `task check:contract` | on its own |

It reads `DATAROBOT_ENDPOINT`, `DATAROBOT_API_TOKEN` and `PLUGINS` from the environment, and
`artifact.type` from `.datarobot.yaml`. A DataRobot that meets the contract passes silently.
Otherwise the check prints each gap and stops the task:

```text
The DataRobot at https://dr.example/api/v2 lacks parts of the API this template needs
(infra/contract.toml, contract 1.0.0):
  - Agentic Memory Service: PATCH /{space}/sessions/{session}/events/batch/ is missing
  - feature flag ENABLE_WORKLOAD_API_AGENT is off for this user
```

## What it checks

| Entry | How | Fails when |
|---|---|---|
| `[[spec]]` | Reads the service's OpenAPI spec (`memory/openapi.json`) | an operation, query parameter or top-level request body field is missing |
| `[[route]]` | `GET`s a list route, for APIs that publish no spec | the answer isn't 2xx. A 404 means the API is missing; a 401 or 403 means the token's user can't use it |
| `[[entitlement]]` | `POST entitlements/evaluate/` | DataRobot doesn't know the flag (it answers 422 naming it), or the flag is off |

An entry can be limited by `plugin` (listed in `PLUGINS`), `unless_env` (that variable is unset)
or `artifact_type` (`artifact.type` in `.datarobot.yaml`). The mem0 checks run only with mem0 on,
the OAuth providers check only with oauth on.
The `ENABLE_WORKLOAD_API_AGENT` check runs only for a `type: agent` artifact.

The check doesn't look at response fields, nested request fields or headers. Contract tests that
keep the API backward compatible are separate work.

## Changing the contract

Update `infra/contract.toml` in the same PR as the code that starts or stops calling an API.
Its `version` is semver, and its bump sets the template release's bump:

| Change | Contract | Template release |
|---|---|---|
| A new requirement: an operation, parameter, field, route or flag, or a condition removed so an entry applies more often | major | major (minor while the template is 0.x): a DataRobot that passed may now fail |
| A requirement dropped or narrowed by a new condition | minor | minor: every DataRobot that passed still passes |
| Wording, comments, order | patch | none |
