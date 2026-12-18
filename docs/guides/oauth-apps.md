# OAuth apps

`dr start` sets up Google, GitHub and Box for the [OAuth plugin](../../plugins/oauth/README.md):
pick OAuth in its plugins question, then the providers, then enter the client ID and secret of
an OAuth app registered with each. `task start` (`task deploy` for the workload) then has Pulumi
create a DataRobot OAuth provider from them ([infra](../../infra/README.md#oauth-providers)). Each
provider adds an example tool: `list_drive_files`, `list_github_repos` or `list_box_files`.

## Every provider

- **Callbacks.** Register both with the app:
  - Local: `http://localhost:8765/api/oauth/callback`.
  - Workload, after the first deploy: the app's public URL plus `/api/oauth/callback`, which
    differs on Enclave-routed workloads. The app logs the exact value when a user clicks Connect:
    `OAuth authorize <provider>, callback <url>`. A recreated workload needs a new one.
- **Scopes** are DataRobot's defaults for each provider type. Pulumi's `AppOauth` can't change them.
- **Unticking** a provider in `dr start` deletes its DataRobot provider on the following
  `task start`: the current one already loaded its ID and secret.
- **A new client ID** replaces the DataRobot provider on the next `task start` or `task deploy`,
  dropping every user's connection to it. A new secret updates it in place.
- **`dr workload up --sync-env`** would put the IDs and secrets in the container and swap in the dev
  stack's provider IDs: skip it. The workload needs only the IDs Pulumi writes into `.datarobot.yaml`.
- **Who connects:** every connection is made as one DataRobot user. See the plugin's
  [Limitations](../../plugins/oauth/README.md#limitations).

## Google

1. In the Google Cloud console, create an OAuth client of type **Web application** with the
   callbacks above.
2. Enable the Google Drive API in the same project.
3. Pick the audience:

| Audience | What it means |
|---|---|
| Internal, one Workspace | No test users, no grant expiry, no verification |
| External, in Testing | Up to 100 listed test users. Grants expire 7 days after consent |
| External, past Testing | DataRobot asks for `drive.readonly`, a restricted scope, so Google requires verification with a yearly security assessment |

## GitHub

Create an **OAuth App** (not a GitHub App) with the callbacks above. It takes up to 10 callback
URLs. Consent asks for `repo` and `workflow`.

## Box

Create a **Custom App** with **User Authentication (OAuth 2.0)**, add the callbacks as redirect
URIs, and enable the write scope, since DataRobot asks for `root_readwrite`. An enterprise admin
may have to approve the app.
