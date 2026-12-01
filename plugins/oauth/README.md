# OAuth plugin

Lets each user connect their own accounts (GitHub, Snowflake, ...) through
[DataRobot OAuth](https://docs.datarobot.com/en/docs/platform/acct-settings/manage-oauth.html),
so tools can act with the user's own grants. It is the write side of the `platform_oauth`
credential resolver (see [Credentials](../../docs/guides/credentials.md#platform_oauth)).

`oauth` in `PLUGINS` turns it on, and it needs `OAUTH_PROVIDERS`.
`frontend/src/plugins/oauth/` is its browser part.

## Configuration

Set these environment variables to configure the plugin.

| Env var | Default | Purpose |
|---|---|---|
| `OAUTH_PROVIDERS` | Required | DataRobot OAuth providers, such as `github=<provider id>` |
| `OAUTH_REDIRECT_URI` | `<public app URL>/api/oauth/callback` | The callback URL sent to the provider. By default it is derived from `X-Forwarded-*` headers and the workload prefix |
| `OAUTH_PROVIDER_NAMES` | The platform's names | Display names, such as `github=GitHub` |
| `OAUTH_EXAMPLE_TOOLS` / `GITHUB_API_URL` | Off / `https://api.github.com` | `true` adds the example `list_github_repos` tool (needs a `github` provider) and sets the API it calls. Plugin tools join every profile, so it is opt-in |
| `OAUTH_ENDPOINT` | `DATAROBOT_ENDPOINT` | Where `/externalOAuth/` is called. It is sent `DATAROBOT_API_TOKEN`, so point it only at hosts you trust |

## Routes

The plugin serves these routes:

| Route | What it does |
|---|---|
| `GET /api/oauth/providers` | The configured providers and whether the caller is connected |
| `POST /api/oauth/{name}/authorize` | Starts a consent flow. Returns the flow's id (the hash of its state) and the server's start time |
| `GET /api/oauth/callback` | The provider redirects here. Finishes the flow and shows a page that reports the result to the app |
| `DELETE /api/oauth/{name}` | Disconnects the caller from the provider |

## How it works

This section describes what the plugin does on each call.

- For each user and provider, it stores `{authorization_id, account, connected_at}` in the `DocStore`
  under `oauth/<user scope>/<provider>`. It never stores a token.
- Each consent in progress is stored app-wide under `oauth_flow` and read once with `take`.
- The callback rejects a cancelled consent, a replayed or unknown state, a flow older than
  10 minutes, and a flow another user started, each with a 400 page.
- The callback page's message names the flow whenever the flow was found (`flow: null` for a
  link no flow matches). The browser finishes a connect only on its own flow's result, in a popup
  of its own.
- Flows that were never finished are swept when a new one starts, at most once per 10 minutes
  per process, 20 at a time.
- The callback's query (code, state) is redacted in uvicorn's access log.
- A connection that `PlatformOAuth` has dropped counts as not connected in `/providers`.
- Connect and disconnect call `PlatformOAuth.forget`, so the resolver's cache sees the change.

In the browser, `frontend/src/plugins/oauth/` adds the `oauth` credential acquirer (a consent
popup, with the result sent back over a BroadcastChannel or same-origin `postMessage`) and a
Connections panel in the sidebar.

## Local check

Runs against a mock of DataRobot's `/externalOAuth/` service, with no DataRobot OAuth or GitHub:

```bash
uv run uvicorn tests.plugins.oauth.mock_server:app --port 8766
PLUGINS=oauth OAUTH_PROVIDERS=github=mock-github OAUTH_ENDPOINT=http://localhost:8766/api/v2 OAUTH_EXAMPLE_TOOLS=true \
  GITHUB_API_URL=http://localhost:8766 uv run uvicorn backend.main:app --port 8765 2>&1 | tee app.log
uv run python -m tests.plugins.oauth.smoke http://localhost:8765 --mock http://localhost:8766 --app-log app.log
```

`curl localhost:8766/admin/tokens` lists every access token the mock issued, so you can search
the logs for them.

## Limitations

Keep these limits in mind when you use the plugin.

- Disconnecting doesn't revoke the grant at the platform: `AsyncOAuth` has no delete.
