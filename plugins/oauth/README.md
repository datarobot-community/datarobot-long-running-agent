# OAuth plugin

Lets each user connect their own accounts (GitHub, Snowflake, ...) through
[DataRobot OAuth](https://docs.datarobot.com/en/docs/platform/acct-settings/manage-oauth.html),
so tools can act with the user's own grants. It is the write side of the `platform_oauth`
credential resolver (see [Credentials](../../docs/guides/credentials.md#platform_oauth)).

`oauth` in `PLUGINS` turns it on, and it needs at least one provider: `dr start` sets up Google,
GitHub and Box ([OAuth apps](../../docs/guides/oauth-apps.md)), and `workflow.yaml` takes any other.
`frontend/src/plugins/oauth/` is its browser part.

## Configuration

The providers are the core `oauth.providers`; startup fails when there are none. In `workflow.yaml`:

```yaml
oauth:
  providers:
    github:
      id: ${GITHUB_OAUTH_PROVIDER_ID}
      display_name: GitHub
```

| Key | Env var | Default | Purpose |
|---|---|---|---|
| `oauth.providers.<name>` | `OAUTH_PROVIDERS` (JSON), `OAUTH_PROVIDERS_<NAME>_<KEY>` | | The key is the provider's name in tools and routes, such as `github`: lowercase letters, digits and `_` |
| `oauth.providers.<name>.id` | | Required | The DataRobot OAuth provider id |
| `oauth.providers.<name>.display_name` | | The platform's name | What the UI shows |
| `oauth.redirect_uri` | `OAUTH_REDIRECT_URI` | `<public app URL>/api/oauth/callback` | The callback URL sent to the provider. By default it is derived from `X-Forwarded-*` headers and the workload prefix |
| `oauth.example_tools` / `oauth.github_api_url` | `OAUTH_EXAMPLE_TOOLS` / `GITHUB_API_URL` | Off (`true` in `workflow.yaml`) / `https://api.github.com` | `true` adds the example tool of each provider configured: `list_github_repos` (`github`), `list_drive_files` (`google`), `list_box_files` (`box`). `github_api_url` is the API `list_github_repos` calls |
| `oauth_endpoint` | `OAUTH_ENDPOINT` | `DATAROBOT_ENDPOINT` | Where `/externalOAuth/` is called. It is sent `DATAROBOT_API_TOKEN`, so point it only at hosts you trust |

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
- Each consent in progress is stored app-wide under `oauth_flow` and read once with `take`, with its
  own OAuth service cookie, so connects started at once don't break each other.
- The callback rejects a cancelled consent, a replayed or unknown state, a flow older than
  10 minutes, and a flow another user started, each with a 400 page.
- The callback page's message names the flow whenever the flow was found (`flow: null` for a
  link no flow matches). The browser finishes a connect only on its own flow's result, in a popup
  of its own.
- Flows that were never finished are swept when a new one starts, at most once per 10 minutes
  per process, 20 at a time.
- The callback's query (code, state) is redacted in uvicorn's access log, and its page sends no Referer
  (`Referrer-Policy: no-referrer`).
- A connection that `PlatformOAuth` has dropped counts as not connected in `/providers`.
- Connect and disconnect call `PlatformOAuth.forget`, so the resolver's cache sees the change.

In the browser, `frontend/src/plugins/oauth/` adds the `oauth` credential acquirer (a consent
popup, with the result sent back over a BroadcastChannel or same-origin `postMessage`) and a
Connections panel in the sidebar.

## Local check

Runs against a mock of DataRobot's `/externalOAuth/` service, with no DataRobot OAuth or GitHub.
`workflow.yaml` needs `oauth: {providers: {github: {id: mock-github}}}`.

```bash
uv run uvicorn tests.plugins.oauth.mock_server:app --port 8766
PLUGINS=oauth OAUTH_ENDPOINT=http://localhost:8766/api/v2 OAUTH_EXAMPLE_TOOLS=true \
  GITHUB_API_URL=http://localhost:8766 uv run uvicorn backend.main:app --port 8765 2>&1 | tee app.log
uv run python -m tests.plugins.oauth.smoke http://localhost:8765 --mock http://localhost:8766 --app-log app.log
```

`curl localhost:8766/admin/tokens` lists every access token the mock issued, so you can search
the logs for them.

## Limitations

Keep these limits in mind when you use the plugin.

- Disconnecting doesn't revoke the grant at the platform: `AsyncOAuth` has no delete.
- Every connection is made as the DataRobot user whose key the app holds, the deployer on a
  workload. Anyone with that key can mint every connected user's token, and for GitHub and Box
  that token can write.
- A redeploy by another user breaks every connection.
