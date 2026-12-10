# Git repos plugin

Lets the agent clone Git repositories and read them through its file tools. It adds one tool,
`clone_repo`, and one read-only filesystem route, `/repos/`.

`git_repos` in `PLUGINS` turns it on. With no `git_repos` section in `workflow.yaml` it may clone
`datarobot-oss/datarobot-agent-skills` and `datarobot-oss/cli`. It has no browser part.

| | What it does |
|---|---|
| `clone_repo(repo, ref?)` | Shallow-clones (depth 1) `owner/name` from `REPOS_BASE_URL` at the default branch, a branch, a tag or a 40-hex SHA. Returns the commit SHA and `/repos/<owner>/<name>@<sha12>/`, a path that always holds that commit. Read-only, so no approval |
| `/repos/` route | The caller's own clones, through `ls`, `read_file`, `glob` and `grep`, for the main agent and declarative subagents. Writes are refused. Other callers' clones aren't visible |

## Configuration

In `workflow.yaml`:

```yaml
git_repos:
  allowed: ["my-org/*"]
```

Each key's env var overrides it; a list in env is JSON or a comma list.

| Key | Env var | Default | Purpose |
|---|---|---|---|
| `allowed` | `REPOS_ALLOWED` | `[datarobot-oss/datarobot-agent-skills, datarobot-oss/cli]`; non-empty | `owner/name` globs `clone_repo` may clone |
| `provider` / `base_url` | `REPOS_PROVIDER` / `REPOS_BASE_URL` | `github` / `https://github.com` | The credential (`CredentialSpec("token", provider)`; the `env` resolver reads `GITHUB_ACCESS_TOKEN`) and the Git host. HTTPS only; plain HTTP only to a loopback host |
| `dir` | `REPOS_DIR` | `$TMPDIR/agent-repos` | Where clones live (per replica, not durable) |
| `timeout` / `max_mb` | `REPOS_TIMEOUT` / `REPOS_MAX_MB` | `120` / `500` | Seconds per Git call; size limit per repo, checked on the pack while fetching and on the unpacked tree |
| `max_file_mb` | `REPOS_MAX_FILE_MB` | `1` | Files larger than this are never fetched and are missing from the clone (release archives, binaries) |

```bash
PLUGINS=git_repos GITHUB_ACCESS_TOKEN=... uv run uvicorn backend.main:app --port 8765
```

## How it works

This section describes what the plugin does on each call.

### Validation before credentials

`clone_repo` validates the name and ref, and checks them against `git_repos.allowed`, *before* it
resolves the credential or touches the network. Owner and name follow GitHub's rules (no `..`,
extra segments or leading `-`), and refs follow `git check-ref-format`. That is why the tool
resolves its credential in its body (`runtime.context.credential(...)`) instead of declaring it
with `requires_credential`, which would resolve it, and maybe pause for `credential_required`,
before a refused repo is refused.

- Every call fetches, so the caller's token is checked against the host even when the tree is
  cached.
- A 401, or a 403 with no other explanation, raises `CredentialRejected`, so the middleware
  invalidates the token and retries once, then reports the error or asks the user.
- "Repository not found" (how GitHub answers a valid token without access), SAML SSO enforcement
  and rate limits are plain tool errors that never invalidate the token.
- When the host rejects the caller (401, not found, an explained 403), that caller's copies of
  the repo are removed. Any other failure (a missing ref, a timeout, a 5xx, a rate limit, the
  size limit, a cancelled run) leaves trees already returned readable.

### The token

`CredentialSpec("token", "github")` comes from the [credential chain](../../docs/guides/credentials.md):
the `env` resolver reads `GITHUB_ACCESS_TOKEN` (a personal access token), and `platform_oauth`
works with no code change.

A caller with no credential clones anonymously, so public repos need no token. If the host then
refuses (auth or not found), the missing credential is reported, or asked for, as before.

The token reaches Git only through the child process's environment, as a
`GIT_CONFIG_COUNT`/`GIT_CONFIG_KEY_n`/`GIT_CONFIG_VALUE_n` entry
`http.<REPOS_BASE_URL>/.extraHeader=Authorization: Basic ...`, scoped to that host. It is never in
argv, the remote URL or any config file.

Git runs with an environment built from scratch:

- no user or system Git config, and an empty `credential.helper`;
- `GIT_TERMINAL_PROMPT=0`, and no inherited `GIT_TRACE*`, `GIT_CURL_VERBOSE` or `GIT_ASKPASS`;
- none of the app's secrets;
- redirects, hooks and background maintenance off;
- HTTPS only (plain HTTP only when `REPOS_BASE_URL` is `127.0.0.1`, `::1` or `localhost`).

Git's output is cut down to its own `fatal:` and `error:` lines (server `remote:` text never
reaches the model), redacted (the token, its base64 and percent-encoded forms, any
`Authorization` value) and truncated before it reaches logs, spans or tool results.
`CredentialRejected` carries no Git output. A timeout or the size limit kills Git's whole
process group.

> **Shared identity.** With `GITHUB_ACCESS_TOKEN`, one token serves every caller: any user of
> the app can clone whatever that token can read and `git_repos.allowed` admits. The per-caller
> `/repos/` scoping keeps their copies apart, but doesn't change what they can clone. That is
> fine for a single-user deployment. For more users, use `platform_oauth` (per-user tokens).
> Callers with no identity header all share `DEFAULT_USER`'s scope and clones.

### On disk

`REPOS_DIR` is created with mode `0700`.

- A working tree holds one commit, at `<REPOS_DIR>/<sha256(scope)[:32]>/<owner>/<name>@<sha12>/`.
  So the SHA that `clone_repo` returns pins what is at the path it returns, even when parallel
  calls or subagents ask for different refs of one repo.
- The Git directory, shared by the repo's refs, is kept apart under `_git/`, so the route has no
  `.git` (no config, hooks or objects to read).
- Symlinks are checked out as plain files holding the link text (`core.symlinks=false`), so
  nothing under `/repos/` points outside it.
- A commit is checked out into `_staging/` and renamed into place, so a tree path exists only
  once it is complete.
- Each caller keeps the 4 most recently cloned commits of a repo. Older trees are moved out of
  the route and deleted.
- Calls for one caller and repo are serialized, in process and with `flock` across workers on
  the same disk.

## Limitations

Keep these limits in mind when you use the plugin.

- The `GITHUB_ACCESS_TOKEN` token is shared by every caller (see [Shared identity](#the-token)).
- While Git runs, its environment, and its `git-remote-https` child's, is readable by the same
  uid through `/proc/<pid>/environ`.
- Clones are per replica and not durable: a restart or another replica clones again. There is no
  quota beyond the 4 trees per repo and `REPOS_MAX_MB`. Size the workload's disk for it, and
  allow egress to the Git host.
- History and blame are out of reach (depth 1).
- `/repos/` doesn't reach `CompiledSubAgent` subagents.
