# JDBC plugin

Gives the agent one family of SQL tools over the data sources you configure. The model names a
source; it never sees URLs, passwords or tokens. Credentials are resolved per caller, so each
user's own database grants apply.

`jdbc` in `PLUGINS` turns it on. With no `jdbc` section in `workflow.yaml` it has one source,
`demo`: an in-process DuckDB with made-up customers and orders (`plugins/jdbc/demo.sql`). It has no browser part.

## Tools

The plugin adds these tools:

| Tool | What it does |
|---|---|
| `list_sources()` | Names, descriptions, read and write availability, and whether the caller is connected. Never pauses |
| `list_tables(source, schema?, like?)` / `describe_table(source, table)` | The catalog, through `information_schema` |
| `sql_query(source, sql, bind?, max_rows?)` | One read |
| `sql_execute(source, sql, bind?)` | One write. Offered only when a source configures `write`, and only for those sources. Retried only on a failed connect, never once it may have run |

### Reads

`sql_query` takes `SELECT`, or `WITH ... SELECT`.

- sqlglot checks the SQL, then the backend checks it again. On `datarobot` sources, SQL that
  sqlglot can't parse is refused, because the server only wraps it as a derived table.
- SQL is parsed in the database's dialect, taken from the URL prefix: `postgresql`,
  `snowflake`, `redshift`, `mysql`, `mariadb`, `databricks`, `spark`, `sqlserver`, `trino`,
  `presto`, `bigquery` or `oracle`. Sources with any other prefix get no `sql_query` or
  `sql_execute`.
- Rows are capped at the source's `max_rows` (10,000 at most).
- The result shows column types and up to 50 rows. A larger result is saved as
  `/results/<call id>.csv` in the agent's filesystem (capped at `result_max_bytes`), and the
  tool returns the path, for `read_file` or a later step.

### Writes

`sql_execute` takes `INSERT`, `UPDATE`, `DELETE`, `MERGE`, `CREATE`, `DROP` or `ALTER`.
Approval is set per source with `write.approval`. The database's own grants still apply.

| Policy | The approval prompt shows |
|---|---|
| `impact` (default) | The SQL, the binds and the rows affected. For `UPDATE` and `DELETE` (same predicate) and `INSERT ... SELECT`, a `COUNT` through the read path with the same credential. For `INSERT ... VALUES`, the tuple count. For `MERGE`, DDL (naming the objects) or SQL that doesn't parse, "impact unknown: <reason>". It is an estimate: no transaction spans the count and the write |
| `sql` | The SQL and binds only |
| `none` | No prompt |

- The prompt is shaped like a `HumanInTheLoopMiddleware` request, so the core `tool_approval`
  panel renders it. The estimate is in the message and in `args.impact`.
- A write whose credential is missing asks for the credential first, then for approval. Neither
  is asked twice on resume.
- A rejected write never runs, and the tool result says so.
- `sql_execute` refuses to run unless the middleware cleared that call.

### One statement per call

`sql_query` and `sql_execute` take exactly one statement, on every backend. The plugin counts
statements with sqlglot's tokenizer in the source's dialect before any credential prompt,
approval or backend call. It doesn't fully parse, so large generated SQL can't make it fail, and
it fails closed if the tokenizer errors.

- A trailing `;` or comment is allowed and cut off.
- A `;` inside a string, quoted identifier or comment isn't a separator.
- Empty and comment-only SQL is refused.
- T-SQL must also parse as one statement, because SQL Server needs no `;` between statements.
- MySQL `/*! */` comments are refused.
- SQL must split the same way under the server settings that change how literals are read:
  PostgreSQL `standard_conforming_strings=off`; MySQL `NO_BACKSLASH_ESCAPES` and `ANSI_QUOTES`;
  Spark `escapedStringLiterals` and `doubleQuotedIdentifiers`.
- DuckDB checks again itself.

## Configuration

The sources go in `workflow.yaml`:

```yaml
jdbc:
  sources:
    demo:                       # local prototyping, no DataRobot connection
      display_name: Demo
      backend: duckdb                  # in process; url is a file path or :memory:
      url: ":memory:"
      seed: plugins/jdbc/demo.sql      # run on every first open of the source
      credentials: {kind: none}
      write: {approval: impact}
      max_rows: 500
      description: Demo orders and customers.
    sales:                      # DataRobot's /jdbcDataPreview/ and /jdbcExecution/
      display_name: Sales (Postgres)
      url: jdbc:postgresql://db.example.com:5432/sales
      credentials: {kind: static, name: sales_pg}   # env: SALES_PG_USER, SALES_PG_PASSWORD
      parameters: {user: "{credential.user}", password: "{credential.password}", sslmode: require}
      description: Orders and invoices; schema public.
    warehouse:
      url: ${WAREHOUSE_JDBC_URL}
      credentials: {kind: oauth, provider: snowflake}  # an oauth.providers name
      parameters: {authenticator: oauth, token: "{credential.access_token}"}
      write: {approval: sql}
```

Each key's env var overrides it; a list in env is JSON.

| Key | Env var | Default | Purpose |
|---|---|---|---|
| `sources` | `JDBC_SOURCES` (JSON) | `demo`; not empty | The sources, by name |
| `sources.<name>` | `JDBC_SOURCES_<NAME>_<KEY>` | | The name the model uses is the key: lowercase letters, digits and `_` |
| `sources.<name>.backend` | | `datarobot` | `datarobot` or `duckdb` |
| `sources.<name>.url` | | Required | A JDBC URL (`datarobot`), or a file path or `:memory:` (`duckdb`) |
| `sources.<name>.display_name` / `description` | | name / empty | What `list_sources` shows; `description` tells the model when to use the source |
| `sources.<name>.credentials` | | `{kind: none}` | See [Credentials](#credentials) |
| `sources.<name>.parameters` | | none | JDBC properties, with `{credential.<field>}` templates |
| `sources.<name>.write` | | none | `{approval: impact \| sql \| none}`, or `true` for `impact` |
| `sources.<name>.max_rows` | | `1000` | Rows per read, 1 to 10,000 |
| `sources.<name>.seed` | | none | SQL run on first open (`duckdb` only) |
| `result_max_bytes` | `JDBC_RESULT_MAX_BYTES` | `1000000` | Cap on the CSV a large `sql_query` result is saved as. It lives in graph state, so it is checkpointed |

Relative `seed` and DuckDB paths resolve against the working directory.

### Credentials

Credentials go through the [credential chain](../../docs/guides/credentials.md). There are no
JDBC-specific providers, and the tools don't know whether a credential is shared or per user.

| `credentials.kind` | `CredentialSpec` | Resolved by |
|---|---|---|
| `static` | `basic` (`user`, `password`), or `fields` with `fields: [a, b]` | `env`: `<NAME>_USER` and `<NAME>_PASSWORD` (`<NAME>_<FIELD>`), where `<NAME>` is the block's `name`, else the source's |
| `oauth` | `token` with `provider` | `headers` or `platform_oauth`. With no grant, the run pauses with `credential_required` (the OAuth plugin's consent), and the call resumes once |
| `none` | None | DuckDB, or a URL that needs nothing |

`parameters` maps credential fields onto JDBC properties with `{credential.<field>}`. A `token`
spec produces only `access_token`.

### Startup checks

Startup fails fast with `jdbc.sources[<name>]: ...`, naming keys but never values, on:

- an unknown backend;
- a `parameters` template that doesn't parse;
- a `{credential.<field>}` the spec doesn't produce;
- a missing, duplicate or non-identifier source `name`;
- an unknown OAuth provider (when `oauth.providers` is set);
- a URL the backend doesn't take: `jdbc:` for `datarobot`, a path or `:memory:` for `duckdb`.

Whether a mapping works needs a real credential, so it is proven on first use. A rejected login
(403) on a read gets one invalidate-and-retry, then an error that names the source and the mapped
property keys. For an `oauth` source whose refreshed token is rejected too, the grant is dropped
and the user is asked again.

## Backends

Each source runs on one of two backends.

- **`datarobot`** posts `{jdbcUrl, sql, maxRows, parameters, bindParams}` to DataRobot's
  `/jdbcDataPreview/` (reads) and `/jdbcExecution/` (writes) with `DATAROBOT_API_TOKEN`. It uses
  raw httpx: a read retries transient errors, a write only a failed connect. A result with
  `len(records) == maxRows` counts as truncated.
  Connection parameters are never logged. Binds need DataRobot API 2.46. App-scoped keys may be
  refused on `/jdbcExecution/`.
- **`duckdb`** runs in process with no driver or JVM. After the seed, it is locked down (no file,
  network or extension access) and accepts only DML and DDL writes. A `:memory:` database is per
  process and replica, re-seeded on restart, and not shared, so use it for prototyping.

## Local check

With a DuckDB source (needs LLM Gateway credentials):

With the `demo` source above in `workflow.yaml`, from the repo root:

```bash
PLUGINS=jdbc uv run uvicorn backend.main:app --port 8765
uv run python -m tests.plugins.jdbc.smoke http://localhost:8765
```

## Limitations

Keep these limits in mind when you use the plugin.

- The tools ride on `JdbcMiddleware`, so only the main agent has them. The general-purpose
  subagent gets the main agent's tool list but not plugin middleware.
- `list_tables` and `describe_table` support DuckDB and PostgreSQL. Other databases get a "not
  supported" error; query their catalog views with `sql_query`.
- No token exchange, and no datastore backend. For DataRobot data connections, use Global MCP's
  `catalog_*_datastore` tools.
