# Hub outage

An agent deployed in an Enclave keeps taking requests while the DataRobot Hub is down, until the
Enclave gateway's auth cache expires: about an hour. It answers chat only if its LLM is not on the
Hub. With the default LLM Gateway it gives no answers for the whole outage.

This page lists what keeps working, what waits for the Hub, and the limits. It applies to an agent
the Workload API placed in an Enclave. An agent on the Hub stops with it.

## How each row is known

- **Tested**: a one-hour Hub cut, December 2026. Two agents in an Enclave, the Hub unreachable for
  3642 s. Spread over the hour: 50 chat requests, 50 agent-to-agent calls over XAA, 50 thread
  reads, and one paused run approved. The agents ran a scripted model, so the LLM was not part of
  the test. The checks after the Hub came back did not run.
- **Read in code**: the path named in the row. Not run with the Hub down.
- **Assumed**: neither tested nor read here.

## What works and what waits

| Component | During a Hub outage | After recovery | Limit | How known |
|---|---|---|---|---|
| Enclave gateway: auth of inbound calls | Works for callers it has already seen: API keys and Okta tokens of a known `sub` | Not tested | It caches auth for 1 h ± 5 min from when it cached it, and does not refresh on use. Past that, a call gets 401. One chat request got 401 at 3571 s | Tested |
| Chat (`/chat/completions`, the API) | Works for clients that already know the agent's Enclave URL | Not tested | The gateway's auth cache. The URL comes from the Workload API on the Hub: look it up before the outage | Tested: 49 of 50; the one miss is the gateway's 401 |
| Memory Service: threads, runs, checkpoints, Agent State Service records, documents | Works. It runs in the Enclave, and the app calls it on the Enclave's host | Not tested | None in the Memory Service. Requests to the agent still pass the gateway | Tested: through chat, thread reads and the approval. Read in code: `backend/config.py:163`, `backend/platform/memory.py:302` |
| Approvals | A paused run can be approved and resumes | Not tested | The gateway's auth cache | Tested: one approval |
| Caller identity | Read from the gateway's headers; no Hub call | Normal | None | Read in code: `backend/platform/identity.py:63` |
| XAA: agent to agent | Works. The token exchange goes to the IdP (Okta), not the Hub | Not tested | The target's gateway has the same auth cache | Tested: 50 of 50 with fresh tokens. Read in code: `plugins/a2a/xaa.py:82` |
| A2A agent cards from the registry | Served from cache, up to `AGENT_CARD_REGISTRY_CACHE_TTL` (24 h). With the default registry source, a card not fetched before the outage fails. Agents set by `url` skip the registry | Refreshed in the background | The default registry is on the Hub. `AGENT_CARD_REGISTRY_SOURCE=prefer_enclave` asks the Enclave's host instead | Read in code: `plugins/a2a/README.md:46`, `plugins/a2a/config.py:97` |
| LLM Gateway (the default LLM) | Fails after its retries | Normal | It runs on the Hub | Read in code: `backend/graph.py:110` |
| LLM from `LLM_WORKLOAD_ID` | Fails: the call goes through the Hub's host, even for an LLM workload in the Enclave | Normal | Set `LLM_BASE_URL` to the LLM's Enclave URL to keep it in the Enclave | Read in code: `backend/graph.py:104`, `:108` |
| OAuth tools (`oauth` plugin) | A cached token works until 60 s before it expires. A new token or a new connection fails | Normal | Tokens come from the Hub's OAuth service | Read in code: `backend/platform/credentials/platform_oauth.py:9`, `backend/server/factory.py:191` |
| Global MCP (`mcp` plugin) | A run that starts during the outage has none of its tools | Listed again on the next run | It runs on the Hub | Read in code: `plugins/mcp/__init__.py:108`, `plugins/mcp/README.md:53` |
| JDBC tools (`jdbc` plugin) | Fail | Normal | Data connections are read through the Hub | Read in code: `plugins/jdbc/__init__.py:83` |
| Guardrails | LLM-judge guards fail: under `timeout_action: block` the result is withheld, under `score` it goes through. `token_count` guards work | Normal | A judge on the LLM Gateway runs on the Hub | Read in code: `plugins/guardrails/README.md:191` |
| Workload identity token (no API key) | The held token works until it expires; renewals fail | Renewed on the next call | Only when the token endpoint is on the Hub | Read in code: `core/workload_token.py:41`, `:79` |
| Telemetry (OTel) | When the endpoint is the Hub, exports fail and what is recorded meanwhile is dropped | Exports resume | Goes to `OTEL_EXPORTER_OTLP_ENDPOINT`, else the Hub | Endpoint read in code: `backend/config.py:156`. Drop behaviour assumed |
| Deploy, `dr workload` commands, the DataRobot UI | Wait | `dr workload status` may show pre-outage state for a while | All on the Hub | Assumed |

## What users see

- **API clients that know the Enclave URL** keep approving runs and reading threads. They get chat
  answers only if the agent's LLM is not on the Hub.
- **Browser users** can't reach the agent: the DataRobot UI and the agent URL lookup are on the
  Hub.
- **After about an hour**, calls start to fail with 401, first for callers whose cached auth
  expires first. A caller the gateway has not seen gets 401 from the start, by the gateway's
  design (not tested).
- **Global MCP tools** are missing from new runs. JDBC tools and new OAuth tokens fail.
- **Runs, threads and approvals stay** in the Memory Service in the Enclave. Telemetry from the
  outage may be dropped.
