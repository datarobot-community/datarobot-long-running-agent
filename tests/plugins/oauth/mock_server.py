"""A mock of DataRobot's OAuth Providers Service (the ``/externalOAuth/`` subset that
``datarobot.auth.datarobot.AsyncOAuth`` calls), with a consent page and a GitHub-shaped API,
for running the OAuth plugin end to end without DataRobot or GitHub.

    uv run uvicorn tests.plugins.oauth.mock_server:app --port 8766

Then run the app with

    OAUTH_ENDPOINT=http://localhost:8766/api/v2 \\
    OAUTH_EXAMPLE_TOOLS=true GITHUB_API_URL=http://localhost:8766 uv run uvicorn backend.main:app --port 8765

and ``oauth: {providers: [{name: github, id: mock-github}]}`` in ``workflow.yaml``.

``/api/v2/externalOAuth/`` (camelCase, as the platform answers; every call needs a Bearer token,
which is never logged or echoed):

* ``GET providers/?ids=``: the mock provider (``MOCK_PROVIDER_ID``, default ``mock-github``).
* ``POST providers/{id}/authorize/?redirect_uri=&state=``: ``{state, redirectUrl}`` pointing at
  this server's consent page, and the sign-in in the ``_dr_oauth_sess`` cookie, as the service keeps
  it: one per provider, so a second authorize replaces the first; 404 for an unknown provider.
* ``POST providers/callback/ {providerId, code, state}``: a new authorization plus the user's
  profile; 400 for an unknown or reused code, or without the flow's cookie. The cookie is deleted
  either way, as the service drops it before checking it.
* ``POST authorizedProviders/{id}/token/``: a fresh access token (``MOCK_TOKEN_TTL`` seconds,
  default 3600); 404 when the authorization is unknown, 410 when it was revoked.
* ``GET authorizedProviders/{id}/userinfo/``: the profile, with the same 404/410.

The browser's part: ``GET /authorize`` (consent page) and ``GET /authorize/decision?allow=1|0``,
which redirects to ``redirect_uri`` with ``code`` and ``state`` (or ``error=access_denied``).
The provider's API: ``GET /user/repos`` (Bearer access token, 401 otherwise). ``GET /health``
answers once the server is up, as the app's does.

Test hooks (mock only): ``POST /admin/revoke`` invalidates every access token and marks every
authorization revoked (so the token route answers 410); ``?status=404`` deletes them instead.
``GET /admin/tokens`` lists every access token issued, so a test can grep logs for them; it
answers only on localhost.
"""

from __future__ import annotations

import os
import secrets
import time
from datetime import UTC, datetime, timedelta
from html import escape
from typing import Any
from urllib.parse import urlencode

from fastapi import APIRouter, Body, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

PROVIDER_ID = os.getenv("MOCK_PROVIDER_ID", "mock-github")
CLIENT_ID = "mock-client"
TOKEN_TTL = int(os.getenv("MOCK_TOKEN_TTL", "3600"))
SESSION_COOKIE = "_dr_oauth_sess"
USER = {"sub": "mock-octocat", "email": "octocat@example.com", "name": "Mona Octocat", "nickname": "octocat"}
CREATED = "2026-10-01T00:00:00Z"
REPOS = ["agent-demo", "deepagent-experiment", "oauth-plugin-demo", "dotfiles", "advent-of-code"]

app = FastAPI(title="Mock DataRobot OAuth providers service")
flows: dict[str, dict[str, Any]] = {}  # state -> {provider_id, redirect_uri}
codes: dict[str, dict[str, Any]] = {}  # code -> {provider_id, state}
authorizations: dict[str, dict[str, Any]] = {}  # id -> {status, created_at}
access_tokens: dict[str, float] = {}  # live token -> expires at (epoch)
issued: list[str] = []  # every access token ever issued (for /admin/tokens)


def _now() -> datetime:
    return datetime.now(UTC)


def _provider() -> dict[str, Any]:
    return {
        "id": PROVIDER_ID,
        "createdAt": CREATED,
        "updatedAt": CREATED,
        "name": "GitHub (mock)",
        "type": "github",
        "status": "active",
        "clientId": CLIENT_ID,
    }


def _authorization(auth_id: str) -> dict[str, Any]:
    auth = authorizations[auth_id]
    return {
        "id": auth_id,
        "createdAt": auth["created_at"],
        "userId": "dr-user",
        "status": auth["status"],
        "oauthClientId": CLIENT_ID,
        "credentialId": f"cred-{auth_id}",
        "provider": _provider(),
    }


def _api_auth(authorization: str | None = Header(None)) -> None:
    """AsyncOAuth sends DATAROBOT_API_TOKEN as Bearer; the value is never logged or echoed."""
    if not (authorization or "").lower().startswith("bearer ") or len(authorization or "") <= 7:
        raise HTTPException(401, "Missing DataRobot API token")


def _known_provider(provider_id: str) -> None:
    if provider_id != PROVIDER_ID:
        raise HTTPException(404, f"OAuth provider {provider_id} not found")


def _live_authorization(auth_id: str) -> None:
    if auth_id not in authorizations:
        raise HTTPException(404, "Authorization not found")
    if authorizations[auth_id]["status"] != "active":
        raise HTTPException(410, "Authorization expired or revoked")


api = APIRouter(prefix="/api/v2/externalOAuth", dependencies=[Depends(_api_auth)])


@api.get("/providers/")
async def providers(request: Request) -> dict[str, Any]:
    ids = request.query_params.getlist("ids")
    return {"data": [_provider()] if not ids or PROVIDER_ID in ids else []}


@api.post("/providers/{provider_id}/authorize/")
async def authorize_url(
    provider_id: str, request: Request, response: Response, redirect_uri: str, state: str | None = None
) -> dict[str, str]:
    _known_provider(provider_id)
    state = state or secrets.token_urlsafe(16)
    flows[state] = {"provider_id": provider_id, "redirect_uri": redirect_uri}
    response.set_cookie(SESSION_COOKIE, state)  # one provider here, so the cookie holds its state alone
    query = urlencode({"client_id": CLIENT_ID, "redirect_uri": redirect_uri, "state": state, "scope": "repo"})
    return {"state": state, "redirectUrl": f"{str(request.base_url).rstrip('/')}/authorize?{query}"}


@api.post("/providers/callback/")
async def callback(request: Request, body: dict[str, Any] = Body(...)) -> JSONResponse:
    _known_provider(body.get("providerId", ""))
    grant = codes.pop(body.get("code") or "", None)
    if request.cookies.get(SESSION_COOKIE) != body.get("state"):
        reply = JSONResponse({"detail": "No sign-in in progress for this state"}, 400)
    elif grant is None or grant["state"] != body.get("state") or grant["provider_id"] != body.get("providerId"):
        reply = JSONResponse({"detail": "Invalid authorization code"}, 400)
    else:
        auth_id = "auth-" + secrets.token_hex(6)
        authorizations[auth_id] = {"status": "active", "created_at": _now().isoformat()}
        reply = JSONResponse({"authorizedProvider": _authorization(auth_id), "userInfo": USER})
    reply.delete_cookie(SESSION_COOKIE)
    return reply


@api.post("/authorizedProviders/{auth_id}/token/")
async def token(auth_id: str) -> dict[str, Any]:
    _live_authorization(auth_id)
    access = "mock-at-" + secrets.token_urlsafe(18)
    access_tokens[access] = time.time() + TOKEN_TTL
    issued.append(access)
    expires = (_now() + timedelta(seconds=TOKEN_TTL)).isoformat()
    return {"accessToken": access, "expiresAt": expires, "authorizedOauthProvider": _authorization(auth_id)}


@api.get("/authorizedProviders/{auth_id}/userinfo/")
async def userinfo(auth_id: str) -> dict[str, Any]:
    _live_authorization(auth_id)
    return USER


app.include_router(api)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/authorize", response_class=HTMLResponse)
async def consent(request: Request) -> str:
    params = dict(request.query_params)
    if params.get("client_id") != CLIENT_ID or params.get("state") not in flows:
        raise HTTPException(400, "unknown client_id or state")
    allow = escape(f"/authorize/decision?{urlencode({**params, 'allow': '1'})}")
    deny = escape(f"/authorize/decision?{urlencode({**params, 'allow': '0'})}")
    return f"""<!doctype html><title>Mock consent</title><body style="font-family:system-ui;max-width:28rem;margin:3rem auto">
<h2>Mock GitHub</h2><p><b>{escape(CLIENT_ID)}</b> wants access to your repositories
(scope <code>{escape(params.get("scope", ""))}</code>) as <b>{USER["nickname"]}</b>.</p>
<p><a id="allow" href="{allow}">Authorize</a> &nbsp; <a id="deny" href="{deny}">Cancel</a></p></body>"""


@app.get("/authorize/decision")
async def decision(request: Request) -> RedirectResponse:
    params = dict(request.query_params)
    flow = flows.pop(params.get("state", ""), None)
    if flow is None:
        raise HTTPException(400, "unknown state")
    target, state = flow["redirect_uri"], params["state"]
    if params.get("allow") != "1":
        return RedirectResponse(f"{target}?{urlencode({'error': 'access_denied', 'state': state})}", 302)
    code = secrets.token_urlsafe(16)
    codes[code] = {"provider_id": flow["provider_id"], "state": state}
    return RedirectResponse(f"{target}?{urlencode({'code': code, 'state': state})}", 302)


@app.get("/user/repos")
async def repos(authorization: str | None = Header(None), per_page: int = 10) -> list[dict[str, Any]]:
    token = (authorization or "").removeprefix("Bearer ").removeprefix("bearer ")
    if access_tokens.get(token, 0) < time.time():
        raise HTTPException(401, "Bad credentials")
    return [
        {
            "full_name": f"octocat/{n}",
            "private": i % 2 == 0,
            "updated_at": f"2026-10-{13 - i:02d}T12:00:00Z",
            "html_url": f"https://github.example/octocat/{n}",
        }
        for i, n in enumerate(REPOS[:per_page])
    ]


@app.post("/admin/revoke")
async def revoke(status: int = 410) -> dict[str, Any]:
    access_tokens.clear()
    if status == 404:
        authorizations.clear()
    else:
        for auth in authorizations.values():
            auth["status"] = "revoked"
    return {"revoked": True, "status": status}


def _local(request: Request) -> None:
    if (request.client.host if request.client else "") not in {"127.0.0.1", "::1", "localhost", "testclient"}:
        raise HTTPException(403, "localhost only")


@app.get("/admin/tokens", dependencies=[Depends(_local)])
async def tokens() -> dict[str, list[str]]:
    return {"tokens": list(issued)}
