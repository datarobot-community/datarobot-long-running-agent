"""Fakes for the OAuth plugin tests: an AsyncOAuth component (the platform's providers service),
a GitHub API transport, and the app over HTTP (``oauth_app``)."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from datarobot.auth.oauth import OAuthData, OAuthFlowSession, OAuthProvider, OAuthToken, Profile

from backend.platform.identity import scope_for
from backend.server.factory import create_app
from tests.conftest import fake_settings
from tests.fakes.gateway import FakeGateway
from tests.fakes.runner_rig import FAST, install

PROVIDER_ID = "prov-gh"
REPOS = ["octocat/agent-demo", "octocat/hello-world"]


class FakeAsyncOAuth:
    """What PlatformOAuth and the plugin call. Tokens are ``s3cret-gh-<n>``; ``gone[auth_id]``
    makes refresh raise that exception (revoked at the platform)."""

    def __init__(self, provider_ids=(), **_: Any) -> None:
        self.provider_ids = list(provider_ids)
        self.n = 0
        self.redirect_uris: list[str] = []
        self.issued: list[str] = []
        self.gone: dict[str, Callable[..., Exception]] = {}  # exception classes taking provider_id=, authorization_id=
        self.exchange_token: OAuthToken | None = None  # a token exchange_code wrongly returns
        self.providers_fail = False
        self.closed = False
        self.refreshes = 0

    def _next(self) -> int:
        self.n += 1
        return self.n

    async def get_providers(self) -> list[OAuthProvider]:
        if self.providers_fail:
            raise RuntimeError("providers service down s3cret-gh-body")
        return [
            OAuthProvider(id=pid, name="GitHub (DR)", status="active", type="github", client_id="c")
            for pid in self.provider_ids
        ]

    async def get_authorization_url(self, *, provider_id: str, redirect_uri: str, **_: Any) -> OAuthFlowSession:
        self.redirect_uris.append(redirect_uri)
        state = f"st-{self._next()}"
        url = f"https://github.example/login/oauth/authorize?state={state}"
        return OAuthFlowSession(provider_id=provider_id, authorization_url=url, redirect_uri=redirect_uri, state=state)

    async def exchange_code(
        self, *, provider_id: str, sess: OAuthFlowSession, params: dict[str, Any], **_: Any
    ) -> OAuthData:
        assert params.get("state") == sess.state and not params.get("error")
        n = self._next()
        return OAuthData(
            authorization_id=f"auth-{n}",
            token_data=self.exchange_token,
            provider=OAuthProvider(id=provider_id, name="GitHub (DR)", status="active", type="github", client_id="c"),
            user_profile=Profile(
                sub="42",
                email="mona@example.com",
                name="Mona",
                preferred_username=None,
                first_name=None,
                last_name=None,
                picture=None,
            ),
        )

    async def refresh_access_token(self, provider_id=None, identity_id=None, **_: Any) -> OAuthToken:
        self.refreshes += 1
        if identity_id in self.gone:
            raise self.gone[identity_id]("gone s3cret-gh-body", provider_id=provider_id, authorization_id=identity_id)
        token = f"s3cret-gh-{self._next()}"
        self.issued.append(token)
        return OAuthToken(access_token=token, expires_at=datetime.now(UTC) + timedelta(hours=1))

    async def close(self) -> None:
        self.closed = True


def fake_service(component: Callable[[], FakeAsyncOAuth]) -> Callable[..., Any]:
    """``OAuthConnections``' service over ``component()``, which keeps no cookies (a callable: the
    rig's component exists only once the app is built)."""
    return lambda cookies: nullcontext((component(), httpx.Cookies()))


class FakeGitHub:
    """``GET /user/repos``: 503 for the first ``unavailable`` requests, then 200 for a token in
    ``valid`` (default: any issued token not in ``rejected``), 401 otherwise."""

    def __init__(self, oauth: FakeAsyncOAuth) -> None:
        self.oauth = oauth
        self.rejected: set[str] = set()
        self.reject_all = False
        self.unavailable = 0
        self.calls = 0
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if self.unavailable:
            self.unavailable -= 1
            return httpx.Response(503, json={"message": "Service unavailable"})
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        if self.reject_all or token in self.rejected or token not in self.oauth.issued:
            return httpx.Response(401, json={"message": "Bad credentials"})
        return httpx.Response(200, json=[{"full_name": r} for r in REPOS])


# ── the app over HTTP (routes and runs share the identity header path) ──


def user(name: str = "u") -> dict[str, str]:
    return {"x-datarobot-user-id": name}


@dataclass
class OAuthApp:
    app: Any
    client: httpx.AsyncClient
    gateway: FakeGateway
    github: FakeGitHub
    payloads: list[Any] = field(default_factory=list)  # every interrupt payload and resume body
    bodies: list[str] = field(default_factory=list)  # every route response body

    @property
    def services(self):
        return self.app.state.services

    @property
    def platform(self):
        return self.services.runner.credentials.resolver("platform_oauth")

    @property
    def component(self) -> FakeAsyncOAuth:
        return self.platform.component

    async def call(self, method: str, path: str, who: str | None = "u", **kw) -> httpx.Response:
        headers = {**(user(who) if who else {}), **kw.pop("headers", {})}
        response = await self.client.request(method, path, headers=headers, **kw)
        self.bodies.append(response.text)
        return response

    async def providers(self, who: str = "u") -> dict[str, dict]:
        return {p["name"]: p for p in (await self.call("GET", "/api/oauth/providers", who)).json()["providers"]}

    async def authorize(self, who: str = "u") -> str:
        url = (await self.call("POST", "/api/oauth/github/authorize", who)).json()["redirect_url"]
        return url.rsplit("state=", 1)[1]

    async def callback(self, state: str | None, who: str | None = "u", **params) -> httpx.Response:
        query = {**({"state": state} if state else {}), **params}
        if "error" not in query:
            query.setdefault("code", "c0de")
        return await self.call("GET", "/api/oauth/callback", who, params=query)

    async def connect(self, who: str = "u") -> httpx.Response:
        return await self.callback(await self.authorize(who), who)

    async def run(self, thread: str, text: str | None = None, *, resume=None, who: str | None = "u") -> list[dict]:
        body = {
            "threadId": thread,
            "runId": str(uuid.uuid4()),
            "tools": [],
            "context": [],
            "state": {},
            "forwardedProps": {},
            "messages": [{"id": uuid.uuid4().hex, "role": "user", "content": text}] if text else [],
        }
        if resume is not None:
            body["resume"] = resume
            self.payloads.append(resume)
        response = await self.call("POST", "/generate/stream", who, json=body, headers={"accept": "text/event-stream"})
        assert response.status_code == 200, response.text
        events = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
        assert events and events[-1]["type"] == "RUN_FINISHED", [e["type"] for e in events]
        self.payloads += interrupts(events)
        return events


def interrupts(events: list[dict]) -> list[dict]:
    return ((events[-1].get("outcome") or {}).get("interrupts")) or []


def raw(interrupt: dict) -> dict:
    return interrupt["metadata"]["langgraph"]["raw"]


def answer(found: list[dict], acquired: bool | None = True, status: str = "resolved") -> list[dict]:
    """The resume the base renderer sends: ``{acquired, credential}`` echoing each identity."""
    if status != "resolved":
        return [{"interruptId": i["id"], "status": status} for i in found]
    return [
        {
            "interruptId": i["id"],
            "status": "resolved",
            "payload": {"acquired": acquired, "credential": raw(i)["credential"]},
        }
        for i in found
    ]


def tool_messages(events: list[dict]) -> list[dict]:
    snapshot = [e for e in events if e["type"] == "MESSAGES_SNAPSHOT"][-1]
    return [m for m in snapshot["messages"] if m.get("role") == "tool"]


@pytest.fixture(name="oauth_app")
async def oauth_app_fixture(fake, monkeypatch, tmp_path):
    """``make(oauth, **settings)`` builds the app with ``OAuthPlugin`` (fake AsyncOAuth and GitHub),
    plus any ``extra_plugins`` after it. ``oauth``: keys added to the ``oauth`` section, whose
    provider is the fake GitHub; ``sections`` are other workflow.yaml sections."""
    from plugins.oauth import OAuthPlugin

    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    monkeypatch.setattr("datarobot.auth.datarobot.oauth.AsyncOAuth", FakeAsyncOAuth)
    built: list[OAuthApp] = []

    def make(
        oauth: dict | None = None, extra_plugins: tuple = (), sections: dict | None = None, **overrides: Any
    ) -> OAuthApp:
        settings = {**FAST, "agent_profile": "bare", "static_dir": str(tmp_path)}
        sections = {"oauth": {"providers": {"github": {"id": PROVIDER_ID}}, **(oauth or {})}, **(sections or {})}
        holder: dict[str, FakeGitHub] = {}

        class LazyTransport(httpx.AsyncBaseTransport):  # the component exists only once the app is built
            async def handle_async_request(self, request):
                return holder["github"].transport.handle_request(request)

        plugin = OAuthPlugin(github_transport=LazyTransport(), service=fake_service(lambda: holder["github"].oauth))
        plugins = [plugin, *extra_plugins]
        app = create_app(fake_settings(plugins, **{**settings, **overrides, **sections}), plugins)
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://app.example")
        platform = app.state.services.runner.credentials.resolver("platform_oauth")
        holder["github"] = FakeGitHub(platform.component) if platform else FakeGitHub(FakeAsyncOAuth())
        built.append(rig := OAuthApp(app, client, gateway, holder["github"]))
        return rig

    yield make
    for rig in built:
        await rig.client.aclose()
        await rig.services.memory.aclose()


SCOPE_U = scope_for("u")
