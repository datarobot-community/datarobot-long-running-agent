"""Connections and the consent flow on MemoryDocStore: the write side of ``PlatformOAuth``.

Mechanics (no FastAPI): built from the ``PlatformOAuth`` resolver (its provider map), an
``OpenService`` for the consent flow's calls (``FlowClient``), a document store and a clock.

Documents:

* ``oauth/<user scope>/<provider> = {"authorization_id", "account", "connected_at"}``: what
  ``PlatformOAuth`` reads. The platform holds the tokens; no token value is ever stored.
* ``oauth_flow/app/<sha256(state)> = {"scope", "provider", "session", "cookies", "created_at"}``:
  one in-flight consent, consumed once with ``take``. ``session`` is the ``OAuthFlowSession`` the
  component returned (DR-managed flows carry no PKCE verifier, so nothing secret). ``cookies`` are
  the OAuth service's sign-in for this flow, encrypted by the service, which keeps one per
  provider: each flow sends back only its own. The hash is also the flow's public id: the browser
  gets it from ``start`` and the callback page echoes it, so a popup's result only finishes the
  connect that started that flow. Abandoned flows are swept opportunistically in ``start``
  (``FlowSweep``: throttled and bounded).

Logging names the provider and exception types only: never the state, code, scope or an
exception's text (``datarobot.auth`` puts response bodies into its messages).
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

import httpx

from core.proxies import RetryTransportFactory, transports
from core.storage import APP_SCOPE, DocStore

logger = logging.getLogger(__name__)

FLOW_NAMESPACE = "oauth_flow"


class PlatformOAuth(Protocol):
    """What this plugin uses of the app's ``platform_oauth`` resolver."""

    namespace: str
    providers: dict[str, str]  # provider name -> platform provider id
    component: Any  # datarobot.auth AsyncOAuthComponent

    def forget(self, scope: str, provider: str) -> None: ...
    def is_dropped(self, scope: str, provider: str, authorization_id: str) -> bool: ...


FLOW_TTL = 600.0  # seconds from authorize to callback


class OAuthFlowRejected(Exception):
    """The callback can't complete (unknown, used or expired state, another user's flow, or
    the user cancelled). The message is safe to show the user. ``provider`` and ``flow`` are
    set once the flow was found (taken), so the page can tell the right connect it failed."""

    def __init__(self, message: str, *, provider: str | None = None, flow: str | None = None) -> None:
        super().__init__(message)
        self.provider = provider
        self.flow = flow


@dataclass(frozen=True)
class FlowStarted:
    url: str  # where the popup goes
    flow: str  # the flow's public id (sha256 of the state)
    started_at: str  # server time, comparable with a connection's ``connected_at``


class FlowSweep:
    """Opportunistic cleanup of abandoned flows (consent never finished), run from ``start``:
    at most once per ``every`` seconds per process, deleting at most ``limit`` expired flows.
    One instance per router, since ``OAuthConnections`` is built per request."""

    def __init__(self, every: float = FLOW_TTL, limit: int = 20) -> None:
        self.every = every
        self.limit = limit
        self.last: float | None = None

    def due(self, now: float) -> bool:
        if self.last is not None and now - self.last < self.every:
            return False
        self.last = now
        return True


# Opens the OAuth service for one flow step with that flow's cookies: the component, and the cookies after.
OpenService = Callable[[Mapping[str, str]], AbstractAsyncContextManager[tuple[Any, httpx.Cookies]]]


@dataclass(frozen=True)
class FlowClient:
    """An ``OpenService`` with a client of its own per flow step, set up like ``PlatformOAuth``'s
    shared client, whose one cookie jar would mix the flows."""

    endpoint: str
    api_token: str = field(repr=False)
    retry_transport: RetryTransportFactory | None = None
    transport: httpx.AsyncBaseTransport | None = None  # tests

    @asynccontextmanager
    async def __call__(self, cookies: Mapping[str, str]) -> AsyncGenerator[tuple[Any, httpx.Cookies]]:
        from datarobot.auth.datarobot.oauth import AsyncOAuth

        async with httpx.AsyncClient(
            **transports(self.retry_transport, test_transport=self.transport),
            headers={"Authorization": f"Bearer {self.api_token}"},
            follow_redirects=True,
            cookies=dict(cookies),
        ) as http:
            yield (
                AsyncOAuth(datarobot_endpoint=self.endpoint, datarobot_api_token=self.api_token, http_client=http),
                http.cookies,
            )


# The flows use DocStore's read-once ``take`` and ``list``.
FlowStore = DocStore


def _flow_id(state: str) -> str:
    return hashlib.sha256(state.encode()).hexdigest()


flow_id = _flow_id


def _created_at(flow: Mapping[str, Any]) -> float:
    try:
        return float(flow.get("created_at", 0))
    except TypeError, ValueError:
        return 0.0  # unreadable: as good as expired


class DisplayNames:
    """Provider display names: configured ones first, else one best-effort ``get_providers``
    (cached once it answers), else the provider key."""

    def __init__(self, configured: Mapping[str, str] | None = None) -> None:
        self.configured = dict(configured or {})
        self._fetched: dict[str, str] | None = None

    async def get(self, platform: PlatformOAuth) -> dict[str, str]:
        if self._fetched is None and set(platform.providers) - set(self.configured):
            try:
                by_id = {p.id: p.name for p in await platform.component.get_providers()}
                self._fetched = {name: by_id[pid] for name, pid in platform.providers.items() if pid in by_id}
            except Exception as exc:
                logger.warning("Could not read OAuth provider names: %s", type(exc).__name__)
        fetched = self._fetched or {}
        return {n: self.configured.get(n) or fetched.get(n) or n for n in platform.providers}


class OAuthConnections:
    def __init__(
        self,
        platform: PlatformOAuth,
        store: FlowStore,
        names: DisplayNames | None = None,
        clock: Callable[[], float] = time.time,
        sweep: FlowSweep | None = None,
        *,
        service: OpenService,
    ) -> None:
        self.platform = platform
        self.store = store
        self.service = service
        self.names = names or DisplayNames()
        self.clock = clock
        self.sweep = sweep or FlowSweep()

    @property
    def providers(self) -> dict[str, str]:
        return self.platform.providers

    async def status(self, scope: str) -> list[dict[str, Any]]:
        connected = await self.store.list(self.platform.namespace, scope)
        names = await self.names.get(self.platform)
        out = []
        for name in self.providers:
            doc = connected.get(name) or {}
            authorization_id = doc.get("authorization_id")
            # An authorization PlatformOAuth gave up on (but couldn't delete) is not a connection.
            live = False
            if authorization_id:
                live = not self.platform.is_dropped(scope, name, authorization_id)
            out.append(
                {
                    "name": name,
                    "display_name": names[name],
                    "connected": live,
                    "account": doc.get("account") if live else None,
                    "connected_at": doc.get("connected_at") if live else None,
                }
            )
        return out

    async def start(self, scope: str, name: str, redirect_uri: str) -> FlowStarted:
        """Begin consent: the URL the popup opens, and the flow's public id."""
        started_at = datetime.now(UTC).isoformat()
        async with self.service({}) as (oauth, cookies):
            sess = await oauth.get_authorization_url(provider_id=self.providers[name], redirect_uri=redirect_uri)
        # TODO: a broker that returns a code_verifier puts a secret in this doc; seal it then.
        flow = {
            "scope": scope,
            "provider": name,
            "session": sess.model_dump(exclude_none=True),
            "cookies": {c.name: c.value for c in cookies.jar},
            "created_at": self.clock(),
        }
        await self.store.put(FLOW_NAMESPACE, APP_SCOPE, _flow_id(sess.state), flow)
        await self._sweep_expired()
        return FlowStarted(sess.authorization_url, _flow_id(sess.state), started_at)

    async def _sweep_expired(self) -> None:
        """Delete abandoned flows, if a sweep is due. Never fails ``start``."""
        now = self.clock()
        if not self.sweep.due(now):
            return
        try:
            flows = await self.store.list(FLOW_NAMESPACE, APP_SCOPE)
            expired = [fid for fid, flow in flows.items() if now - _created_at(flow) > FLOW_TTL]
            for fid in expired[: self.sweep.limit]:
                await self.store.delete(FLOW_NAMESPACE, APP_SCOPE, fid)
        except Exception as exc:
            logger.warning("Could not sweep expired OAuth flows: %s", type(exc).__name__)
            return
        if expired:
            logger.info("Swept %d expired OAuth flows", min(len(expired), self.sweep.limit))

    async def finish(self, scope: str, params: Mapping[str, Any]) -> str:
        """Complete consent from the provider's redirect; returns the provider name.

        Order matters: the flow is taken (burned) first, so a cancelled, cross-user or late
        callback can't be replayed; then age, then user, then the provider's error. Once the
        flow is taken every failure is an ``OAuthFlowRejected`` naming the flow and provider.
        """
        state = params.get("state")
        flow = await self.store.take(FLOW_NAMESPACE, APP_SCOPE, _flow_id(state)) if state else None
        if flow is None or not state:  # not a flow anyone is waiting on: the page names no flow
            raise OAuthFlowRejected("This sign-in link has expired or was already used. Start again from the app.")
        name = flow.get("provider")
        found = {"provider": name if isinstance(name, str) else None, "flow": _flow_id(state)}
        try:
            if not isinstance(name, str):  # a damaged flow; _exchange checks the name is a provider
                raise OAuthFlowRejected("This sign-in is for a provider the app no longer offers.")
            data = await self._exchange(scope, flow, name, params)
            profile = data.user_profile
            account = (profile.email or profile.name or profile.id) if profile else None
            await self.store.put(
                self.platform.namespace,
                scope,
                name,
                {
                    "authorization_id": data.authorization_id,
                    "account": account,
                    "connected_at": datetime.now(UTC).isoformat(),
                },
            )
        except OAuthFlowRejected as exc:
            raise OAuthFlowRejected(str(exc), **found) from None
        except Exception as exc:  # the text may carry a response body: type only
            logger.warning("OAuth callback failed: %s", type(exc).__name__)
            raise OAuthFlowRejected("The provider sign-in failed.", **found) from None
        self.platform.forget(scope, name)  # defence in depth: resolve also checks the id
        logger.info("Connected OAuth provider %s", name)
        return name

    async def _exchange(self, scope: str, flow: Mapping[str, Any], name: str, params: Mapping[str, Any]) -> Any:
        """The taken flow's checks (age, user, provider, the provider's error), then the code exchange."""
        from datarobot.auth.oauth import OAuthFlowSession

        if self.clock() - _created_at(flow) > FLOW_TTL:
            raise OAuthFlowRejected("This sign-in link has expired. Start again from the app.")
        if flow.get("scope") != scope:
            raise OAuthFlowRejected("This sign-in was started by a different user.")
        if name not in self.providers:
            raise OAuthFlowRejected("This sign-in is for a provider the app no longer offers.")
        if error := params.get("error"):
            raise OAuthFlowRejected(f"The sign-in was cancelled ({params.get('error_description') or error}).")
        async with self.service(flow.get("cookies") or {}) as (oauth, _):
            data = await oauth.exchange_code(
                provider_id=self.providers[name], sess=OAuthFlowSession(**flow["session"]), params=dict(params)
            )
        if data.token_data is not None:  # platform OAuth never returns one; never keep it
            logger.warning("OAuth exchange for %s returned a token; it was dropped, not stored", name)
        if not data.authorization_id:
            raise OAuthFlowRejected("The provider did not return an authorization. Try again.")
        return data

    async def disconnect(self, scope: str, name: str) -> bool:
        """Forget the authorization here. The platform-side grant is left alone: AsyncOAuth has
        no delete (an open item), so it is orphaned there."""
        removed = await self.store.delete(self.platform.namespace, scope, name)
        self.platform.forget(scope, name)
        return removed is not None
