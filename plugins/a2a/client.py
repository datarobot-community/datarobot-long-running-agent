"""The outbound A2A client: remote agent specs (``A2A_AGENTS``), card discovery, send/resume
over JSON-RPC, and per-call auth headers through the credential seam.

Mechanics: a2a-sdk, httpx and the credential seam (``backend.platform.credentials``) only; nothing
else from ``backend.*``.

* A card comes from the remote (``url`` or ``card_url``) or from DataRobot's agent card registry
  (``registry``: ``registry.py``). Cards are
  fetched once at startup, concurrently, under one deadline. An agent whose card can't be
  fetched is still registered (described by its config, or generically) and its card is fetched
  again on first use, so a remote that starts late needs no restart.
* Calls are non-streaming ``SendMessage`` (v1.0). A remote that answers ``working`` or
  ``submitted`` (a server other than this app, or one that returns immediately) is polled with
  ``GetTask`` until it settles, within the call timeout.
* ``Authorization`` is set per call (``ClientCallContext``), never on the shared HTTP client,
  so one agent's or one user's token can't reach another. Header values are never logged. The
  lazy fetch from a configured card URL sends the caller's credential too, as v1 does: the
  DataRobot token for ``datarobot``, the caller's raw IdP token for ``xaa`` (the exchange needs
  the card first). The startup fetch stays unauthenticated and best-effort.
* The RPC URLs a card advertises are checked against the configured origin (for a registry card,
  its own URL) before any token is
  sent: an ``http`` downgrade of the configured ``https`` host (a proxy without
  X-Forwarded-Proto) is rewritten to the configured origin, and any other host or port gets no
  ``Authorization`` (warned once).
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any

import httpx
from opentelemetry import trace

from a2a.client import ClientCallContext, ClientConfig, ClientFactory
from a2a.client.card_resolver import parse_agent_card
from a2a.types import AgentCard, CancelTaskRequest, GetTaskRequest, Message, Part, Role, SendMessageRequest, Task
from a2a.utils.errors import TaskNotCancelableError
from core.credentials import CredentialSpec, CredentialUnavailable
from core.xaa import AgentKey, RunTokens, exchange

from .registry import REGISTRY_IDS, Key, Registry, RegistryError
from .translate import STATE_NAMES, data_part, interrupts_of, resume_data, text_of, text_part
from .xaa import card_params

logger = logging.getLogger(__name__)

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
CARD_SUFFIX = "/.well-known/agent-card.json"
DR_TOKEN = CredentialSpec("token", "datarobot")
XAA_SUBJECT = CredentialSpec("token", "external")  # the default EXTERNAL_TOKEN_PROVIDER
CANCEL_TIMEOUT = 5.0  # seconds a cancelled run waits for the remote CancelTask
SETTLED = {"completed", "failed", "canceled", "rejected", "input-required", "auth-required"}


@dataclass(frozen=True)
class RemoteAgentSpec:
    name: str
    card_url: str
    description: str | None = None
    # "none", "datarobot" (the caller's DataRobot token, else the app's), "xaa" (the caller's IdP
    # token exchanged for one scoped to this agent, see RemoteAgent.xaa_headers), or a CredentialSpec.
    auth: str | CredentialSpec = "none"
    # (registry key, id), e.g. ("workload_id", "wl-1"), when the card comes from the agent card
    # registry; card_url is then "".
    registry: Key | None = None


def _one_oauth_flow(data: Any) -> Any:
    """A copy of card JSON with each OAuth2 scheme cut to one flow, ``clientCredentials`` (what XAA
    reads) if listed. A v0.3 card may list several (v1 publishes ``authorizationCode`` next to it);
    a2a-sdk's parser rejects more than one."""
    if not isinstance(data, dict):
        return data
    data = copy.deepcopy(data)
    for scheme in (data.get("securitySchemes") or {}).values():
        flows = scheme.get("flows") if isinstance(scheme, dict) else None
        if isinstance(flows, dict):
            flows = {k: v for k, v in flows.items() if v is not None}
            if len(flows) > 1:
                kept = "clientCredentials" if "clientCredentials" in flows else next(iter(flows))
                flows = {kept: flows[kept]}
            scheme["flows"] = flows
    return data


def parse_card(data: Any) -> AgentCard:
    """A card's JSON, from its URL or the registry. See ``_one_oauth_flow``."""
    return parse_agent_card(_one_oauth_flow(data))


def _auth(value: Any, name: str) -> str | CredentialSpec:
    if value in (None, "none"):
        return "none"
    if value in ("datarobot", "xaa"):
        return str(value)
    if isinstance(value, dict) and value.get("kind", "token") == "token" and isinstance(value.get("provider"), str):
        return CredentialSpec("token", value["provider"], scopes=tuple(value.get("scopes") or ()))
    raise ValueError(
        f"A2A_AGENTS[{name}]: auth must be 'none', 'datarobot', 'xaa' or {{'kind': 'token', 'provider': ...}}"
    )


def parse_agents(raw: str) -> list[RemoteAgentSpec]:
    """``A2A_AGENTS``: a JSON list of ``{"name", "url" | "card_url" | "registry", "description"?,
    "auth"?}``. ``url`` is the agent's A2A base URL (its card is at
    ``<url>/.well-known/agent-card.json``); ``registry`` is ``{"workload_id" | "external_id" |
    "deployment_id": id}``. A malformed entry fails at startup."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"A2A_AGENTS is not valid JSON: {exc}") from None
    if not isinstance(data, list):
        raise ValueError("A2A_AGENTS must be a JSON list of agents")
    specs: dict[str, RemoteAgentSpec] = {}
    for entry in data:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not NAME.match(name):
            raise ValueError(f"A2A_AGENTS: each agent needs a name of letters, digits, '-' or '_', got {entry!r}")
        if name in specs:
            raise ValueError(f"A2A_AGENTS: agent {name!r} is listed twice")
        url = entry.get("card_url") or ((entry.get("url") or "").rstrip("/") + CARD_SUFFIX if entry.get("url") else "")
        registry = _registry(entry.get("registry"), name)
        if registry and url:
            raise ValueError(f"A2A_AGENTS[{name}]: give url, card_url or registry, not more than one")
        if not registry and not url.startswith(("http://", "https://")):
            raise ValueError(f"A2A_AGENTS[{name}]: url or card_url must be an http(s) URL")
        description = entry.get("description")
        if description is not None and not isinstance(description, str):
            raise ValueError(f"A2A_AGENTS[{name}]: description must be a string")
        specs[name] = RemoteAgentSpec(name, url, description, _auth(entry.get("auth"), name), registry)
    return list(specs.values())


def _registry(value: Any, name: str) -> Key | None:
    if value is None:
        return None
    ids = {k: v for k, v in value.items() if v} if isinstance(value, dict) else {}
    if len(ids) != 1 or not set(ids) <= REGISTRY_IDS.keys() or not all(isinstance(v, str) for v in ids.values()):
        raise ValueError(f"A2A_AGENTS[{name}]: registry needs exactly one of {', '.join(REGISTRY_IDS)}")
    ((kind, id_),) = ids.items()
    return str(kind), str(id_)


def credential_specs(specs: list[RemoteAgentSpec], *, app_token: bool) -> dict[str, CredentialSpec]:
    """What the agents' ``auth`` needs from the chain (the startup check): every token spec, and
    ``datarobot`` when no app token stands in for the caller's (``STRICT_IDENTITY``, or none set)."""
    return {
        f"A2A agent {s.name!r}": s.auth if isinstance(s.auth, CredentialSpec) else DR_TOKEN
        for s in specs
        if isinstance(s.auth, CredentialSpec) or (s.auth == "datarobot" and not app_token)
    }


def fetch_card(spec: RemoteAgentSpec, *, timeout: float, transport: httpx.BaseTransport | None = None) -> AgentCard:
    with httpx.Client(transport=transport, timeout=timeout) as client:
        response = client.get(spec.card_url)
        response.raise_for_status()
        return parse_card(response.json())


def fetch_cards(
    specs: list[RemoteAgentSpec],
    *,
    timeout: float,
    transport: httpx.BaseTransport | None = None,
    registry: Registry | None = None,
) -> dict[str, AgentCard | None]:
    """Every agent's card, fetched concurrently within ``timeout`` in all; None where it failed
    (logged at WARNING, never raised: the app starts without it). Registry cards come from one
    batched ``Registry.fetch_sync``."""
    cards: dict[str, AgentCard | None] = {s.name: None for s in specs}
    if not specs:
        return cards
    pool = ThreadPoolExecutor(max_workers=min(8, len(specs)), thread_name_prefix="a2a-card")
    futures: dict[str, Future[Any]] = {
        s.name: pool.submit(fetch_card, s, timeout=timeout, transport=transport) for s in specs if not s.registry
    }
    if keys := [s.registry for s in specs if s.registry]:
        batch = pool.submit(_registry_cards, registry, keys, transport)
        futures |= {s.name: batch for s in specs if s.registry}
    done, _ = wait(set(futures.values()), timeout=timeout)
    pool.shutdown(wait=False, cancel_futures=True)
    for spec in specs:
        future = futures[spec.name]
        try:
            if future not in done:
                raise TimeoutError(f"no answer within {timeout:g}s")
            if spec.registry is None:
                cards[spec.name] = future.result()
                continue
            raw = future.result()[spec.registry]
            if isinstance(raw, Exception):
                raise raw
            cards[spec.name] = parse_card(raw)
        except Exception as exc:  # noqa: BLE001 - any failure: log, register it lazily
            logger.warning(
                "A2A agent %s: card %s unavailable (%s); will retry on first use",
                spec.name,
                spec.card_url or f"registry {spec.registry}",
                f"{type(exc).__name__}: {exc}",
            )
    return cards


def _registry_cards(
    registry: Registry | None, keys: list[Key], transport: httpx.BaseTransport | None
) -> dict[Key, dict[str, Any] | Exception]:
    if registry is None:
        raise RegistryError("registry lookup needs DATAROBOT_ENDPOINT and DATAROBOT_API_TOKEN")
    return registry.fetch_sync(keys, transport=transport)


async def auth_headers(ctx: Any, auth: str | CredentialSpec, app_token: str | None) -> dict[str, str]:
    """``Authorization`` for one call on behalf of the run's caller (``ctx`` is the run context).

    ``datarobot`` is the chain's DataRobot token for the caller, else the app token
    (``DATAROBOT_API_TOKEN``; ``None`` under ``STRICT_IDENTITY``), as the MCP plugin does. A token spec is the chain's answer, and a
    credential the user can supply pauses the run (``credential_required``)."""
    if auth == "none":
        return {}
    if auth == "datarobot":
        try:
            token = (await ctx.credential(DR_TOKEN)).token
        except CredentialUnavailable:
            if not app_token:
                raise
            logger.info("A2A call: no DataRobot token for the caller in the chain; using the app token")
            token = app_token
    else:
        token = (await ctx.credential(auth)).token
    return {"Authorization": f"Bearer {token}"}


_DEFAULT_PORTS = {"http": 80, "https": 443}


def _port(url: httpx.URL) -> int | None:
    return url.port or _DEFAULT_PORTS.get(url.scheme)


def same_origin(url: str, configured: str) -> str | None:
    """``url`` (an RPC URL from a card) as it may be called with the configured agent's
    credentials, or None if it points elsewhere. An ``http`` URL on the configured ``https``
    host with no explicit port is rewritten to the configured scheme and port; an ``https``
    URL on the configured ``http`` host's default port is accepted as an upgrade."""
    try:
        u, base = httpx.URL(url), httpx.URL(configured)
    except Exception:  # noqa: BLE001 - an unparseable URL is not ours
        return None
    if not u.host or u.host.lower() != base.host.lower():
        return None
    if u.scheme == base.scheme and _port(u) == _port(base):
        return url
    if base.scheme == "https" and u.scheme == "http" and u.port is None:
        return str(u.copy_with(scheme="https", port=base.port))
    if base.scheme == "http" and u.scheme == "https" and u.port is None and base.port is None:
        return url
    return None


def pin_card(card: AgentCard, configured: str, name: str) -> bool:
    """Rewrite the card's downgraded interface URLs to the configured origin, in place; True
    when every interface is then on that origin (credentials may be sent)."""
    trusted = True
    for iface in card.supported_interfaces:
        pinned = same_origin(iface.url, configured)
        if pinned is None:
            trusted = False
            logger.warning(
                "A2A agent %s: card interface %s is not on the configured origin of %s; "
                "calls will carry no Authorization",
                name,
                iface.url,
                configured,
            )
        elif pinned != iface.url:
            logger.warning(
                "A2A agent %s: card interface %s downgrades the configured https origin; using %s",
                name,
                iface.url,
                pinned,
            )
            iface.url = pinned
    return trusted


@dataclass
class RemoteResult:
    state: str
    task_id: str = ""
    context_id: str = ""
    text: str = ""
    interrupts: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def of_task(cls, task: Task) -> RemoteResult:
        reply = "\n".join("".join(p.text for p in a.parts if p.WhichOneof("content") == "text") for a in task.artifacts)
        status_text = text_of(task.status.message) if task.status.HasField("message") else ""
        return cls(
            state=STATE_NAMES.get(task.status.state, "working"),
            task_id=task.id,
            context_id=task.context_id,
            text=reply.strip() or status_text,
            interrupts=interrupts_of(task.status.message),
        )


class Pool:
    """The HTTP clients every remote agent shares (closed by the plugin's lifespan). ``client`` for
    A2A calls, never retried (a repeated SendMessage could start a second task); ``retrying`` for
    requests safe to repeat (card and registry fetches, the token exchange), retried on transient
    errors with ``retry`` (``context.retry_transport``)."""

    def __init__(self, *, timeout: float, transport: httpx.AsyncBaseTransport | None = None, retry: Any = None) -> None:
        self.timeout = timeout
        self.transport = transport
        self.retry = retry
        self._client: httpx.AsyncClient | None = None
        self._retrying: httpx.AsyncClient | None = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(transport=self.transport, timeout=self.timeout)
        return self._client

    @property
    def retrying(self) -> httpx.AsyncClient:
        if self._retrying is None:
            inner = self.transport or httpx.AsyncHTTPTransport()
            transport = self.retry(inner) if self.retry else inner
            self._retrying = httpx.AsyncClient(transport=transport, timeout=self.timeout)
        return self._retrying

    async def aclose(self) -> None:
        for client in (self._client, self._retrying):
            if client is not None:
                await client.aclose()
        self._client = self._retrying = None


class RemoteAgent:
    def __init__(
        self,
        spec: RemoteAgentSpec,
        card: AgentCard | None,
        pool: Pool,
        *,
        poll_interval: float = 0.5,
        key: AgentKey | None = None,
        subject: CredentialSpec = XAA_SUBJECT,
        registry: Registry | None = None,
    ) -> None:
        self.spec = spec
        self.registry = registry
        if registry is not None and spec.registry is not None:
            registry.register(spec.registry)
        self.key = key  # the agent's IdP key, for auth "xaa"
        self._tokens = RunTokens()
        self.subject = subject  # the caller's IdP token, for auth "xaa" (EXTERNAL_TOKEN_PROVIDER)
        self.card = card
        self.pool = pool
        self.poll_interval = poll_interval
        self._client: Any = None
        self._raw: Any = None  # the registry's card JSON that self.card was parsed from
        self._trusted = False

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def description(self) -> str:
        if self.card is not None and self.card.description:
            return self.card.description
        return self.spec.description or f"Remote A2A agent {self.spec.name}"

    async def _a2a(self, headers: dict[str, str], *, idp: bool = False) -> Any:
        """The SDK client, fetching the card first when needed. ``headers`` go to a configured
        card URL; a registry lookup gets them only when they carry the caller's IdP token
        (``idp``, from ``xaa_headers``), never the exchanged one."""
        if self.spec.registry is not None:
            if self.registry is None:
                raise RegistryError("registry lookup needs DATAROBOT_ENDPOINT and DATAROBOT_API_TOKEN")
            caller = headers if idp else None
            raw = await self.registry.get(self.spec.registry, self.pool.retrying, caller)
            if raw is not self._raw:  # a new card (the registry parsed it already): a new SDK client
                self.card, self._raw, self._client = parse_card(raw), raw, None
        elif self.card is None:
            response = await self.pool.retrying.get(self.spec.card_url, headers=headers)
            response.raise_for_status()
            self.card = parse_card(response.json())
        if self._client is None:
            card = AgentCard()
            card.CopyFrom(self.card)
            # A registry card is DataRobot's, so its own URL is the origin.
            origin = self.spec.card_url or (card.supported_interfaces[0].url if card.supported_interfaces else "")
            self._trusted = pin_card(card, origin, self.name)
            factory = ClientFactory(ClientConfig(httpx_client=self.pool.client, streaming=False))
            self._client = factory.create(card)
        return self._client

    async def xaa_headers(self, ctx: Any) -> dict[str, str]:
        """``Authorization`` for auth ``xaa``: the caller's IdP token (the chain's ``subject``:
        the request header, else the token stored with the thread) exchanged for one scoped to
        this agent, with the settings its card publishes. A card not fetched yet is fetched with the
        raw IdP token, as v1 does (module docstring). No IdP token: ``CredentialUnavailable``."""
        if self.key is None:
            raise RuntimeError(f"A2A agent {self.name}: auth 'xaa' needs the agent's IdP key")
        token = (await ctx.credential(self.subject)).token
        await self._a2a({"Authorization": f"Bearer {token}"}, idp=True)
        assert self.card is not None  # _a2a fetched it
        card, key = self.card, self.key
        exchanged = await self._tokens.get(
            ctx, self.name, token, lambda: exchange(card_params(card), token, key, self.pool.retrying)
        )
        return {"Authorization": f"Bearer {exchanged}"}

    def forget_xaa(self, ctx: Any) -> bool:
        """Drop the run's exchanged token (the remote rejected it); True when there was one."""
        return self._tokens.drop(ctx, self.name)

    async def send(
        self, parts: list[Part], *, context_id: str, task_id: str | None = None, headers: dict[str, str] | None = None
    ) -> RemoteResult:
        headers = dict(headers or {})
        client = await self._a2a(headers)
        if not self._trusted and any(k.lower() == "authorization" for k in headers):
            headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
        message = Message(
            message_id=str(uuid.uuid4()), role=Role.ROLE_USER, parts=parts, context_id=context_id, task_id=task_id or ""
        )
        call = ClientCallContext(service_parameters=headers, timeout=self.pool.timeout)
        deadline = time.monotonic() + self.pool.timeout
        result: RemoteResult | None = None
        async for response in client.send_message(SendMessageRequest(message=message), context=call):
            if response.HasField("task"):
                result = RemoteResult.of_task(response.task)
            elif response.HasField("message"):
                result = RemoteResult(
                    "completed", task_id or "", response.message.context_id or context_id, text_of(response.message)
                )
        if result is None:
            raise RuntimeError("The remote agent sent no task or message")
        delay = self.poll_interval
        try:
            while result.state not in SETTLED:
                if time.monotonic() + delay > deadline:
                    raise TimeoutError(f"The remote task is still {result.state} after {self.pool.timeout:g}s")
                await asyncio.sleep(delay)
                delay = min(delay * 2, 5.0)
                result = RemoteResult.of_task(await client.get_task(GetTaskRequest(id=result.task_id), context=call))
        except asyncio.CancelledError:
            if result.task_id:
                await self._cancel_remote(result.task_id, headers)
            raise
        return result

    async def _cancel_remote(self, task_id: str, headers: dict[str, str]) -> None:
        """The run was cancelled while the remote task was still running (DEL-6): ``CancelTask``
        it, best effort and bounded, and record the outcome. Never raises; the caller re-raises
        the cancellation. A repeat cancel gets ``not cancelable`` from the remote."""
        try:
            async with asyncio.timeout(min(self.pool.timeout, CANCEL_TIMEOUT)):
                outcome = (await self.cancel(task_id, headers=headers)).state
        except TimeoutError:
            outcome = "timeout"
        except TaskNotCancelableError:
            outcome = "not cancelable"
        except Exception as exc:  # noqa: BLE001 - best effort; the run is cancelled either way
            outcome = f"error: {type(exc).__name__}"
        logger.info("A2A agent %s: run cancelled; remote task %s cancel: %s", self.name, task_id, outcome)
        trace.get_current_span().add_event(
            "a2a.remote_cancel", {"a2a.agent": self.name, "a2a.task_id": task_id, "a2a.cancel_outcome": outcome}
        )

    async def cancel(self, task_id: str, *, headers: dict[str, str] | None = None) -> RemoteResult:
        """``CancelTask`` on the remote task (e.g. the user declined its plain-text question)."""
        headers = dict(headers or {})
        client = await self._a2a(headers)
        if not self._trusted:
            headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
        call = ClientCallContext(service_parameters=headers, timeout=self.pool.timeout)
        return RemoteResult.of_task(await client.cancel_task(CancelTaskRequest(id=task_id), context=call))

    async def ask(self, text: str, *, context_id: str, headers: dict[str, str] | None = None) -> RemoteResult:
        return await self.send([text_part(text)], context_id=context_id, headers=headers)

    async def answer(
        self, entries: list[dict[str, Any]], *, task_id: str, context_id: str, headers: dict[str, str] | None = None
    ) -> RemoteResult:
        """Resume the remote ``input-required`` task with resume entries (``translate.resume_entry``)."""
        return await self.send(
            [data_part(resume_data(entries))], context_id=context_id, task_id=task_id, headers=headers
        )
