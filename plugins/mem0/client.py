"""The stock mem0 client (``mem0ai``'s ``AsyncMemoryClient``) against the DataRobot Memory
Service's mem0-compatible route, ``{Settings.enclave_endpoint}/memory/{space_id}``, plus the
plugin's own memory space and the startup entitlement check (``lacks``).

What the stock client does, and how this module copes (mem0ai 2.2.1, checked live on
2026-10-20; see the build note):

- Its constructor validates the key with a *blocking* ``requests.get({host}/v1/ping/)`` and
  refuses to finish without the ``org_id``/``project_id`` it returns. The route exists on
  DataRobot (200, both "default"), so the client is built in a worker thread
  (``asyncio.to_thread``) at startup, again over the same httpx client after a transient ping
  failure (``transient``).
- It authenticates with ``Authorization: Token <api_key>``; DataRobot accepts that (and
  Bearer). It also sends ``Mem0-User-ID: md5(api_key)``, never the key itself.
- ``client=`` overwrites the given httpx client's ``base_url`` and headers, so mem0 always
  gets its own ``httpx.AsyncClient``, never the app's shared Memory Service client.
- Importing ``mem0`` loads ``mem0.memory`` too (qdrant-client, sqlalchemy, openai), turns on
  PostHog telemetry unless ``MEM0_TELEMETRY`` says otherwise, and creates ``~/.mem0`` unless
  ``MEM0_DIR`` is set. ``ensure_env`` (run when this module is imported, before any mem0
  import) forces telemetry off and points ``MEM0_DIR`` at a temp directory. Only this
  module imports ``mem0``, and only inside functions.

Requests go through two transports: ``search`` (on the response path, under the recall
deadline) and everything else (``add``), so each can have its own retry policy, and
each its own connection pool (``pools``), so background extraction can never hold the
connections recall needs.

Mechanics: imports nothing from ``backend.*``.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import tempfile
from collections.abc import Awaitable, Callable
from typing import Any, override

import httpx

from core.proxies import RetryTransportFactory, transports
from core.retries import retrying

logger = logging.getLogger(__name__)

MAX_KEY_CHARS = 72  # the Memory Service's deduplication key limit
SEARCH_CONNECTIONS = 20  # recall, on the response path
ADD_CONNECTIONS = 8  # background extraction; the scheduler runs at most this many adds at once


def ensure_env() -> None:
    """Keep mem0's import side effects local: no PostHog telemetry, no ``~/.mem0``."""
    os.environ["MEM0_TELEMETRY"] = "false"
    os.environ.setdefault("MEM0_DIR", os.path.join(tempfile.gettempdir(), "mem0"))


ensure_env()


def space_key(key: str) -> str:
    """``key`` if it fits the 72-character dedup limit, else a stable shortened form."""
    if len(key) <= MAX_KEY_CHARS:
        return key
    return f"{key[: MAX_KEY_CHARS - 33]}-{hashlib.sha256(key.encode()).hexdigest()[:32]}"


async def resolve_space(
    dr_client: Any, *, space_id: str | None, key: str, llm_model: str, description: str
) -> tuple[str, str | None]:
    """``(space id, its llm_model_name)``: the pinned space, or the one with dedup ``key``
    (created with ``llm_model`` as its extraction model, or adopted as it is)."""
    from datarobot.application_utils.persistence import DRMemorySpace

    if space_id:
        space = await DRMemorySpace.get(dr_client, space_id)
    else:
        space = await DRMemorySpace.post(
            dr_client, deduplication_key=key, llm_model_name=llm_model, description=description
        )
    llm_model_name: str | None = space.llm_model_name
    return space.id, llm_model_name


def lacks(
    endpoint: str,
    token: str,
    name: str,
    *,
    transport: httpx.BaseTransport | None = None,
    retry_transport: RetryTransportFactory | None = None,
) -> bool:
    """Whether DataRobot says the account lacks the entitlement ``name``: ``False`` too when it can't
    answer (an error, a non-200, an unexpected body) after ``retry_transport`` retried any transient
    error. Synchronous, as the startup pre-flight is."""
    try:
        with httpx.Client(**transports(retry_transport, test_transport=transport, sync=True), timeout=10.0) as http:
            response = http.post(
                f"{endpoint.rstrip('/')}/entitlements/evaluate/",
                json={"entitlements": [{"name": name}]},
                headers={"Authorization": f"Bearer {token}"},
            )
            response.raise_for_status()
            return response.json()["entitlements"][0]["value"] is False
    except Exception:  # noqa: BLE001 - no answer, whatever the cause
        return False


def pools(
    search: int = SEARCH_CONNECTIONS, other: int = ADD_CONNECTIONS
) -> tuple[httpx.AsyncHTTPTransport, httpx.AsyncHTTPTransport]:
    """The connection pools for ``search`` and for everything else, kept apart: extraction
    piling up under load can then only wait on its own pool, never take recall's."""

    def pool(size: int) -> httpx.AsyncHTTPTransport:
        return httpx.AsyncHTTPTransport(
            limits=httpx.Limits(max_connections=size, max_keepalive_connections=min(size, 10))
        )

    return pool(search), pool(other)


class SplitTransport(httpx.AsyncBaseTransport):
    """Sends mem0 ``search`` requests through one transport and every other request through
    another (separate retry policies)."""

    def __init__(self, search: httpx.AsyncBaseTransport, other: httpx.AsyncBaseTransport) -> None:
        self.search = search
        self.other = other

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        is_search = request.url.path.rstrip("/").endswith("/memories/search")
        return await (self.search if is_search else self.other).handle_async_request(request)

    @override
    async def aclose(self) -> None:
        await self.search.aclose()
        await self.other.aclose()


async def build_client(
    endpoint: str,
    token: str,
    space_id: str,
    *,
    search_transport: httpx.AsyncBaseTransport,
    other_transport: httpx.AsyncBaseTransport,
    timeout: float = 30.0,
    validate: bool = True,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> Any:
    """An ``AsyncMemoryClient`` for the space, on its own httpx client, closed only once the last ping has
    failed: a retry reuses it. ``validate=False`` skips the constructor's ping (tests: the ping uses
    ``requests``, not httpx)."""
    from mem0 import AsyncMemoryClient

    cls = AsyncMemoryClient
    if not validate:

        class _Unvalidated(AsyncMemoryClient):
            @override
            def _validate_api_key(self) -> None:
                self.org_id = self.project_id = "default"  # what DataRobot's ping returns

        cls = _Unvalidated
    host = f"{endpoint.rstrip('/')}/memory/{space_id}"
    http = httpx.AsyncClient(transport=SplitTransport(search_transport, other_transport), timeout=timeout)
    ping = httpx.URL(f"{host}/v1/ping/")

    @retrying(f"GET {ping.host}{ping.path}", logger, transient, sleep)
    async def connect() -> Any:
        return await asyncio.to_thread(cls, api_key=token, host=host, client=http)

    try:
        return await connect()
    except BaseException:
        await http.aclose()
        raise


def _ping_status(exc: Exception) -> int | None:
    """The status ``build_client``'s ping failed with: on an error status mem0 raises its error while
    handling the ``requests.HTTPError``, which is then its context."""
    import requests

    ping = exc.__context__
    status: int | None = getattr(ping.response, "status_code", None) if isinstance(ping, requests.HTTPError) else None
    return status


def forbidden(exc: Exception) -> bool:
    """Whether ``exc`` is mem0's error for a 403 on ``build_client``'s ping."""
    return _ping_status(exc) == 403


def transient(exc: Exception) -> str | None:
    """Why ``build_client``'s ping failed transiently, as RetryTransport would retry it (a connection
    error, a 429 or 502-504), or None. A certificate failure (``SSLError``) is a connection error
    that is not transient."""
    import requests

    if isinstance(exc, requests.ConnectionError) and not isinstance(exc, requests.exceptions.SSLError):
        return type(exc).__name__
    status = _ping_status(exc)
    return str(status) if status in (429, 502, 503, 504) else None


class Mem0Gateway:
    """The two calls the plugin makes, with the identity filters spelled out."""

    def __init__(self, client: Any) -> None:
        self.client = client

    async def search(
        self,
        query: str,
        *,
        user_id: str,
        agent_id: str,
        top_k: int,
        threshold: float | None = None,
        rerank: bool = False,
    ) -> list[dict[str, Any]]:
        options: dict[str, Any] = {} if threshold is None else {"threshold": threshold}
        if rerank:
            options["rerank"] = True
        result = await self.client.search(
            query, filters={"user_id": user_id, "agent_id": agent_id}, top_k=top_k, **options
        )
        hits = result.get("results") if isinstance(result, dict) else result
        return [h for h in hits or [] if isinstance(h, dict)]

    async def add(self, messages: list[dict[str, str]], *, user_id: str, agent_id: str) -> None:
        await self.client.add(messages, user_id=user_id, agent_id=agent_id)

    async def aclose(self) -> None:
        await self.client.async_client.aclose()
