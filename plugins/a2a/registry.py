"""DataRobot's agent card registry, for ``A2A_AGENTS[].registry``: caller-first lookups, the
soft and hard TTLs, the cooldowns, the store copy and the background refresh. What each does:
``plugins/a2a/README.md#registry``."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import random
import time
from collections.abc import AsyncGenerator, Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import httpx

from core.storage import APP_SCOPE

logger = logging.getLogger(__name__)

# A2A_AGENTS[].registry keys -> (the registry's query parameter, the id field on an entry).
REGISTRY_IDS = {
    "workload_id": ("workloadIds", "workloadId"),
    "external_id": ("externalIds", "externalId"),
    "deployment_id": ("deploymentIds", "deploymentId"),
}
COOLDOWN = (30.0, 60.0)  # seconds the registry, or the app token, is skipped after a failure
KEY_REJECTED = (401, 403)
STORE_NAMESPACE = "a2a_registry_cards"
STORE_TIMEOUT = 0.2  # seconds a memory miss waits for the store before asking the registry
MIN_REFRESH = 60.0
MAX_BACKOFF = 15 * 60.0
MAX_IDS = 20  # ids the registry takes in one parameter
PAGE_SIZE = 100  # the registry's largest page
MAX_PAGES = 100  # stops a ``next`` link that never ends

Key = tuple[str, str]  # (A2A_AGENTS registry key, id), e.g. ("workload_id", "wl-1")


class RegistryError(RuntimeError):
    """The registry lookup failed. The text never carries a token."""


def _seconds(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    try:
        value = float(raw) if raw else default
    except ValueError:
        raise ValueError(f"{name} must be a number of seconds, got {raw!r}") from None
    if value < 0:
        raise ValueError(f"{name} must be 0 or more, got {raw!r}")
    return value


@dataclass(frozen=True)
class RegistrySettings:
    url: str  # where the GET goes, e.g. https://app.datarobot.com/api/v2/agentCards/
    token: str | None  # DATAROBOT_API_TOKEN
    hard_ttl: float = 24 * 3600.0
    soft_ttl: float = 24 * 3600.0
    timeout: float = 30.0

    @classmethod
    def from_env(cls, endpoint: str | None, token: str | None) -> RegistrySettings:
        """``AGENT_CARD_REGISTRY_*``, the same names and defaults as v1. ``prefer_enclave`` uses
        ``https://$DR_WORKLOAD_EXTERNAL_URL_HOST/api/v2`` when that and its prefix are set."""
        base = endpoint or ""
        source = os.getenv("AGENT_CARD_REGISTRY_SOURCE", "datarobot_endpoint").strip()
        if source not in ("datarobot_endpoint", "prefer_enclave"):
            raise ValueError(f"AGENT_CARD_REGISTRY_SOURCE must be datarobot_endpoint or prefer_enclave, got {source!r}")
        host = os.getenv("DR_WORKLOAD_EXTERNAL_URL_HOST", "").strip()
        if source == "prefer_enclave" and host and os.getenv("DR_WORKLOAD_EXTERNAL_URL_PREFIX", "").strip():
            base = f"https://{host.removeprefix('https://').rstrip('/')}/api/v2"
        path = os.getenv("AGENT_CARD_REGISTRY_PATH", "/agentCards/").strip()
        if not path or "://" in path or path.lstrip("/").startswith("api/v2"):
            raise ValueError(f"AGENT_CARD_REGISTRY_PATH must be a path under /api/v2, got {path!r}")
        hard = _seconds("AGENT_CARD_REGISTRY_CACHE_TTL", 24 * 3600.0)
        soft = _seconds("AGENT_CARD_REGISTRY_SOFT_CACHE_TTL", hard) if hard else 0.0
        if soft > hard:
            raise ValueError("AGENT_CARD_REGISTRY_SOFT_CACHE_TTL can't exceed AGENT_CARD_REGISTRY_CACHE_TTL")
        url = f"{base.rstrip('/')}/{path.lstrip('/')}" if base else ""
        timeout = _seconds("AGENT_CARD_REGISTRY_TIMEOUT", 30.0) or 30.0
        return cls(url, token, hard, soft, timeout)


class Registry:
    """Cards by ``Key``, as raw JSON, with the time each was fetched."""

    def __init__(
        self,
        settings: RegistrySettings,
        *,
        clock: Callable[[], float] = time.time,
        rng: random.Random | None = None,
        check: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.settings = settings
        self.store: Any = None  # the app's DocStore, set by ``attach``
        self._check = check  # raises on a card the client can't use, which then isn't kept
        self._clock = clock
        self._rng = rng or random.Random()
        self._cards: dict[Key, tuple[dict[str, Any], float]] = {}
        self._aliases: dict[Key, tuple[Key, ...]] = {}  # the entry's primary id and its external id, if any
        self._keys: set[Key] = set()
        self._unhealthy_until = 0.0
        self._token_rejected_until = 0.0
        self._lock = asyncio.Lock()

    def register(self, key: Key) -> None:
        self._keys.add(key)

    def _headers(self, caller: dict[str, str] | None) -> dict[str, str]:
        if not self.settings.url or not self.settings.token:
            raise RegistryError("registry lookup needs DATAROBOT_ENDPOINT and DATAROBOT_API_TOKEN")
        return caller or {"Authorization": f"Bearer {self.settings.token}"}

    async def attach(self, store: Any) -> None:
        """Use ``store`` from now on, and write the cards fetched before it (at startup) to it."""
        self.store = store
        for key, (card, at) in list(self._cards.items()):
            await self._save(key, card, at)

    async def _save(self, key: Key, card: dict[str, Any], at: float) -> None:
        if self.store is None:
            return
        doc = {"card": card, "fetched_at": at, "aliases": [list(k) for k in self._aliases.get(key, (key,))]}
        try:
            await self.store.put(STORE_NAMESPACE, APP_SCOPE, _doc_id(key), doc)
        except Exception as exc:  # noqa: BLE001 - the store is a fallback; the card is in memory
            logger.warning("Agent card registry: couldn't store the card for %s %s: %s", *key, type(exc).__name__)

    async def _load(self, key: Key) -> None:
        """The store's copy into memory, if it has one within ``STORE_TIMEOUT``."""
        if self.store is None or key in self._cards:
            return
        try:
            doc = await asyncio.wait_for(self.store.get(STORE_NAMESPACE, APP_SCOPE, _doc_id(key)), STORE_TIMEOUT)
        except Exception as exc:  # noqa: BLE001 - a slow or failing store: ask the registry
            logger.info("Agent card registry: no stored card for %s %s (%s)", *key, type(exc).__name__)
            return
        if doc and isinstance(doc.get("card"), dict):
            aliases = tuple((str(k), str(v)) for k, v in doc.get("aliases") or [key]) or (key,)
            self._keep(aliases, doc["card"], float(doc.get("fetched_at") or 0))

    async def _drop(self, key: Key) -> None:
        """Forget ``key`` and its aliases, here and in the store: never served stale again."""
        for alias in self._aliases.pop(key, (key,)):
            self._cards.pop(alias, None)
            self._aliases.pop(alias, None)
            if self.store is not None:
                with contextlib.suppress(Exception):
                    await self.store.delete(STORE_NAMESPACE, APP_SCOPE, _doc_id(alias))

    def _usable(self, card: dict[str, Any]) -> dict[str, Any]:
        if self._check is not None:
            try:
                self._check(card)
            except Exception as exc:
                raise RegistryError(f"the registry's card can't be used: {type(exc).__name__}") from exc
        return card

    def pick(self, key: Key, entries: list[Any]) -> tuple[dict[str, Any], tuple[Key, ...]]:
        """The raw card for ``key`` from registry entries (only those whose id is ``key``'s),
        and its entry's ids (see ``_aliases``). Several entries (an external id can repeat): the first."""
        field, value = REGISTRY_IDS[key[0]][1], key[1]
        entries = [e for e in entries if isinstance(e, dict) and e.get("agentCard") and e.get(field) == value]
        if not entries:
            raise LookupError(f"no card in the agent card registry for {key[0]} {value}")
        if len(entries) > 1:
            logger.warning("Agent card registry: %d cards for %s %s; using the first", len(entries), *key)
        entry = entries[0]
        aliases = tuple((kind, str(entry[f])) for kind, (_, f) in REGISTRY_IDS.items() if entry.get(f))
        return entry["agentCard"], aliases

    def fresh(self, key: Key) -> dict[str, Any] | None:
        hit = self._cards.get(key)
        return hit[0] if hit and self._clock() - hit[1] < self.settings.soft_ttl else None

    def _keep(self, keys: tuple[Key, ...], card: dict[str, Any], at: float | None = None) -> float:
        at = self._clock() if at is None else at
        for key in keys:
            self._cards[key], self._aliases[key] = (card, at), keys
        return at

    def _requests(self, kind: str, ids: list[str]) -> Iterator[dict[str, str]]:
        """The first page's params for each request: one id kind each (the registry rejects
        ``workloadIds`` with ``deploymentIds``, and AND-matches either with ``externalIds``), at
        most ``MAX_IDS`` ids. Each request then follows its ``next`` links."""
        for i in range(0, len(ids), MAX_IDS):
            yield {REGISTRY_IDS[kind][0]: ",".join(ids[i : i + MAX_IDS]), "limit": str(PAGE_SIZE)}

    def fetch_sync(
        self, keys: list[Key], *, transport: httpx.BaseTransport | None = None
    ) -> dict[Key, dict[str, Any] | Exception]:
        """The startup fetch, with the app token: each key's raw card, or why it has none. It
        fills the cache. A failed request raises."""
        headers, found = self._headers(None), {}
        with httpx.Client(transport=transport, timeout=self.settings.timeout) as client:
            for kind, ids in _by_kind(keys).items():
                entries: list[Any] = []
                for params in self._requests(kind, ids):
                    url: str | None = self.settings.url
                    for _ in range(MAX_PAGES):
                        response = client.get(url, params=params, headers=headers)
                        response.raise_for_status()
                        data, url = _page(response.json())
                        entries, params = entries + data, None
                        if not url:
                            break
                for id_ in ids:
                    try:
                        card, aliases = self.pick((kind, id_), entries)
                        self._keep(aliases, self._usable(card))
                        found[(kind, id_)] = card
                    except (LookupError, RegistryError) as exc:
                        found[(kind, id_)] = exc
        return found

    async def get(self, key: Key, client: httpx.AsyncClient, caller: dict[str, str] | None = None) -> dict[str, Any]:
        """The card for ``key``: fresh from the cache, else fetched (as ``caller`` first, when
        given), else the old one within the hard TTL. Raises ``RegistryError`` or ``LookupError``."""
        if card := self.fresh(key):
            return card
        await self._load(key)
        if card := self.fresh(key):
            return card
        reason = ""
        if caller:
            try:
                return await self._fetch(key, client, caller)
            except (RegistryError, LookupError) as exc:
                reason = str(exc)
                logger.warning(
                    "Agent card registry: caller lookup for %s %s failed (%s); using the app token", *key, exc
                )
        try:
            return await self._with_app_token(key, client)
        except RegistryError as exc:
            if card := await self._stale(key):
                return card
            raise RegistryError(f"{exc} (caller lookup: {reason})" if reason else str(exc)) from exc

    async def _with_app_token(self, key: Key, client: httpx.AsyncClient) -> dict[str, Any]:
        async with self._lock:
            if card := self.fresh(key):
                return card
            try:
                return await self._fetch(key, client, None)
            except LookupError:
                await self._drop(key)  # gone from the registry
                raise

    async def _fetch(self, key: Key, client: httpx.AsyncClient, caller: dict[str, str] | None) -> dict[str, Any]:
        return await self._store(key, await self._entries(key[0], [key[1]], client, caller))

    async def _store(self, key: Key, entries: list[Any]) -> dict[str, Any]:
        """``key``'s card from ``entries``, kept in memory and the store under every alias."""
        card, aliases = self.pick(key, entries)
        at = self._keep(aliases, self._usable(card))
        for alias in aliases:
            await self._save(alias, card, at)
        return card

    async def _entries(
        self, kind: str, ids: list[str], client: httpx.AsyncClient, caller: dict[str, str] | None
    ) -> list[Any]:
        """Every registry entry for ``ids``, one ``kind``: see ``_requests``."""
        now = time.monotonic()
        if now < self._unhealthy_until:
            raise RegistryError(f"agent card registry cooldown, {self._unhealthy_until - now:.0f}s left")
        if caller is None and now < self._token_rejected_until:
            raise RegistryError(
                f"the registry rejected the app token, {self._token_rejected_until - now:.0f}s to retry"
            )
        headers, entries = self._headers(caller), []
        try:
            for params in self._requests(kind, ids):
                url: str | None = self.settings.url
                for _ in range(MAX_PAGES):
                    response = await client.get(url, params=params, headers=headers, timeout=self.settings.timeout)
                    response.raise_for_status()
                    data, url = _page(response.json())
                    entries, params = entries + data, None
                    if not url:
                        break
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if caller is None:
                self._hold(rejected=status in KEY_REJECTED, why=f"HTTP {status}")
            raise RegistryError(f"agent card registry answered HTTP {status}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            if caller is None:
                self._hold(rejected=False, why=type(exc).__name__)
            raise RegistryError(f"agent card registry request failed: {type(exc).__name__}") from exc
        return entries

    def _hold(self, *, rejected: bool, why: str) -> None:
        until = time.monotonic() + self._rng.uniform(*COOLDOWN)
        if rejected:
            self._token_rejected_until = until
            logger.warning("Agent card registry rejected the app token (%s); app-token lookups wait", why)
        else:
            self._unhealthy_until = until
            logger.warning("Agent card registry failed (%s); lookups skip it for a while", why)

    async def _stale(self, key: Key) -> dict[str, Any] | None:
        """The old card within the hard TTL, from memory or the store."""
        await self._load(key)
        hit = self._cards.get(key)
        if hit and self._clock() - hit[1] < self.settings.hard_ttl:
            logger.warning("Agent card registry unreachable; serving the cached card for %s %s", *key)
            return hit[0]
        return None

    async def refresh(self, client: httpx.AsyncClient) -> None:
        """Fetch every registered key that isn't fresh, batched as ``_requests`` says, with the
        app token. A key gone from the registry is dropped. Raises when one fails."""
        failed = []
        async with self._lock:
            for kind, ids in _by_kind(k for k in sorted(self._keys) if self.fresh(k) is None).items():
                try:
                    entries = await self._entries(kind, ids, client, None)
                except RegistryError as exc:
                    failed.append(f"{kind}: {exc}")
                    continue
                for id_ in ids:
                    try:
                        await self._store((kind, id_), entries)
                    except LookupError as exc:
                        await self._drop((kind, id_))
                        failed.append(str(exc))
                    except RegistryError as exc:
                        failed.append(f"{kind} {id_}: {exc}")
        if failed:
            raise RegistryError("; ".join(failed))

    def sleep_seconds(self, failures: int) -> float:
        """The background refresh's next pause: half the soft TTL (at least 60 s), doubled per
        failure up to 15 minutes, with +/-50 % jitter."""
        base = max(MIN_REFRESH, self.settings.soft_ttl / 2)
        delay = (
            base
            if failures <= 0
            else min(min(MAX_BACKOFF, max(base, self.settings.soft_ttl)), base * 2 ** min(failures, 16))
        )
        return float(delay * self._rng.uniform(0.5, 1.5))

    @contextlib.asynccontextmanager
    async def refreshing(self, client: httpx.AsyncClient) -> AsyncGenerator[None]:
        """Keep the registered cards fresh in the background while the app runs."""
        if not self._keys or not self.settings.soft_ttl:
            yield
            return

        async def loop() -> None:
            failures = 0
            while True:
                await asyncio.sleep(self.sleep_seconds(failures))
                try:
                    await self.refresh(client)
                    failures = 0
                except Exception as exc:  # noqa: BLE001 - the loop goes on; cards stay
                    failures += 1
                    logger.warning("Agent card registry background refresh failed (%d in a row): %s", failures, exc)

        task = asyncio.create_task(loop())
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


def _by_kind(keys: Iterable[Key]) -> dict[str, list[str]]:
    ids: dict[str, list[str]] = {}
    for kind, id_ in keys:
        if id_ not in ids.setdefault(kind, []):
            ids[kind].append(id_)
    return ids


def _page(body: Any) -> tuple[list[Any], str | None]:
    """One answer's entries and its ``next`` link."""
    if not isinstance(body, dict):
        return [], None
    return list(body.get("data") or []), body.get("next") or None


def _doc_id(key: Key) -> str:
    return f"{key[0]}:{key[1]}"
