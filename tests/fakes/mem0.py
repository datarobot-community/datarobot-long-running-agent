"""Offline fakes for the mem0 plugin: an in-memory mem0 gateway and the Memory Service's
space routes (``POST new/``, ``GET {id}/``) as an httpx MockTransport."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx
from datarobot.application_utils.persistence import DRMemoryServiceClient

from tests.fakes.memory import ENDPOINT, SPACE_ID


@dataclass
class FakeMem0Gateway:
    """Memories per ``(user_id, agent_id)``; search is a case-insensitive word match. Records
    every call. ``delay``/``fail`` apply to the named operation ("search" or "add")."""

    memories: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    searches: list[dict[str, Any]] = field(default_factory=list)
    adds: list[dict[str, Any]] = field(default_factory=list)
    delay: dict[str, float] = field(default_factory=dict)
    fail: dict[str, BaseException] = field(default_factory=dict)
    closed: bool = False

    def seed(self, user_id: str, agent_id: str, *facts: str) -> None:
        self.memories.setdefault((user_id, agent_id), []).extend(facts)

    async def _maybe(self, op: str) -> None:
        if op in self.delay:
            await asyncio.sleep(self.delay[op])
        if op in self.fail:
            raise self.fail[op]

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
        self.searches.append({"query": query, "filters": {"user_id": user_id, "agent_id": agent_id}, "top_k": top_k})
        await self._maybe("search")
        words = {w.strip("?.,!").lower() for w in query.split() if len(w) > 3}
        facts = self.memories.get((user_id, agent_id), [])
        # A fact sharing a word with the query scores 0.9, any other 0.1: like mem0, the nearest
        # facts come back however far they are, unless a threshold drops them.
        scored = sorted(
            ((0.9 if words & {w.strip("?.,!").lower() for w in f.split()} else 0.1, f) for f in facts),
            key=lambda x: -x[0],
        )
        return [
            {"id": uuid.uuid4().hex, "memory": f, "score": score}
            for score, f in scored[:top_k]
            if threshold is None or score >= threshold
        ]

    async def add(self, messages: list[dict[str, str]], *, user_id: str, agent_id: str) -> None:
        self.adds.append({"messages": messages, "user_id": user_id, "agent_id": agent_id})
        await self._maybe("add")
        for m in messages:
            if m["role"] == "user":
                self.seed(user_id, agent_id, m["content"])

    async def aclose(self) -> None:
        self.closed = True


class SpaceRoutes:
    """The Memory Service's space routes: ``POST new/`` creates (or 409s on a known dedup
    key, like the service) and ``GET {id}/`` reads. Records each request."""

    def __init__(self, existing: dict[str, dict[str, Any]] | None = None) -> None:
        self.spaces: dict[str, dict[str, Any]] = {SPACE_ID: {"memorySpaceId": SPACE_ID, "deduplicationKey": "chat"}}
        self.spaces.update(existing or {})
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api/v2/memory/").strip("/")
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, path, body))
        if request.method == "POST" and path == "new":
            assert body is not None
            key = body.get("deduplicationKey")
            if existing := next((s for s in self.spaces.values() if key and s.get("deduplicationKey") == key), None):
                return httpx.Response(
                    409, json={"message": "exists", "existingMemorySpaceId": existing["memorySpaceId"]}
                )
            space = {"memorySpaceId": uuid.uuid4().hex, **body}
            self.spaces[space["memorySpaceId"]] = space
            return httpx.Response(201, json=space)
        if request.method == "GET" and path in self.spaces:
            return httpx.Response(200, json=self.spaces[path])
        return httpx.Response(404, json={"detail": "not found"})

    def client(self) -> DRMemoryServiceClient:
        return DRMemoryServiceClient(
            endpoint=ENDPOINT, api_token="t", http_client=httpx.AsyncClient(transport=httpx.MockTransport(self.handle))
        )


class StubMemory:
    """Just what the plugin's lifespan uses of a MemoryContext."""

    def __init__(self, routes: SpaceRoutes, chat_space_id: str = SPACE_ID) -> None:
        self.client = routes.client()
        self.calls = None
        self._chat = chat_space_id

    async def space(self) -> Any:
        return type("Space", (), {"id": self._chat})()
