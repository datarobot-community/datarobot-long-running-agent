"""An in-memory fake of the DataRobot Memory Service, served through ``httpx.MockTransport``.

The real SDK (``datarobot.application_utils.persistence``) runs unchanged against it, so
tests exercise the same wire calls as production and can count them by method + path.

Fidelity rules that the tests depend on (see the SDK's ``_client.py`` and ``session.py``):

* A dedup 409 on session create carries ``errorName``/``existingSessionId``; a stale
  ``If-Match`` 409 on PATCH carries neither (so the SDK raises the right exception class).
* PATCH replaces the whole ``metadata`` object (the SDK resends every field), and stores an
  explicit ``null`` as null.
* The session list filters ``description`` and ``deduplicationKey`` by case-insensitive
  substring: the SDK matches the dedup key exactly on the client side.
* DELETE is a soft delete. ``deleted_keeps_dedup`` says whether a deleted session still
  claims its dedup key. Measured on 2026-10-17: it does
  not: a POST with the same key after a delete creates a new session. Hence the default.
* Session metadata is capped at 16384 bytes of (ASCII-escaped) JSON, answered with a 422,
  as measured by the same script.
* An event body's fields next to ``content`` are capped at 65536 bytes of the same JSON, answered with a
  422, as measured on 2026-12-22 with a batch POST of one event. Assumed: a PATCH has the same cap, and
  one event over it refuses its whole batch.
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx

from backend.platform.memory import MAX_EVENT_FIELDS_BYTES, endpoint_key

BASE_PATH = "/api/v2/memory/"
ENDPOINT = "http://fake/api/v2"
SPACE_ID = "5f0000000000000000000001"
MAX_CONTENT = 100_000
MAX_METADATA = 16_384  # measured: counted on ASCII-escaped JSON


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class _Session:
    id: str
    dedup: str | None
    description: str
    metadata: dict[str, Any]
    participants: list[str]
    version: int = 1
    deleted: bool = False
    created_at: str = field(default_factory=_now)
    events: list[dict[str, Any]] = field(default_factory=list)

    def wire(self) -> dict[str, Any]:
        out = {
            "id": self.id,
            "description": self.description,
            "metadata": json.loads(json.dumps(self.metadata)),
            "participants": self.participants,
            "version": self.version,
            "createdAt": self.created_at,
        }
        if self.dedup is not None:
            out["deduplicationKey"] = self.dedup
        return out


def _metadata_too_big(metadata: dict[str, Any] | None) -> httpx.Response | None:
    if metadata is not None and len(json.dumps(metadata)) > MAX_METADATA:
        return httpx.Response(422, json={"detail": [{"msg": f"Value error, metadata exceeds {MAX_METADATA} bytes"}]})
    return None


def _extra_too_big(body: dict[str, Any] | None) -> httpx.Response | None:
    if len(json.dumps({k: v for k, v in (body or {}).items() if k != "content"})) > MAX_EVENT_FIELDS_BYTES:
        return httpx.Response(
            422, json={"detail": f"extra fields exceed {MAX_EVENT_FIELDS_BYTES} bytes when serialized"}
        )
    return None


@dataclass
class _Fault:
    key: str
    status: int | None
    exc: Callable[..., Exception] | None  # an exception class taking request=, e.g. httpx.ConnectError
    headers: dict[str, str]
    times: int | None
    after_apply: bool
    match: Callable[[httpx.Request, _Session | None], bool] | None
    hits: int = 0


def _event_wire(event: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in event.items() if k != "deleted"}


class FakeMemoryService:
    def __init__(self, *, deleted_keeps_dedup: bool = False) -> None:
        self.deleted_keeps_dedup = deleted_keeps_dedup
        self.sessions: dict[str, _Session] = {}
        self.calls: Counter[str] = Counter()
        self.statuses: Counter[int] = Counter()
        self._ids = itertools.count(1)
        self._before_patch: list[Callable[[], Any]] = []
        self._before_post: list[Callable[[], Any]] = []
        self._faults: list[_Fault] = []
        self.transport = httpx.MockTransport(self._handle)

    # ── test hooks ───────────────────────────────────────────────────────

    def before_patch(self, fn: Callable[[], Any]) -> None:
        """Run ``fn`` (sync or async) once, just before the next session PATCH is applied."""
        self._before_patch.append(fn)

    def before_post(self, fn: Callable[[], Any]) -> None:
        """Run ``fn`` once, just before the next session POST is applied."""
        self._before_post.append(fn)

    def fault(
        self,
        method: str,
        path: str,
        *,
        status: int | None = 502,
        exc: Callable[..., Exception] | None = None,
        headers: dict[str, str] | None = None,
        times: int | None = 1,
        after_apply: bool = False,
        match: Callable[[httpx.Request, _Session | None], bool] | None = None,
    ) -> _Fault:
        """Fail the next ``times`` (None: every) matching request, then answer normally.

        ``path`` is relative to the space, with ``{id}`` for ids: ``"sessions/"``,
        ``"sessions/{id}/events/batch/"``. ``match(request, session)`` narrows it further
        (``session`` is the one in the path, if any). The request is still counted. It fails
        with ``exc`` (raised, e.g. ``httpx.ConnectError``) or else ``status``, before it is
        applied, or with ``after_apply=True`` after it was applied (the response is lost).
        """
        fault = _Fault(
            endpoint_key(method, BASE_PATH + "{id}/" + path), status, exc, headers or {}, times, after_apply, match
        )
        self._faults.append(fault)
        return fault

    def _take_fault(self, key: str, request: httpx.Request, session: _Session | None) -> _Fault | None:
        for fault in self._faults:
            if fault.key == key and (fault.times is None or fault.hits < fault.times):
                if fault.match is None or fault.match(request, session):
                    fault.hits += 1
                    return fault
        return None

    def total(self) -> int:
        return sum(self.calls.values())

    def reset_calls(self) -> None:
        self.calls.clear()
        self.statuses.clear()

    def live(self, prefix: str = "") -> list[_Session]:
        return [s for s in self.sessions.values() if not s.deleted and s.description.startswith(prefix)]

    # ── transport ────────────────────────────────────────────────────────

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        url = urlsplit(str(request.url))
        assert url.path.startswith(BASE_PATH), url.path
        key = endpoint_key(request.method, url.path)
        self.calls[key] += 1
        params = {k: v[0] for k, v in parse_qs(url.query).items()}
        body = json.loads(request.content) if request.content else None
        parts = url.path[len(BASE_PATH) :].strip("/").split("/")
        session = self.sessions.get(parts[2]) if len(parts) > 2 and parts[1] == "sessions" else None
        fault = self._take_fault(key, request, session) if self._faults else None
        if fault is not None and not fault.after_apply:
            return self._fail(fault, request)
        response = await self._route(request.method, parts, params, body, request.headers)
        if fault is not None:
            return self._fail(fault, request)
        self.statuses[response.status_code] += 1
        return response

    def _fail(self, fault: _Fault, request: httpx.Request) -> httpx.Response:
        if fault.exc is not None:
            raise fault.exc("injected fault", request=request)
        assert fault.status is not None, "a fault needs exc or status"
        self.statuses[fault.status] += 1
        return httpx.Response(fault.status, headers=fault.headers, json={"detail": "injected fault"})

    async def _route(self, method, parts, params, body, headers) -> httpx.Response:
        if parts[0] != SPACE_ID:
            return httpx.Response(404, json={"detail": "space not found"})
        if len(parts) == 1 and method == "GET":
            return httpx.Response(200, json={"memorySpaceId": SPACE_ID, "description": "fake"})
        if parts[1] != "sessions":
            return httpx.Response(404, json={"detail": "not found"})
        rest = parts[2:]
        if not rest:
            if method == "POST":
                return await self._create(body)
            if method == "GET":
                return self._list(params)
        session = self.sessions.get(rest[0])
        if session is None or session.deleted:
            return httpx.Response(404, json={"detail": "Session not found"})
        if len(rest) == 1:
            if method == "GET":
                return httpx.Response(200, json=session.wire())
            if method == "PATCH":
                return await self._patch(session, body, headers)
            if method == "DELETE":
                session.deleted = True
                return httpx.Response(204)
        if rest[1] == "events":
            return self._events(session, method, rest[2:], params, body)
        return httpx.Response(405, json={"detail": "method not allowed"})

    @staticmethod
    async def _run(hooks: list[Callable[[], Any]]) -> None:
        while hooks:
            result = hooks.pop(0)()
            if hasattr(result, "__await__"):
                await result

    async def _create(self, body: dict[str, Any]) -> httpx.Response:
        await self._run(self._before_post)
        dedup = body.get("deduplicationKey")
        if dedup is not None:
            for s in self.sessions.values():
                if s.dedup == dedup and (not s.deleted or self.deleted_keeps_dedup):
                    return httpx.Response(
                        409,
                        json={
                            "detail": "Session with this deduplication key exists",
                            "errorName": "SessionDeduplicationConflict",
                            "existingSessionId": s.id,
                        },
                    )
        if (too_big := _metadata_too_big(body.get("metadata"))) is not None:
            return too_big
        session = _Session(
            id=f"{next(self._ids):024x}",
            dedup=dedup,
            description=body["description"],
            metadata=body.get("metadata") or {},
            participants=body.get("participants") or [],
        )
        self.sessions[session.id] = session
        return httpx.Response(201, json=session.wire())

    def _list(self, params: dict[str, str]) -> httpx.Response:
        offset, limit = int(params.get("offset", 0)), int(params.get("limit", 100))
        if limit > 100:
            return httpx.Response(422, json={"detail": "limit must be <= 100"})
        description = params.get("description", "").lower()
        dedup = params.get("deduplicationKey", "").lower()
        matches = [
            s
            for s in self.sessions.values()
            if not s.deleted
            and description in s.description.lower()
            and (not dedup or dedup in (s.dedup or "").lower())
        ]
        page = matches[offset : offset + limit]
        return httpx.Response(200, json={"items": [s.wire() for s in page], "total": len(matches)})

    async def _patch(self, session: _Session, body: dict[str, Any], headers) -> httpx.Response:
        await self._run(self._before_patch)
        if session.deleted:
            return httpx.Response(404, json={"detail": "Session not found"})
        if headers.get("if-match") is not None and int(headers["if-match"]) != session.version:
            return httpx.Response(409, json={"detail": "Version mismatch"})  # no dedup markers
        if (too_big := _metadata_too_big(body.get("metadata"))) is not None:
            return too_big
        if "metadata" in body:
            session.metadata = json.loads(json.dumps(body["metadata"]))  # replace, never merge
        if "description" in body:
            session.description = body["description"]
        session.version += 1
        return httpx.Response(200, json=session.wire())

    def _events(self, session, method, rest, params, body) -> httpx.Response:
        live = [e for e in session.events if not e["deleted"]]
        for item in body.get("events", [body]) if method in ("POST", "PATCH") else []:
            if (too_big := _extra_too_big(item.get("body"))) is not None:
                return too_big
        if not rest and method == "GET":
            if "lastN" in params:
                return httpx.Response(200, json={"items": [_event_wire(e) for e in live[-int(params["lastN"]) :]]})
            offset, limit = int(params.get("offset", 0)), int(params.get("limit", 100))
            if limit > 100:
                return httpx.Response(422, json={"detail": "limit must be <= 100"})
            return httpx.Response(200, json={"items": [_event_wire(e) for e in live[offset : offset + limit]]})
        if rest == ["batch"] and method == "POST":
            if len(body["events"]) > 200:
                return httpx.Response(422, json={"detail": "too many events"})
            created = [self._new_event(session, e, len(session.events) + i) for i, e in enumerate(body["events"])]
            if any(c is None for c in created):
                return httpx.Response(422, json={"detail": "content too long"})
            session.events += created
            return httpx.Response(201, json={"items": [_event_wire(e) for e in created if e is not None]})
        if not rest and method == "POST":
            event = self._new_event(session, body, len(session.events))
            if event is None:
                return httpx.Response(422, json={"detail": "content too long"})
            session.events.append(event)
            return httpx.Response(201, json=_event_wire(event))
        if rest == ["batch"] and method == "PATCH":
            out = []
            for item in body["events"]:
                event = session.events[item["sequenceId"]]
                if "body" in item:
                    event["body"] = item["body"]
                out.append(_event_wire(event))
            return httpx.Response(200, json={"items": out})
        if len(rest) == 1 and rest[0].isdigit():
            event = session.events[int(rest[0])]
            if method == "DELETE":
                if event["deleted"]:  # assumed, like sessions: a deleted event is gone
                    return httpx.Response(404, json={"detail": "Event not found"})
                event["deleted"] = True
                return httpx.Response(204)
            if method == "PATCH":
                if "body" in body:
                    event["body"] = body["body"]
                return httpx.Response(200, json=_event_wire(event))
        return httpx.Response(405, json={"detail": "method not allowed"})

    @staticmethod
    def _new_event(session: _Session, body: dict[str, Any], sequence_id: int) -> dict[str, Any] | None:
        content = body["body"].get("content", "")
        if not content or len(content) > MAX_CONTENT:
            return None
        emitter = body.get("emitter") or {}
        return {
            "sequenceId": sequence_id,
            "type": body.get("type"),
            "body": body["body"],
            "emitterType": emitter.get("type", "agent"),
            "emitterId": emitter.get("id"),
            "createdAt": _now(),
            "deleted": False,
        }
