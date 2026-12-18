"""A test rig that drives ``AgentRunner.run`` against the fake Gateway and Memory Service.

Every ``services()`` call builds a fresh set of services (a cold "replica") on the same
fakes, so tests can check what a replica that never saw a thread replays from storage.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from ag_ui.core import EventType, RunAgentInput

import backend.graph
import backend.server.factory
from backend.platform.identity import Caller
from backend.platform.memory import MemoryContext
from backend.server.factory import Services, build_services
from tests.conftest import fake_settings
from tests.fakes.gateway import FakeGateway
from tests.fakes.memory import FakeMemoryService

CALLER = Caller("u", "user:u")

# Small limits so failure paths finish in about a second.
FAST = {
    "llm_timeout": 1.0,
    "llm_stream_timeout": 1.0,
    "llm_max_retries": 1,
    "llm_ttft_timeout": 0.5,
    "llm_ttft_retries": 1,
    "memory_backoff_base": 0.001,
    "memory_backoff_max": 0.002,
}


@dataclass
class Result:
    events: list[Any]
    elapsed: float
    error: BaseException | None = None

    def types(self) -> list[str]:
        return [e.type.value for e in self.events]

    @property
    def finished(self) -> bool:
        return self.error is None and bool(self.events) and self.events[-1].type == EventType.RUN_FINISHED

    @property
    def failed(self) -> bool:
        return self.error is not None or EventType.RUN_ERROR in [e.type for e in self.events]

    def text(self) -> str:
        return "".join(e.delta for e in self.events if e.type == EventType.TEXT_MESSAGE_CONTENT)

    def count(self, kind: str) -> int:
        return self.types().count(kind)

    def interrupts(self) -> list[Any]:
        outcome = getattr(self.events[-1], "outcome", None)
        return list(getattr(outcome, "interrupts", None) or [])

    def snapshot_ids(self) -> list[str]:
        snaps = [e for e in self.events if e.type == EventType.MESSAGES_SNAPSHOT]
        return [m.id for m in snaps[-1].messages] if snaps else []


@dataclass
class Rig:
    gateway: FakeGateway
    fake: FakeMemoryService
    overrides: dict[str, Any] = field(default_factory=dict)
    built: list[Services] = field(default_factory=list)

    def services(self, plugins: tuple[object, ...] = (), **values: Any) -> Services:
        """``values``: settings and plugin sections (``tests.conftest.fake_settings``)."""
        services = build_services(fake_settings(plugins, **{**FAST, **self.overrides, **values}), plugins)
        self.built.append(services)
        return services

    async def aclose(self) -> None:
        for services in self.built:
            await services.memory.aclose()


def hold_calls(monkeypatch, obj: Any, name: str) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold each call of ``obj.name`` until ``release`` is set; ``held`` is set once one waits."""
    call, held, release = getattr(obj, name), asyncio.Event(), asyncio.Event()

    async def held_call(*args, **kwargs):
        held.set()
        await release.wait()
        return await call(*args, **kwargs)

    monkeypatch.setattr(obj, name, held_call)
    return held, release


def install(monkeypatch, gateway: FakeGateway, fake: FakeMemoryService) -> None:
    monkeypatch.setattr(backend.graph, "gateway_http_client", gateway.client)
    monkeypatch.setattr(backend.server.factory, "MemoryContext", lambda s: MemoryContext(s, transport=fake.transport))


async def run(
    services: Services,
    thread_id: str,
    text: str | None = None,
    *,
    resume: list[dict[str, Any]] | None = None,
    caller: Caller = CALLER,
    messages: list[dict[str, Any]] | None = None,
) -> Result:
    """One run; ``messages`` (AG-UI dicts) replaces the single user message built from ``text``."""
    if messages is None:
        messages = [{"id": uuid.uuid4().hex, "role": "user", "content": text}] if text else []
    body: dict[str, Any] = {
        "threadId": thread_id,
        "runId": str(uuid.uuid4()),
        "messages": messages,
        "tools": [],
        "context": [],
        "state": {},
        "forwardedProps": {},
    }
    if resume is not None:
        body["resume"] = resume
    events: list[Any] = []
    started = time.monotonic()
    try:
        async for event in services.runner.run(caller, RunAgentInput.model_validate(body)):
            events.append(event)
    except Exception as exc:  # noqa: BLE001 - a raised run error is a result too
        return Result(events, time.monotonic() - started, exc)
    return Result(events, time.monotonic() - started)
