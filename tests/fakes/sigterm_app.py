"""The app over the fake gateway and Memory Service, for a real server process:
``uvicorn tests.fakes.sigterm_app:app``. Every model call stalls mid-answer, so a run stays
live until something stops it. After shutdown it prints each thread's run status, for the test that
signals the process (``tests/backend/server/test_shutdown.py``).
"""

from __future__ import annotations

import json
from typing import Any

import backend.graph
import backend.server.factory
from backend.platform.memory import MemoryContext
from backend.server.factory import create_app
from tests.conftest import fake_settings
from tests.fakes.gateway import FakeGateway, stall_mid_stream
from tests.fakes.memory import FakeMemoryService


def build_app() -> Any:
    gateway, fake = FakeGateway(default=stall_mid_stream("Partial")), FakeMemoryService()
    # What tests.fakes.runner_rig.install does with monkeypatch; this process has none.
    setattr(backend.graph, "gateway_http_client", gateway.client)  # noqa: B010
    setattr(  # noqa: B010
        backend.server.factory, "MemoryContext", lambda s: MemoryContext(s, transport=fake.transport)
    )
    inner = create_app(fake_settings(static_dir="/nonexistent"), [])

    async def app(scope: Any, receive: Any, send: Any) -> None:
        async def report(message: Any) -> None:
            if message["type"] == "lifespan.shutdown.complete":
                statuses = [s.wire()["metadata"].get("status") for s in fake.live("//da-thread/")]
                print("RUN_STATUSES " + json.dumps(statuses), flush=True)
            await send(message)

        await inner(scope, receive, report if scope["type"] == "lifespan" else send)

    return app


def __getattr__(name: str) -> Any:
    # uvicorn's getattr(module, "app"): built on first use, so importing this builds nothing.
    if name == "app":
        globals()["app"] = build_app()
        return globals()["app"]
    raise AttributeError(name)
