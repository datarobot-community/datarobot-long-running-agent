"""The stub MCP server (tests/plugins/mcp/mock_server.py) on a real port, for the MCP plugin tests."""

from __future__ import annotations

import socket
import threading
import time

import pytest
import uvicorn

import tests.plugins.mcp.mock_server as stub

SECRET = "test-secret-0123456789abcdef-0123456789"  # gitleaks:allow


class StubServer:
    def __init__(self) -> None:
        self.recorder = stub.recorder
        config = uvicorn.Config(stub.app, host="127.0.0.1", port=0, log_level="warning", lifespan="on")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self) -> StubServer:
        self.thread.start()
        deadline = time.monotonic() + 10
        while not (self.server.started and self.server.servers):
            if time.monotonic() > deadline:
                raise RuntimeError("stub MCP server did not start")
            time.sleep(0.02)
        self.port = self.server.servers[0].sockets[0].getsockname()[1]
        return self

    def stop(self) -> None:
        self.server.should_exit = True
        self.server.force_exit = True  # don't wait for a sleeping ds-slow request
        self.thread.join(5)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    @property
    def requests(self) -> list[dict]:
        return self.recorder.requests

    def calls(self, tool: str | None = None) -> list[dict]:
        return [r for r in self.requests if r["method"] == "tools/call" and (tool is None or r["tool"] == tool)]


def closed_port_url() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}/mcp"


@pytest.fixture(scope="session")
def stub_server_session():
    stub.recorder.secret = SECRET
    server = StubServer().start()
    yield server
    server.stop()


@pytest.fixture
def stub_server(stub_server_session):
    stub_server_session.recorder.reset()
    stub_server_session.recorder.secret = SECRET
    yield stub_server_session
    stub_server_session.recorder.reset()
