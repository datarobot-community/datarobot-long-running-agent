"""The mem0 plugin's client mechanics: the stock AsyncMemoryClient over an httpx MockTransport
(no network), space resolution, and mem0's import side effects."""

from __future__ import annotations

import json
import logging
import os

import httpx
import pytest
import requests

from plugins.mem0 import client
from plugins.mem0.scheduler import describe_error
from tests.fakes.mem0 import SpaceRoutes
from tests.fakes.memory import ENDPOINT

TOKEN = "dr-tok-SECRET-123"  # gitleaks:allow
SPACE = "8a2f6b9b-2e6a-4626-94bd-443ca7f4d313"


class Mem0Routes:
    """``/memory/{space}/v3/memories/{add,search}/`` and ``/v1/ping/``; ``status`` forces a reply."""

    def __init__(self, status: int | None = None) -> None:
        self.requests: list[httpx.Request] = []
        self.status = status

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status:
            return httpx.Response(self.status, json={"detail": "upstream unavailable"})
        path = request.url.path
        if path.endswith("/v3/memories/search/"):
            return httpx.Response(
                200, json={"results": [{"id": "m1", "memory": "Favorite color is teal", "score": 0.9}]}
            )
        if path.endswith("/v3/memories/add/"):
            return httpx.Response(
                200, json={"results": [{"id": "m1", "memory": "Favorite color is teal", "event": "ADD"}]}
            )
        return httpx.Response(404)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)


async def gateway_over(routes: Mem0Routes, search: Mem0Routes | None = None) -> client.Mem0Gateway:
    mem0 = await client.build_client(
        ENDPOINT,
        TOKEN,
        SPACE,
        search_transport=(search or routes).transport(),
        other_transport=routes.transport(),
        validate=False,
    )
    return client.Mem0Gateway(mem0)


async def test_search_posts_the_identity_filters_to_the_space_route():
    routes = Mem0Routes()
    gateway = await gateway_over(routes)
    hits = await gateway.search("what is my favorite color?", user_id="user:a", agent_id="app", top_k=3)
    await gateway.aclose()
    assert hits == [{"id": "m1", "memory": "Favorite color is teal", "score": 0.9}]
    (request,) = routes.requests
    assert request.method == "POST"
    assert request.url.path == f"/api/v2/memory/{SPACE}/v3/memories/search/"
    body = json.loads(request.content)
    assert body["filters"] == {"user_id": "user:a", "agent_id": "app"} and body["top_k"] == 3
    assert "user_id" not in body and "agent_id" not in body  # only inside filters
    assert request.headers["authorization"] == f"Token {TOKEN}"


async def test_search_sends_threshold_and_rerank_only_when_set():
    routes = Mem0Routes()
    gateway = await gateway_over(routes)
    await gateway.search("color", user_id="user:a", agent_id="app", top_k=1)
    await gateway.search("color", user_id="user:a", agent_id="app", top_k=1, threshold=0.5, rerank=True)
    await gateway.aclose()
    bodies = [json.loads(r.content) for r in routes.requests]
    assert [(b.get("threshold"), b.get("rerank")) for b in bodies] == [(None, None), (0.5, True)]


async def test_add_posts_messages_with_user_and_agent():
    routes = Mem0Routes()
    gateway = await gateway_over(routes)
    turn = [{"role": "user", "content": "My favorite color is teal"}, {"role": "assistant", "content": "Noted."}]
    await gateway.add(turn, user_id="user:a", agent_id="app")
    await gateway.aclose()
    (request,) = routes.requests
    assert request.url.path == f"/api/v2/memory/{SPACE}/v3/memories/add/"
    body = json.loads(request.content)
    assert body["messages"] == turn and body["user_id"] == "user:a" and body["agent_id"] == "app"


async def test_search_and_add_use_separate_transports():
    other, search = Mem0Routes(), Mem0Routes()
    gateway = await gateway_over(other, search)
    await gateway.search("color", user_id="user:a", agent_id="app", top_k=1)
    await gateway.add([{"role": "user", "content": "x"}], user_id="user:a", agent_id="app")
    await gateway.aclose()
    assert [r.url.path.rsplit("/", 2)[-2] for r in search.requests] == ["search"]
    assert [r.url.path.rsplit("/", 2)[-2] for r in other.requests] == ["add"]


async def test_server_error_raises_a_mem0_error_described_without_the_token(caplog):
    routes = Mem0Routes(status=503)
    gateway = await gateway_over(routes)
    with pytest.raises(Exception) as caught:
        await gateway.search("color", user_id="user:a", agent_id="app", top_k=1)
    await gateway.aclose()
    assert type(caught.value).__module__.startswith("mem0")
    described = describe_error(caught.value)
    assert "503" in described and TOKEN not in described
    assert TOKEN not in caplog.text


async def test_constructor_ping_runs_off_the_event_loop(monkeypatch):
    """validate=True keeps the stock constructor, whose ping is a blocking requests.get."""
    import threading

    from mem0 import AsyncMemoryClient

    seen = {}

    def ping(self):
        seen["thread"] = threading.current_thread()
        seen["host"] = self.host
        self.org_id = self.project_id = "default"

    monkeypatch.setattr(AsyncMemoryClient, "_validate_api_key", ping)
    mem0 = await client.build_client(
        ENDPOINT, TOKEN, SPACE, search_transport=Mem0Routes().transport(), other_transport=Mem0Routes().transport()
    )
    await mem0.async_client.aclose()
    assert seen["thread"] is not threading.main_thread()
    assert seen["host"] == f"{ENDPOINT}/memory/{SPACE}"


class Closable(httpx.MockTransport):
    closed = False

    async def aclose(self) -> None:
        self.closed = True


async def no_wait(delay: float) -> None:
    pass


@pytest.mark.parametrize(
    "error", [requests.ConnectionError("refused"), requests.exceptions.SSLError("certificate verify failed")]
)
async def test_the_ping_retries_a_transient_failure_on_one_client_closed_only_once_it_fails(monkeypatch, error):
    pings: list[str] = []

    def answer(url: str, **kwargs) -> requests.Response:
        pings.append(url)
        if len(pings) == 1:
            raise error
        response = requests.Response()
        response.status_code, response._content = 200, b'{"org_id": "default", "project_id": "default"}'
        return response

    monkeypatch.setattr(requests, "get", answer)
    transport, fatal = Closable(Mem0Routes().handle), isinstance(error, requests.exceptions.SSLError)
    build = client.build_client(
        ENDPOINT, TOKEN, SPACE, search_transport=transport, other_transport=transport, sleep=no_wait
    )
    if fatal:
        with pytest.raises(type(error)):
            await build
    else:
        await build
    assert (len(pings), transport.closed) == ((1, True) if fatal else (2, False))


async def test_resolve_space_creates_with_the_extraction_model():
    routes = SpaceRoutes()
    space_id, model = await client.resolve_space(
        routes.client(), space_id=None, key="app-mem0", llm_model="anthropic/claude-haiku-4-5-20251001", description="d"
    )
    ((method, path, body),) = routes.requests
    assert (method, path) == ("POST", "new")
    assert body == {
        "deduplicationKey": "app-mem0",
        "llmModelName": "anthropic/claude-haiku-4-5-20251001",
        "description": "d",
    }
    assert space_id in routes.spaces and model == "anthropic/claude-haiku-4-5-20251001"
    # Again: adopted by key (409), not created twice.
    again, _ = await client.resolve_space(
        routes.client(), space_id=None, key="app-mem0", llm_model="other", description="d"
    )
    assert again == space_id
    assert [r[:2] for r in routes.requests[1:]] == [("POST", "new"), ("GET", space_id)]


async def test_resolve_space_pinned_id_is_one_get():
    routes = SpaceRoutes({"pinned": {"memorySpaceId": "pinned", "llmModelName": "m"}})
    assert await client.resolve_space(routes.client(), space_id="pinned", key="k", llm_model="x", description="d") == (
        "pinned",
        "m",
    )
    assert [r[:2] for r in routes.requests] == [("GET", "pinned")]


def test_space_key_fits_the_dedup_limit():
    assert client.space_key("short-mem0") == "short-mem0"
    long = "x" * 80 + "-mem0"
    shortened = client.space_key(long)
    assert len(shortened) == client.MAX_KEY_CHARS and shortened == client.space_key(long)
    assert shortened != client.space_key("y" * 80 + "-mem0")


def test_importing_the_client_turns_mem0_telemetry_off_and_keeps_out_of_home():
    import mem0.memory.setup
    import mem0.memory.telemetry

    assert os.environ["MEM0_TELEMETRY"] == "false"
    assert mem0.memory.telemetry.MEM0_TELEMETRY is False
    assert mem0.memory.telemetry.client_telemetry.posthog is None
    assert not mem0.memory.setup.mem0_dir.startswith(os.path.expanduser("~/.mem0"))


def test_describe_error_names_type_and_status_only():
    request = httpx.Request("POST", "http://x/", headers={"Authorization": f"Token {TOKEN}"})
    error = httpx.HTTPStatusError("boom " + TOKEN, request=request, response=httpx.Response(502, request=request))
    assert describe_error(error) == "HTTPStatusError (HTTP 502)"
    assert describe_error(ValueError(TOKEN)) == "ValueError"
    logging.getLogger("x").warning("%s", describe_error(error))


async def test_recall_gets_a_connection_while_extraction_saturates_its_pool():
    """Real sockets: 30 slow adds (more than either pool) hold every extraction connection, and
    a search still gets one at once. With one shared pool (the old layout) it starves."""
    import asyncio

    release = asyncio.Event()

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while head := await reader.readuntil(b"\r\n\r\n"):
                line, *headers = head.decode().split("\r\n")
                length = next((int(h.split(":")[1]) for h in headers if h.lower().startswith("content-length")), 0)
                await reader.readexactly(length)
                if "/memories/search" not in line:
                    await release.wait()
                body = b'{"results": []}'
                writer.write(
                    b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: %d\r\n\r\n%s"
                    % (len(body), body)
                )
                await writer.drain()
        except asyncio.IncompleteReadError, ConnectionError:
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    base = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/memory/s"

    async def search_under_load(transport: httpx.AsyncBaseTransport) -> bool:
        http = httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(5, pool=0.5))
        adds = [asyncio.create_task(http.post(f"{base}/v1/memories/", json={})) for _ in range(30)]
        await asyncio.sleep(0.2)  # every extraction connection is now busy
        try:
            await http.post(f"{base}/v1/memories/search/", json={"query": "q"})
            return True
        except httpx.PoolTimeout:
            return False
        finally:
            release.set()
            await asyncio.gather(*adds, return_exceptions=True)
            release.clear()
            await http.aclose()

    try:
        search_pool, other_pool = client.pools()
        assert await search_under_load(client.SplitTransport(search_pool, other_pool))
        shared = httpx.AsyncHTTPTransport(limits=httpx.Limits(max_connections=20, max_keepalive_connections=10))
        assert not await search_under_load(client.SplitTransport(shared, shared))
    finally:
        server.close()
        await server.wait_closed()
