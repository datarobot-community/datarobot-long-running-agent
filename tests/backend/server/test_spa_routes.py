"""The SPA catch-all and the backend's root-level routes: a path under a backend segment that no
route answers (a GET to a POST-only route, the agent card with A2A off) is a JSON 404, not
``index.html``; other paths still get the app."""

from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient

from backend.server.factory import create_app
from plugins.oauth import OAuthPlugin
from tests.conftest import fake_settings


@pytest.fixture
def client(monkeypatch, tmp_path):
    (tmp_path / "index.html").write_text("<html><head></head><body></body></html>")
    (tmp_path / "healthcheck.svg").write_text("<svg/>")
    return TestClient(create_app(fake_settings(static_dir=str(tmp_path))))


@pytest.mark.parametrize(
    "path",
    [
        "/generate/stream",
        "/chat/completions",
        "/a2a",
        "/a2a/",
        "/a2a/.well-known/agent-card.json",
        "/.well-known/agent-card.json",
        "/health/x",
        "/api/nope",
    ],
)
def test_backend_paths_are_never_the_spa(client, path):
    response = client.get(path)
    assert response.status_code in (404, 405)
    assert response.headers["content-type"].startswith("application/json")


def test_health_and_spa(client):
    assert client.get("/health").json() == {"status": "ok"}
    for path in ("/", "/threads/abc"):
        response = client.get(path)
        assert response.status_code == 200 and "__APP_CONFIG__" in response.text
    assert client.get("/healthcheck.svg").text == "<svg/>"  # a segment match, not a prefix one


def test_api_config_is_the_pages_config(tmp_path):
    (tmp_path / "index.html").write_text("<html><head></head><body></body></html>")
    plugin = OAuthPlugin()
    settings = fake_settings(
        [plugin], static_dir=str(tmp_path), agent_name="Sales", oauth={"providers": {"github": {"id": "p"}}}
    )
    client = TestClient(create_app(settings, [plugin]))
    match = re.search(r"window.__APP_CONFIG__=(\{.*?\})</script>", client.get("/").text)
    assert match
    page = json.loads(match.group(1))
    assert "oauth" in page["plugins"]
    assert page.pop("basePath") == ""
    assert page["name"] == "Sales"
    assert client.get("/api/config").json() == page
