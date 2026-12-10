"""``window.__APP_CONFIG__`` in the served SPA: the slash-command list."""

from __future__ import annotations

import json
import re

import httpx
import pytest

from backend.server.factory import create_app
from tests.conftest import fake_settings
from tests.fakes.gateway import FakeGateway
from tests.fakes.runner_rig import FAST, install


@pytest.fixture
async def serve(fake, monkeypatch, tmp_path):
    install(monkeypatch, FakeGateway(), fake)
    (tmp_path / "index.html").write_text("<html><head></head><body></body></html>")
    apps = []

    async def config(sections: dict | None = None, **settings) -> dict:
        app = create_app(fake_settings(**FAST, static_dir=str(tmp_path), **settings, **(sections or {})))
        apps.append(app)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t.test") as client:
            html = (await client.get("/")).text
        match = re.search(r"window.__APP_CONFIG__=(\{.*?\})</script>", html)
        assert match, html
        return json.loads(match.group(1))

    yield config
    for app in apps:
        await app.state.services.memory.aclose()


async def test_commands_list_the_profiles_skills(serve):
    config = await serve()
    assert config["commands"]["builtins"] == "all"
    assert {
        "name": "meeting-times",
        "description": "Use when the user asks to find a meeting time that works across several time zones.",
        "argumentHint": "<people or cities>",
    } in config["commands"]["skills"]


async def test_slash_builtins_reaches_the_browser(serve):
    assert (await serve({"slash_builtins": ["new", "help"]}))["commands"]["builtins"] == ["new", "help"]
    assert (await serve({"slash_builtins": "none"}))["commands"]["builtins"] == "none"
