from __future__ import annotations

import pytest

from tests.fakes.gateway import FakeGateway
from tests.fakes.runner_rig import Rig, install
from tests.plugins.test_plugin_store import PLUGIN_ENV


@pytest.fixture
async def rig(fake, monkeypatch):
    for name in PLUGIN_ENV:
        monkeypatch.delenv(name, raising=False)
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    rig = Rig(gateway, fake, {"agent_profile": "default"})
    yield rig
    await rig.aclose()
