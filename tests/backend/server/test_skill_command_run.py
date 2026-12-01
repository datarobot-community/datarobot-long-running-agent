"""A slash command over AG-UI: the pinned skill keeps its id in the snapshot and the saved
history, so the browser can hide it, live and after a reload."""

from __future__ import annotations

import pytest

from backend.loader import PINNED_SKILL_ID_PREFIX
from tests.fakes.gateway import FakeGateway, ok
from tests.fakes.runner_rig import CALLER, Rig, install, run


@pytest.fixture
async def rig(fake, monkeypatch):
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    rig = Rig(gateway, fake)
    yield rig
    await rig.aclose()


async def test_pinned_skill_id_survives_snapshot_and_history(rig):
    rig.gateway.script(ok("Three slots."))
    services = rig.services()
    result = await run(services, "t1", "/meeting-times Tokyo, Paris")
    assert result.finished, result.error
    ids = result.snapshot_ids()
    assert len(ids) == 3 and ids[1].startswith(PINNED_SKILL_ID_PREFIX)
    # The model saw the skill after the user's words.
    assert rig.gateway.user_texts()[0] == "/meeting-times Tokyo, Paris"
    assert rig.gateway.user_texts()[1].startswith('<skill name="meeting-times"')

    # A cold replica replays the same ids from storage.
    history = await rig.services().threads.history(CALLER.scope, "t1")
    stored = [(m["id"], m["role"]) for m in history["messages"]]
    assert stored[0][1] == "user" and stored[0][0] == ids[0]
    assert stored[1][0].startswith(PINNED_SKILL_ID_PREFIX) and stored[1][1] == "user"
