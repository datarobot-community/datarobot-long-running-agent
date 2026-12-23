"""The shared Memory Service ORM helpers in ``backend.platform.memory``, against stubs."""

from __future__ import annotations

import pytest
from datarobot.application_utils.persistence import DRMemoryNotFoundError, DRMemoryVersionConflictError

from backend.platform.memory import MemoryContext, cas_patch, create_or_adopt, find
from tests.conftest import ENDPOINT, fake_settings


def conflict() -> DRMemoryVersionConflictError:
    return DRMemoryVersionConflictError("stale", status_code=409)


class StubSession:
    def __init__(self, data: dict, *, conflicts: int = 0, id: str = "s1") -> None:
        self.id = id
        self.data = data
        self.conflicts = conflicts
        self.patches: list[dict] = []

    async def patch(self, **fields) -> None:
        self.patches.append(fields)
        if self.conflicts:
            self.conflicts -= 1
            raise conflict()
        self.data = {**self.data, **fields}


class StubModel:
    """Stands in for a DRSession subclass's classmethods."""

    found: object | None = None
    stored_nonce: str | None = None
    calls: list[dict] = []

    @classmethod
    async def get(cls, space, **dedup):
        cls.calls.append(dedup)
        if cls.found is None:
            raise DRMemoryNotFoundError("nope", status_code=404)
        return cls.found

    @classmethod
    async def post(cls, space, *, nonce, **fields):
        session = StubSession(fields)
        session.nonce = cls.stored_nonce or nonce
        return session


async def test_find_returns_none_when_missing():
    StubModel.found, StubModel.calls = None, []
    assert await find(StubModel, object(), key="k") is None
    assert StubModel.calls == [{"key": "k"}]


async def test_find_returns_the_session():
    StubModel.found = sentinel = object()
    assert await find(StubModel, object(), key="k") is sentinel


async def test_create_or_adopt_reports_created():
    StubModel.stored_nonce = None
    session, created = await create_or_adopt(StubModel, object(), key="k")
    assert created is True and session.data == {"key": "k", "layout_version": 1}


async def test_create_or_adopt_reports_adopted():
    StubModel.stored_nonce = "someone-elses-nonce"
    _, created = await create_or_adopt(StubModel, object(), key="k")
    assert created is False


async def test_cas_patch_with_fields_retries_on_a_fresh_session():
    stale = StubSession({"title": "a"}, conflicts=1)
    fresh = StubSession({"title": "b", "other": 1}, id="s1")
    refetches = []

    async def refetch():
        refetches.append(1)
        return fresh

    result = await cas_patch(stale, refetch, {"title": "c"})
    assert result is fresh
    assert len(refetches) == 1
    assert fresh.data == {"title": "c", "other": 1}


async def test_cas_patch_reruns_the_update_function_against_the_fresh_read():
    stale = StubSession({"n": 1}, conflicts=1)
    fresh = StubSession({"n": 5})
    seen = []

    def bump(session):
        seen.append(session.data["n"])
        return {"n": session.data["n"] + 1}

    async def refetch():
        return fresh

    result = await cas_patch(stale, refetch, bump)
    assert seen == [1, 5]  # evaluated on the first attempt too, then on the re-read
    assert result is fresh and fresh.data == {"n": 6}
    assert stale.patches == [{"n": 2}]


async def test_cas_patch_gives_up_after_three_conflicts():
    session = StubSession({}, conflicts=99)

    async def refetch():
        return session

    with pytest.raises(DRMemoryVersionConflictError):
        await cas_patch(session, refetch, {"x": 1})
    assert len(session.patches) == 3


async def test_cas_patch_raises_not_found_when_the_session_disappears():
    session = StubSession({}, conflicts=1)

    async def refetch():
        return None

    with pytest.raises(DRMemoryNotFoundError):
        await cas_patch(session, refetch, {"x": 1})


async def test_a_missing_space_id_fails_and_creates_nothing(fake):
    memory = MemoryContext(fake_settings(memory_space_id=None), transport=fake.transport)
    with pytest.raises(RuntimeError, match="MEMORY_SPACE_ID is not set"):
        await memory.space()
    assert not fake.calls


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, ENDPOINT),
        ({"DR_WORKLOAD_EXTERNAL_URL_HOST": "enclave.test"}, ENDPOINT),  # no prefix: not an Enclave route
        (
            {"DR_WORKLOAD_EXTERNAL_URL_HOST": "enclave.test", "DR_WORKLOAD_EXTERNAL_URL_PREFIX": "/workloads/w1/"},
            "https://enclave.test/api/v2",
        ),
    ],
)
def test_enclave_endpoint(monkeypatch, env, expected):
    for name in ("DR_WORKLOAD_EXTERNAL_URL_HOST", "DR_WORKLOAD_EXTERNAL_URL_PREFIX"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert fake_settings().enclave_endpoint == expected
