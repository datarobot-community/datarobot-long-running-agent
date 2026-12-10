"""Plugin filesystem routes end to end: AgentRunner.run with the fake Gateway and Memory
Service, a plugin mounting a read-only ``/data/`` route, and the general-purpose subagent."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.extensions import hookimpl
from backend.loader import ReadOnlyFilesystemBackend
from tests.backend.test_plugin_host import PLUGIN_ENV
from tests.fakes.gateway import FakeGateway, ok, tool_call
from tests.fakes.runner_rig import Rig, install, run


class DataPlugin:
    def __init__(self, root: Path, prefix: str = "/data/", name: str = "data") -> None:
        self.root, self.prefix, self.name = root, prefix, name

    @hookimpl
    def agent_backend_routes(self, context):
        return {self.prefix: ReadOnlyFilesystemBackend(root_dir=self.root, virtual_mode=True)}


@pytest.fixture
async def rig(fake, monkeypatch):
    for name in PLUGIN_ENV:
        monkeypatch.delenv(name, raising=False)
    gateway = FakeGateway()
    install(monkeypatch, gateway, fake)
    rig = Rig(gateway, fake, {"agent_profile": "bare"})
    yield rig
    await rig.aclose()


@pytest.fixture
def data(tmp_path: Path) -> Path:
    (tmp_path / "notes.md").write_text("a needle in a haystack\n")
    return tmp_path


def tool_results(request: dict) -> dict[str, str]:
    return {m["tool_call_id"]: m["content"] for m in request["messages"] if m["role"] == "tool"}


async def test_run_reads_and_refuses_writes(rig, data):
    services = rig.services((DataPlugin(data),))
    rig.gateway.script(
        tool_call("ls", {"path": "/data/"}, "c_ls"),
        tool_call("read_file", {"file_path": "/data/notes.md"}, "c_read"),
        tool_call("grep", {"pattern": "needle", "path": "/data/"}, "c_grep"),
        tool_call("write_file", {"file_path": "/data/x.md", "content": "x"}, "c_write"),
        tool_call("task", {"description": "read the notes", "subagent_type": "general-purpose"}, "c_task"),
        # The general-purpose subagent:
        tool_call("read_file", {"file_path": "/data/notes.md"}, "s_read"),
        tool_call("write_file", {"file_path": "/data/x.md", "content": "x"}, "s_write"),
        ok("The notes mention a needle."),
        # The main agent again:
        ok("Done."),
    )
    result = await run(services, "t1", "look at the data")
    assert result.finished and not result.failed
    main = tool_results(rig.gateway.requests[-1])
    assert "/data/notes.md" in main["c_ls"] and "needle" in main["c_read"] and "/data/notes.md" in main["c_grep"]
    assert "permission denied" in main["c_write"].lower()
    assert "needle" in main["c_task"]
    sub = tool_results(rig.gateway.requests[-2])
    assert "needle" in sub["s_read"]
    assert "permission denied" in sub["s_write"].lower()  # the general-purpose subagent inherits the rules
    assert sorted(p.name for p in data.iterdir()) == ["notes.md"]
    assert (data / "notes.md").read_text() == "a needle in a haystack\n"


def test_run_overlapping_routes_raises(rig, data):
    with pytest.raises(ValueError, match="overlaps '/data/'"):
        rig.services((DataPlugin(data), DataPlugin(data, "/data/sub/", "sub")))
    with pytest.raises(ValueError, match="Backend route '/data/' is registered by two plugins"):
        rig.services((DataPlugin(data), DataPlugin(data, name="again")))


async def test_a_run_takes_more_than_25_graph_steps(rig, data):
    services = rig.services((DataPlugin(data),))
    calls = [tool_call("ls", {"path": "/data/"}, f"c{i}") for i in range(15)]
    rig.gateway.script(*calls, ok("Done."))
    result = await run(services, "t1", "list the data 15 times")
    assert result.finished and not result.failed, result.events[-1]
