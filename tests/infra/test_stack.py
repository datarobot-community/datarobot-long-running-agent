import subprocess
from pathlib import Path

import pytest
import stack

MANIFEST = "# a comment\nname: my-agent\nartifact:\n  name: my-agent\n"
NAMED = MANIFEST.replace("my-agent", '"sales"')


class Pulumi:
    """Stands in for the CLI: ``stacks`` exist, and ``calls`` are the commands run."""

    def __init__(self) -> None:
        self.stacks: set[str] = set()
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, *args: str) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        _, command, name, *flags = args
        if command == "rm":
            self.stacks.remove(name)
            return subprocess.CompletedProcess(args, 0, stdout="")
        failed = name in self.stacks if command == "init" else name not in self.stacks and "--create" not in flags
        if not failed:
            self.stacks.add(name)
        return subprocess.CompletedProcess(args, int(failed), stdout="")


@pytest.fixture
def pulumi(monkeypatch) -> Pulumi:
    fake = Pulumi()
    monkeypatch.setattr(stack, "pulumi", fake)
    return fake


@pytest.fixture
def manifest(tmp_path, monkeypatch) -> Path:
    for variable in ("AGENT_NAME", *stack.VARIABLES.values()):
        monkeypatch.delenv(variable, raising=False)
    path = tmp_path / ".datarobot.yaml"
    path.write_text(MANIFEST)
    monkeypatch.setattr(stack, "MANIFEST", path)
    return path


def test_start_names_the_agent_and_creates_its_stacks(manifest, pulumi, monkeypatch):
    monkeypatch.setenv("AGENT_NAME", "sales")
    stack.start()
    assert manifest.read_text() == NAMED
    assert pulumi.stacks == {"sales-dev", "sales-prod"}
    stack.start()
    assert len(pulumi.calls) == 2
    assert (stack.select("dev"), stack.select("prod")) == ("sales-dev", "sales-prod")


@pytest.mark.parametrize("taken", ["sales-dev", "sales-prod"])
def test_start_refuses_a_name_another_agent_has(manifest, pulumi, monkeypatch, taken):
    monkeypatch.setenv("AGENT_NAME", "sales")
    pulumi.stacks = {taken}
    with pytest.raises(SystemExit, match="change AGENT_NAME"):
        stack.start()
    assert manifest.read_text() == MANIFEST
    assert pulumi.stacks == {taken}


def test_an_empty_deployed_stack_has_no_exports(manifest, monkeypatch):
    manifest.write_text(NAMED)
    monkeypatch.setattr(stack, "pulumi", lambda *args: subprocess.CompletedProcess(args, 0, stdout="{}"))
    with pytest.raises(SystemExit, match="task deploy"):
        stack.exports()


def test_start_keeps_line_endings(manifest, pulumi, monkeypatch):
    monkeypatch.setenv("AGENT_NAME", "sales")
    manifest.write_bytes(MANIFEST.replace("\n", "\r\n").encode())
    stack.start()
    assert manifest.read_bytes() == NAMED.replace("\n", "\r\n").encode()


@pytest.mark.parametrize(
    "text, name", [(MANIFEST, ""), (NAMED, "sales"), (NAMED, ""), (MANIFEST + "workloadId: abc\n", "sales")]
)
def test_start_leaves_a_named_or_deployed_agent_alone(manifest, pulumi, monkeypatch, text, name):
    monkeypatch.setenv("AGENT_NAME", name)
    manifest.write_text(text)
    stack.start()
    assert manifest.read_text() == text
    assert not pulumi.calls


def test_start_stops_on_a_name_other_than_the_committed_one(manifest, pulumi, monkeypatch):
    monkeypatch.setenv("AGENT_NAME", "support")
    manifest.write_text(NAMED)
    with pytest.raises(SystemExit, match="AGENT_NAME=sales"):
        stack.start()
    assert not pulumi.calls


@pytest.mark.parametrize("text, name", [(NAMED, "sales"), (MANIFEST, "''")])
def test_a_deploy_sends_the_committed_name(manifest, monkeypatch, text, name):
    monkeypatch.setenv("AGENT_NAME", "from-env")
    monkeypatch.setenv("INFRA_STACK", "prod")
    manifest.write_text(text)
    monkeypatch.setattr(stack, "pulumi", lambda *args: subprocess.CompletedProcess(args, 0, stdout='{"A": "1"}'))
    assert stack.exports() == f"export A=1\nexport AGENT_NAME={name}\n"


def test_an_unnamed_agent_has_no_stacks(manifest, pulumi):
    with pytest.raises(SystemExit, match="no name yet"):
        stack.select("dev")
    assert not pulumi.calls


def test_a_deployed_agent_never_gets_a_new_stack(manifest, pulumi):
    manifest.write_text(NAMED + "workloadId: abc\n")
    with pytest.raises(SystemExit, match="INFRA_STACK"):
        stack.up("prod")
    assert not pulumi.stacks
    assert stack.up("dev") == "sales-dev"
    pulumi.stacks.add("sales-prod")
    assert stack.up("prod") == "sales-prod"


def test_down_goes_on_when_the_stack_is_gone(manifest, pulumi):
    manifest.write_text(NAMED + "workloadId: abc\n")
    assert stack.select("prod") == "sales-prod"


def test_the_users_stack_name_wins(manifest, pulumi, monkeypatch):
    monkeypatch.setenv("INFRA_STACK", "prod")
    manifest.write_text(NAMED)
    assert stack.select("prod") == "prod"


@pytest.mark.parametrize("name, expected", [("Sales / EU agent", "Sales-EU-agent-dev"), ("Café 2", "Caf-2-dev")])
def test_stack_names_hold_only_what_pulumi_allows(manifest, pulumi, monkeypatch, name, expected):
    monkeypatch.setenv("AGENT_NAME", name)
    stack.start()
    assert expected in pulumi.stacks
    assert stack.select("dev") == expected


def test_a_name_without_latin_letters_or_digits_is_refused(manifest, pulumi, monkeypatch):
    monkeypatch.setenv("AGENT_NAME", "Продажі")
    with pytest.raises(SystemExit, match="Latin"):
        stack.start()
    assert manifest.read_text() == MANIFEST


@pytest.mark.parametrize(
    "line, name",
    [
        ("sales", "sales"),
        ("sales # EU team", "sales"),
        ('"sales" # EU team', "sales"),
        ('"sales" # the "EU" team', "sales"),
        ("'sales'\r", "sales"),
        ('"Agent #1"', "Agent #1"),
        (r'"The \"best\" agent"', 'The "best" agent'),
        ("a#b", "a#b"),
        ("", ""),
    ],
)
def test_the_name_ends_where_a_comment_starts(line, name):
    assert stack.agent_name(f"# a comment\nname: {line}\nartifact:\n") == name


def test_start_replaces_a_placeholder_with_a_comment():
    assert stack.set_name("name: my-agent # rename me\n", "sales") == 'name: "sales" # rename me\n'


def test_start_replaces_a_quoted_placeholder():
    assert stack.set_name(MANIFEST.replace("my-agent", '"my-agent"'), "sales") == NAMED
