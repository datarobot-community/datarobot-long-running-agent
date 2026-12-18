import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pulumi
import pytest
import stack_outputs as so

FIXTURES = Path(__file__).parent / "fixtures"
# One stack run: OUTPUTS go in, the `.written` fixture is the file it writes.
DOTENV = (FIXTURES / "dotenv").read_text()
DOTENV_WRITTEN = (FIXTURES / "dotenv.written").read_text()

OUTPUTS = {
    "DATAROBOT_USE_CASE_ID": "uc1",
    "MEMORY_SPACE_ID": "ms1",
    "MEM0_ENABLED": True,
    "PORT_N": 3,
    "API_TOKEN": "s3cret",
}


def stack_outputs() -> dict[str, Any]:
    """OUTPUTS with API_TOKEN as a secret, which the file never gets."""
    return {**OUTPUTS, "API_TOKEN": pulumi.Output.secret(OUTPUTS["API_TOKEN"])}


class _Mocks(pulumi.runtime.Mocks):
    def new_resource(self, args: pulumi.runtime.MockResourceArgs) -> tuple[str, dict[str, Any]]:
        return f"{args.name}-id", args.inputs

    def call(self, args: pulumi.runtime.MockCallArgs) -> dict[str, Any]:
        return {}


@pytest.fixture(autouse=True)
def mocks() -> Iterator[None]:
    # Python 3.14 no longer creates a loop on demand, and set_mocks needs one.
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    pulumi.runtime.set_mocks(_Mocks(), preview=False)
    yield
    asyncio.set_event_loop(None)
    loop.close()


def run(write: Any, path: Path, outputs: dict[str, Any]) -> None:
    """Call ``write`` inside a Pulumi runtime and wait for it."""
    pulumi.runtime.test(lambda: write(path, outputs))()


def test_appends_when_missing():
    assert so.set_dotenv("A=1", {"DATAROBOT_USE_CASE_ID": "uc1"}) == "A=1\nDATAROBOT_USE_CASE_ID=uc1\n"
    assert so.set_dotenv("", {"DATAROBOT_USE_CASE_ID": "uc1"}) == "DATAROBOT_USE_CASE_ID=uc1\n"


def test_replaces_in_place_and_drops_later_duplicates():
    text = "A=1\nexport DATAROBOT_USE_CASE_ID = old\nB=2\nDATAROBOT_USE_CASE_ID=older\n# DATAROBOT_USE_CASE_ID=x\n"
    assert so.set_dotenv(text, {"DATAROBOT_USE_CASE_ID": "uc1"}) == (
        "A=1\nexport DATAROBOT_USE_CASE_ID=uc1\nB=2\n# DATAROBOT_USE_CASE_ID=x\n"
    )


def test_leaves_similar_names_alone():
    text = "DATAROBOT_USE_CASE_ID_OLD=x\n"
    assert so.set_dotenv(text, {"DATAROBOT_USE_CASE_ID": "uc1"}) == text + "DATAROBOT_USE_CASE_ID=uc1\n"


def test_write_dotenv(tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text(DOTENV)
    run(so.write_dotenv, dotenv, stack_outputs())
    assert dotenv.read_text() == DOTENV_WRITTEN


def test_write_dotenv_creates_the_file(tmp_path):
    dotenv = tmp_path / ".env"
    run(so.write_dotenv, dotenv, {"MEMORY_SPACE_ID": "space"})
    assert dotenv.read_text() == "MEMORY_SPACE_ID=space\n"


def test_preview_writes_nothing(tmp_path):
    pulumi.runtime.set_mocks(_Mocks(), preview=True)
    dotenv = tmp_path / ".env"
    run(so.write_dotenv, dotenv, {"MEMORY_SPACE_ID": "space"})
    assert not dotenv.exists()


def test_secrets_are_skipped(tmp_path):
    dotenv = tmp_path / ".env"
    run(so.write_dotenv, dotenv, {"API_TOKEN": pulumi.Output.secret("s3cret"), "CRED_ID": "c1"})
    assert dotenv.read_text() == "CRED_ID=c1\n"


def test_names_must_be_env_shaped(tmp_path):
    with pytest.raises(ValueError, match="memory_space_id"):
        so.write_dotenv(tmp_path / ".env", {"memory_space_id": "a"})
    with pytest.raises(ValueError):
        so.write_dotenv(tmp_path / ".env", {"MEMORY_SPACE_ID\n": "a"})


def test_shell_exports_quotes_values():
    outputs = {"MEMORY_SPACE_ID": "ms1", "MEM0_SPACE_ID": "", "ODD": "it's $HOME", "N": 3, "ON": True, "LIST": [1]}
    assert so.shell_exports(outputs) == (
        "export MEM0_SPACE_ID=''\n"
        "export MEMORY_SPACE_ID=ms1\n"
        "export N=3\n"
        "export ODD='it'\"'\"'s $HOME'\n"
        "export ON=true\n"
    )


def test_shell_exports_names_must_be_env_shaped():
    with pytest.raises(ValueError, match="bad;name"):
        so.shell_exports({"bad;name": "x"})


def test_shell_exports_refuses_secrets():
    with pytest.raises(ValueError, match="API_TOKEN"):
        so.shell_exports({"API_TOKEN": so.MASKED_SECRET, "MEMORY_SPACE_ID": "ms1"})
