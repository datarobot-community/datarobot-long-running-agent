"""Tests for outputs_to_dotenv.py (stdlib + pytest; `task test:infra`)."""

import json

import outputs_to_dotenv as mod


def test_appends_when_missing():
    assert mod.set_dotenv("A=1", {"DATAROBOT_USE_CASE_ID": "uc1"}) == "A=1\nDATAROBOT_USE_CASE_ID=uc1\n"
    assert mod.set_dotenv("", {"DATAROBOT_USE_CASE_ID": "uc1"}) == "DATAROBOT_USE_CASE_ID=uc1\n"


def test_replaces_in_place_and_drops_later_duplicates():
    text = "A=1\nexport DATAROBOT_USE_CASE_ID = old\nB=2\nDATAROBOT_USE_CASE_ID=older\n# DATAROBOT_USE_CASE_ID=x\n"
    assert mod.set_dotenv(text, {"DATAROBOT_USE_CASE_ID": "uc1"}) == (
        "A=1\nexport DATAROBOT_USE_CASE_ID=uc1\nB=2\n# DATAROBOT_USE_CASE_ID=x\n"
    )


def test_leaves_similar_names_alone():
    text = "DATAROBOT_USE_CASE_ID_OLD=x\n"
    assert mod.set_dotenv(text, {"DATAROBOT_USE_CASE_ID": "uc1"}) == text + "DATAROBOT_USE_CASE_ID=uc1\n"


def test_writes_only_the_dev_outputs(tmp_path, capsys):
    outputs = tmp_path / "outputs.json"
    outputs.write_text(
        json.dumps({"DATAROBOT_USE_CASE_ID": "uc1", "MEMORY_SPACE_ID": "space", "MEM0_SPACE_ID": "m", "OTHER_ID": "x"})
    )
    dotenv = tmp_path / ".env"
    dotenv.write_text("DATAROBOT_USE_CASE_ID=\nLLM_MODEL=k\n")
    assert mod.main(["--outputs-json", str(outputs), "--dotenv", str(dotenv)]) == 0
    assert dotenv.read_text() == "DATAROBOT_USE_CASE_ID=uc1\nLLM_MODEL=k\nMEMORY_SPACE_ID=space\nMEM0_SPACE_ID=m\n"
    assert "DATAROBOT_USE_CASE_ID=uc1" in capsys.readouterr().out


def test_missing_output_leaves_dotenv_alone(tmp_path):
    outputs = tmp_path / "outputs.json"
    outputs.write_text(json.dumps({"MEMORY_SPACE_ID": "space"}))
    dotenv = tmp_path / ".env"
    dotenv.write_text("DATAROBOT_USE_CASE_ID=keep\n")
    assert mod.main(["--outputs-json", str(outputs), "--dotenv", str(dotenv)]) == 1
    assert dotenv.read_text() == "DATAROBOT_USE_CASE_ID=keep\n"


def test_ignores_an_unknown_output():
    assert mod.select_outputs({"DATAROBOT_USE_CASE_ID": mod.UNKNOWN}) == {}
