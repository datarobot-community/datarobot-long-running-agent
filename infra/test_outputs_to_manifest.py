"""Tests for outputs_to_manifest.py (stdlib + pytest; `task test:infra`)."""

import json
from pathlib import Path
from typing import Any

import outputs_to_manifest as otm
import pytest

REPO_MANIFEST = Path(__file__).resolve().parent.parent / ".datarobot.yaml"

MANIFEST = """\
name: my-agent
artifact:
  spec:
    containerGroups:
      - containers:
          - name: main
            environmentVars:
              - source: api-key
              - source: string
                name: LLM_MODEL
                value: some-model
              # >>> infra outputs: written by `task infra:env`. Don't edit by hand.
              # <<< infra outputs
            port: 8080
"""


def run(tmp_path: Path, manifest: str, outputs: dict[str, Any]) -> tuple[int, str]:
    path = tmp_path / ".datarobot.yaml"
    if not path.exists():
        path.write_text(manifest)
    out_json = tmp_path / "outputs.json"
    out_json.write_text(json.dumps(outputs))
    code = otm.main(["--manifest", str(path), "--outputs-json", str(out_json)])
    return code, path.read_text()


def test_adds_env_shaped_outputs_sorted_and_quoted(tmp_path):
    code, text = run(tmp_path, MANIFEST, {"MEMORY_SPACE_ID": "abc123", "A_FLAG": True, "PORT_N": 3})
    assert code == 0
    assert (
        "              # >>> infra outputs: written by `task infra:env`. Don't edit by hand.\n"
        "              - source: string\n"
        "                name: A_FLAG\n"
        '                value: "true"\n'
        "              - source: string\n"
        "                name: MEMORY_SPACE_ID\n"
        '                value: "abc123"\n'
        "              - source: string\n"
        "                name: PORT_N\n"
        '                value: "3"\n'
        "              # <<< infra outputs\n"
        "            port: 8080\n"
    ) in text
    assert text.startswith(MANIFEST.split("              # >>>")[0])


def test_change_and_remove(tmp_path, capsys):
    run(tmp_path, MANIFEST, {"MEMORY_SPACE_ID": "one", "OLD_ID": "x"})
    capsys.readouterr()
    code, text = run(tmp_path, MANIFEST, {"MEMORY_SPACE_ID": "two"})
    out = capsys.readouterr()
    assert code == 0
    assert '"two"' in text and "OLD_ID" not in text
    assert "~ MEMORY_SPACE_ID=two (was one)" in out.out
    assert "- OLD_ID" in out.out


def test_removing_every_output_empties_the_block(tmp_path):
    run(tmp_path, MANIFEST, {"MEMORY_SPACE_ID": "one"})
    _, text = run(tmp_path, MANIFEST, {})
    assert text == MANIFEST


def test_idempotent(tmp_path, capsys):
    outputs = {"MEMORY_SPACE_ID": "abc", "MEM0_SPACE_ID": "def"}
    _, first = run(tmp_path, MANIFEST, outputs)
    capsys.readouterr()
    _, second = run(tmp_path, MANIFEST, outputs)
    out = capsys.readouterr()
    assert first == second
    assert "up to date (2 vars)" in out.out
    assert "WARNING" not in out.err


def test_the_use_case_becomes_the_top_level_use_case_id(tmp_path, capsys):
    outputs = {"DATAROBOT_USE_CASE_ID": "uc1", "MEMORY_SPACE_ID": "abc"}
    code, text = run(tmp_path, MANIFEST, outputs)
    assert code == 0
    assert text.startswith("name: my-agent\nuseCaseId: uc1\nartifact:\n")
    assert "DATAROBOT_USE_CASE_ID" not in text and "name: MEMORY_SPACE_ID\n" in text
    assert "~ useCaseId: uc1" in capsys.readouterr().out

    _, changed = run(tmp_path, MANIFEST, {**outputs, "DATAROBOT_USE_CASE_ID": "uc2"})
    assert changed == text.replace("uc1", "uc2")
    _, again = run(tmp_path, MANIFEST, {**outputs, "DATAROBOT_USE_CASE_ID": "uc2"})
    assert again == changed and "up to date" in capsys.readouterr().out


def test_entries_line_up_with_the_list_when_comments_were_reindented(tmp_path):
    shifted = MANIFEST.replace("              # >>>", "                # >>>").replace(
        "              # <<<", "                # <<<"
    )
    _, text = run(tmp_path, shifted, {"MEMORY_SPACE_ID": "abc"})
    assert "\n              - source: string\n                name: MEMORY_SPACE_ID\n" in text


def test_secret_skipped_with_warning(tmp_path, capsys):
    code, text = run(tmp_path, MANIFEST, {"API_TOKEN": "[secret]", "CRED_ID": "c1"})
    err = capsys.readouterr().err
    assert code == 0
    assert "API_TOKEN" not in text and "CRED_ID" in text
    assert "skipped API_TOKEN: it is a secret output" in err


def test_non_env_names_and_non_scalars_ignored(tmp_path, capsys):
    code, text = run(
        tmp_path,
        MANIFEST,
        {"memory_space_id": "a", "Mixed_Case": "b", "_X": "c", "NESTED": {"a": 1}, "NULLED": None},
    )
    err = capsys.readouterr().err
    assert code == 0 and text == MANIFEST
    assert "skipped NESTED" in err and "skipped NULLED" in err


def test_values_needing_quotes_round_trip(tmp_path, capsys):
    value = 'a: b # "c"\\d'
    run(tmp_path, MANIFEST, {"WEIRD": value})
    capsys.readouterr()
    run(tmp_path, MANIFEST, {"WEIRD": value})
    assert "up to date" in capsys.readouterr().out


def test_missing_markers_fails_and_leaves_file(tmp_path):
    manifest = MANIFEST.replace("              # <<< infra outputs\n", "")
    code, text = run(tmp_path, manifest, {"MEMORY_SPACE_ID": "abc"})
    assert code == 1 and text == manifest


def test_name_clash_fails(tmp_path, capsys):
    code, text = run(tmp_path, MANIFEST, {"LLM_MODEL": "other"})
    assert code == 1 and text == MANIFEST
    assert "LLM_MODEL declared both" in capsys.readouterr().err


def test_commented_names_do_not_clash(tmp_path):
    manifest = MANIFEST.replace(
        "              # >>>",
        "              # - source: string\n              #   name: MEM0_SPACE_ID\n              # >>>",
    )
    code, text = run(tmp_path, manifest, {"MEM0_SPACE_ID": "m"})
    assert code == 0 and "name: MEM0_SPACE_ID\n" in text


def test_repo_manifest_has_empty_block():
    text = REPO_MANIFEST.read_text()
    new_text, previous, _ = otm.update_manifest(text, {})
    assert previous == {} and new_text == text


def test_no_pulumi_leaves_manifest(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(otm.shutil, "which", lambda _: None)
    path = tmp_path / ".datarobot.yaml"
    path.write_text(MANIFEST)
    assert otm.main(["--manifest", str(path)]) == 0
    assert path.read_text() == MANIFEST
    assert "pulumi is not on PATH" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["MEMORY_SPACE_ID", "MEM0_SPACE_ID", "API_TOKEN_CREDENTIAL_ID"])
def test_stack_exports_are_env_shaped(name):
    source = (Path(__file__).parent / "__main__.py").read_text()
    assert f'pulumi.export("{name}"' in source
    assert otm.ENV_NAME.match(name)


def test_skips_outputs_an_update_left_unknown():
    env, warnings = otm.select_outputs({"MEMORY_SPACE_ID": otm.UNKNOWN, "DATAROBOT_USE_CASE_ID": "uc1"})
    assert env == {"DATAROBOT_USE_CASE_ID": "uc1"}
    assert len(warnings) == 1 and "MEMORY_SPACE_ID" in warnings[0] and "task infra:up:prod" in warnings[0]
