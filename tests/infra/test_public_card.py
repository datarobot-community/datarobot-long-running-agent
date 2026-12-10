from pathlib import Path

import pytest
import yaml
from public_card import CARD_PATHS, RoutesError, public_card_enabled, update_routes, write_routes

MANIFEST = """\
artifact:
  spec:
    containerGroups:
      - name: default
        containers:
          - name: main
            port: 8080
            primary: true
            # >>> infra routes (docs/guides/deployment.md#optional-a-public-agent-card)
            # <<< infra routes
            readinessProbe:
              path: /health
"""


def container(text: str) -> dict:
    return yaml.safe_load(text)["artifact"]["spec"]["containerGroups"][0]["containers"][0]


def workflow(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "workflow.yaml"
    path.write_text("version: 1\n" + body)
    return path


def test_public_writes_both_card_paths_as_optional_routes():
    main = container(update_routes(MANIFEST, True))
    assert main["routes"] == [{"path": p, "auth": "optional"} for p in CARD_PATHS]
    assert main["primary"] is True and main["readinessProbe"] == {"path": "/health"}


def test_not_public_leaves_no_routes_key():
    assert "routes" not in container(update_routes(MANIFEST, False))


def test_turning_it_off_removes_the_routes():
    on = update_routes(MANIFEST, True)
    assert update_routes(on, False) == MANIFEST


def test_the_rewrite_is_stable():
    on = update_routes(MANIFEST, True)
    assert update_routes(on, True) == on


@pytest.mark.parametrize(
    "text",
    [
        MANIFEST.replace("            # <<< infra routes\n", ""),
        MANIFEST + "            # >>> infra routes\n            # <<< infra routes\n",
    ],
)
def test_markers_must_be_one_pair(text):
    with pytest.raises(RoutesError, match="infra routes"):
        update_routes(text, True)


def test_routes_declared_by_hand_clash():
    text = MANIFEST.replace("            port: 8080\n", "            port: 8080\n            routes: []\n")
    with pytest.raises(RoutesError, match="outside the infra routes block"):
        update_routes(text, True)


@pytest.mark.parametrize(
    "text",
    [
        MANIFEST.replace(
            "            # >>> infra routes (docs/guides/deployment.md#optional-a-public-agent-card)\n", ""
        ).replace("            # <<< infra routes\n", ""),
        MANIFEST.replace("            # <<< infra routes\n", ""),
        MANIFEST.replace("            port: 8080\n", "            port: 8080\n            routes: []\n"),
    ],
)
def test_off_leaves_a_manifest_without_the_markers_or_with_its_own_routes_alone(text):
    assert update_routes(text, False) == text


def test_write_reports_a_change_once(tmp_path):
    path = tmp_path / ".datarobot.yaml"
    path.write_text(MANIFEST)
    assert write_routes(path, True) is True
    assert write_routes(path, True) is False


@pytest.mark.parametrize(
    ("body", "env", "want"),
    [
        ("a2a:\n  public_card: true\n", {}, True),
        ("a2a:\n  public_card: false\n", {}, False),
        ("a2a:\n  agents: {}\n", {}, False),
        ("", {}, False),
        ('a2a:\n  public_card: "yes"\n', {}, True),
        ("a2a:\n  public_card: ${PUBLIC}\n", {"PUBLIC": "on"}, True),
        ("a2a:\n  public_card: false\n", {"A2A_PUBLIC_CARD": "true"}, True),
        ("a2a:\n  public_card: true\n", {"A2A_PUBLIC_CARD": "0"}, False),
    ],
)
def test_public_card_is_read_as_the_app_reads_it(tmp_path, body, env, want):
    path = workflow(tmp_path, body)
    assert public_card_enabled(path, {"PLUGINS": "mem0, a2a", **env}) is want


def test_without_the_a2a_plugin_there_is_no_card(tmp_path):
    path = workflow(tmp_path, "a2a:\n  public_card: true\n")
    assert public_card_enabled(path, {"PLUGINS": "mem0", "A2A_PUBLIC_CARD": "true"}) is False


def test_no_workflow_file_means_off(tmp_path):
    assert public_card_enabled(tmp_path / "missing.yaml", {"PLUGINS": "a2a"}) is False


@pytest.mark.parametrize(
    ("body", "env", "match"),
    [
        ("a2a:\n  public_card: maybe\n", {}, "not a boolean"),
        ("a2a:\n  public_card: ${UNSET_VAR}\n", {}, r"\$\{UNSET_VAR\} is not set"),
        ("a2a: [\n", {}, "workflow.yaml"),
        ("", {"A2A_PUBLIC_CARD": "sure"}, "A2A_PUBLIC_CARD"),
    ],
)
def test_a_setting_that_cannot_be_read_fails_the_update(tmp_path, body, env, match):
    path = workflow(tmp_path, body)
    with pytest.raises(RoutesError, match=match):
        public_card_enabled(path, {"PLUGINS": "a2a", **env})
