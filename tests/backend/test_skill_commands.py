"""Slash commands on the server: a leading ``/<skill>`` pins that skill for the run."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from deepagents.backends.protocol import FileDownloadResponse
from deepagents.middleware import skills as deepagents_skills
from langchain_core.messages import AIMessage, HumanMessage

from backend.loader import (
    PINNED_SKILL_ID_PREFIX,
    SkillCommand,
    _command_to_pin,
    _pinned_message,
    is_user_invocable,
    load_profile,
    match_skill_command,
    skill_commands,
)
from backend.server.commands import commands_config, parse_builtins
from tests.backend.test_loader import CONFIG, SKILL, build, make_fixtures, scripted, use_profile  # noqa: F401

NAMES = {"meeting-times", "etc"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("/meeting-times Tokyo, Paris", "meeting-times"),  # a skill name, with arguments
        ("/meeting-times", "meeting-times"),  # alone
        ("/meeting-times\nTokyo", "meeting-times"),  # followed by a newline
        ("/unknown Tokyo", None),  # an unknown name
        ("/etc/hosts is broken", None),  # a path, even when its first segment is a skill name
        ("/meeting-times/foo", None),  # a name with a suffix
        ("Use /meeting-times for Tokyo", None),  # a name in the middle of a message
        (" /meeting-times", None),  # leading whitespace
        ("/Meeting-Times", None),  # case matters: skill names are lower case
        ("", None),
    ],
)
def test_match_skill_command(text, expected):
    assert match_skill_command(text, NAMES) == expected


def test_match_reads_the_first_text_part_of_multimodal_content():
    content = [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "/meeting-times Tokyo"}]
    assert match_skill_command(content, NAMES) == "meeting-times"
    assert match_skill_command([{"type": "text", "text": "hi"}, {"type": "text", "text": "/etc"}], NAMES) is None


SKILL_WITH = "---\nname: {name}\ndescription: {name} skill.\nmetadata:\n{meta}---\n\n# {name}\n"


def write_skills(root: Path, skills: dict[str, str]) -> Path:
    for name, text in skills.items():
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "SKILL.md").write_text(text)
    return root


def test_skill_commands_read_hint_and_opt_out(tmp_path):
    root = write_skills(
        tmp_path,
        {
            "plain": SKILL.format(name="plain"),
            "hinted": SKILL_WITH.format(name="hinted", meta='  argument-hint: "<city>"\n'),
            "hidden": SKILL_WITH.format(name="hidden", meta='  user-invocable: "false"\n'),
            "hidden-bool": SKILL_WITH.format(name="hidden-bool", meta="  user-invocable: false\n"),  # YAML bool
            "broken": "no frontmatter\n",
        },
    )
    assert skill_commands(root) == [
        SkillCommand("hinted", "hinted skill.", "<city>"),
        SkillCommand("plain", "plain skill for tests.", None),
    ]
    assert skill_commands(None) == []


def test_default_agent_lists_meeting_times():
    commands = load_profile("agent").skill_commands
    assert [(c.name, c.argument_hint) for c in commands] == [("meeting-times", "<people or cities>")]


def test_is_user_invocable():
    assert is_user_invocable({"metadata": {}})
    assert is_user_invocable({"metadata": {"user-invocable": "true"}})
    assert not is_user_invocable({"metadata": {"user-invocable": "False"}})


SKILLS = [
    {"name": "meeting-times", "path": "/skills/meeting-times/SKILL.md", "description": "d", "metadata": {}},
    {"name": "secret", "path": "/skills/secret/SKILL.md", "description": "d", "metadata": {"user-invocable": "false"}},
]


def test_only_a_new_user_message_pins():
    user = HumanMessage("/meeting-times Tokyo")
    pinned = _command_to_pin({"messages": [user]}, SKILLS)
    assert pinned is not None and pinned["name"] == "meeting-times"
    # A resumed run: the last message is the model's tool call, so the skill isn't pinned again.
    resumed = [user, AIMessage("", tool_calls=[{"name": "x", "args": {}, "id": "c"}])]
    assert _command_to_pin({"messages": resumed}, SKILLS) is None
    # A non-invocable skill, and a message deepagents wrote, never pin.
    assert _command_to_pin({"messages": [HumanMessage("/secret")]}, SKILLS) is None
    internal = HumanMessage("/meeting-times", additional_kwargs={"lc_source": "pinned_skill"})
    assert _command_to_pin({"messages": [internal]}, SKILLS) is None
    assert _command_to_pin({"messages": []}, SKILLS) is None


def test_pinned_message_matches_deepagents(caplog):
    """Pins the private deepagents helpers the pin is built with (0.7.23)."""
    skill = SKILLS[0]
    body = b"---\nname: meeting-times\ndescription: d\n---\n\n# Steps\n1. Ask.\n"
    message = _pinned_message(skill, FileDownloadResponse(path=skill["path"], content=body))
    assert message is not None and message.id is not None
    assert message.id.startswith(PINNED_SKILL_ID_PREFIX)
    assert (
        message.content
        == '<skill name="meeting-times" path="/skills/meeting-times/SKILL.md">\n# Steps\n1. Ask.\n</skill>'
    )
    assert message.additional_kwargs["lc_source"] == "pinned_skill"
    assert message.additional_kwargs["skill"]["name"] == "meeting-times"
    assert callable(deepagents_skills._parse_skill_metadata)
    with caplog.at_level(logging.WARNING, logger="backend.loader"):
        unreadable = FileDownloadResponse(path=skill["path"], error="file_not_found")
        assert _pinned_message(skill, unreadable) is None
    assert "not pinned" in caplog.text


async def test_command_pins_the_skill_for_the_model(monkeypatch):
    model = scripted(AIMessage("Here are three slots."), AIMessage("Hello."))
    built = build(monkeypatch, model)
    await built.ainvoke({"messages": [("user", "/meeting-times Tokyo, Paris")]}, CONFIG)
    sent = model.seen[0]
    humans = [m for m in sent if isinstance(m, HumanMessage)]
    # The user's message is kept as typed; the skill follows it.
    assert humans[0].content == "/meeting-times Tokyo, Paris"
    assert humans[1].id.startswith(PINNED_SKILL_ID_PREFIX)
    assert humans[1].content.startswith('<skill name="meeting-times"') and "# Meeting times" in humans[1].content
    assert "description:" not in humans[1].content  # frontmatter stripped

    # The next turn doesn't pin again.
    await built.ainvoke({"messages": [("user", "thanks")]}, CONFIG)
    pinned = [m for m in model.seen[1] if (m.id or "").startswith(PINNED_SKILL_ID_PREFIX)]
    assert len(pinned) == 1


@pytest.mark.parametrize("text", ["/etc/hosts is broken", "/unknown Tokyo", "please /meeting-times"])
async def test_other_messages_pass_through(monkeypatch, text):
    model = scripted(AIMessage("ok"))
    await build(monkeypatch, model).ainvoke({"messages": [("user", text)]}, CONFIG)
    humans = [m for m in model.seen[0] if isinstance(m, HumanMessage)]
    assert [m.content for m in humans] == [text]


async def test_opted_out_skill_is_not_pinned(tmp_path, monkeypatch, use_profile):  # noqa: F811
    hidden = SKILL_WITH.format(name="hidden", meta='  user-invocable: "false"\n')
    profile = load_profile(make_fixtures(tmp_path, monkeypatch, {"skills/hidden/SKILL.md": hidden}))
    assert profile.skill_commands == []
    use_profile(profile)
    model = scripted(AIMessage("ok"))
    await build(monkeypatch, model).ainvoke({"messages": [("user", "/hidden")]}, CONFIG)
    assert [m.content for m in model.seen[0] if isinstance(m, HumanMessage)] == ["/hidden"]


# __APP_CONFIG__.commands


def test_parse_builtins(caplog):
    assert parse_builtins("all") == parse_builtins("") == parse_builtins(" ALL ") == "all"
    assert parse_builtins("none") == "none"
    with caplog.at_level(logging.WARNING, logger="backend.server.commands"):
        assert parse_builtins("new, help,bogus,new") == ["new", "help"]
    assert "bogus" in caplog.text


def test_commands_config_and_collisions(caplog):
    skills = [SkillCommand("meeting-times", "d", "<x>"), SkillCommand("help", "h"), SkillCommand("clear", "c")]
    with caplog.at_level(logging.WARNING, logger="backend.server.commands"):
        config = commands_config(skills, "all")
    assert config == {
        "skills": [{"name": "meeting-times", "description": "d", "argumentHint": "<x>"}],
        "builtins": "all",
    }
    assert "'help'" in caplog.text and "'clear'" in caplog.text  # an alias counts
    # A built-in that is off doesn't shadow the skill.
    kept = commands_config(skills, "new")
    assert [s["name"] for s in kept["skills"]] == ["meeting-times", "help"]
    assert kept["builtins"] == ["new"]
    assert [s["name"] for s in commands_config(skills, "none")["skills"]] == ["meeting-times", "help", "clear"]
