"""``ToolApprovalHandler``: AG-UI approval answers -> HITL decisions, including ``edit``.

An edit is applied only when the server's own metadata (the call, its policy) allows it;
anything it can't apply is a rejection with a reason, never an approval of the original call.
"""

from __future__ import annotations

import copy
import logging
from types import SimpleNamespace
from typing import Annotated, Any, Literal, cast

import pytest
from ag_ui.core import Interrupt as AGUIInterrupt
from ag_ui.core import ResumeEntry
from jsonschema import Draft202012Validator
from langchain.tools import InjectedState, InjectedStore, ToolRuntime
from langchain_core.tools import InjectedToolArg, InjectedToolCallId, StructuredTool, tool
from pydantic import BaseModel, ConfigDict, Field

from backend.server.interrupts import ApprovalAnswerRefused, ToolApprovalHandler, approval_args_schemas, args_schema_for

LG = "lg-1"
ARGS = {"target": "prod", "note": "ship it"}
ALL = ["approve", "edit", "reject"]
SCHEMA = {
    "type": "object",
    "properties": {"target": {"type": "string", "enum": ["prod", "staging"]}, "note": {"type": "string"}},
    "required": ["target"],
    "additionalProperties": False,
}


def lg_interrupt(*actions: dict[str, Any], configs: list[dict[str, Any]] | None = None) -> Any:
    if configs is None:
        configs = [{"action_name": a["name"], "allowed_decisions": ALL} for a in actions]
    return SimpleNamespace(id=LG, value={"action_requests": list(actions), "review_configs": configs})


def opened(allowed: list[str] | None = ALL, *, args: dict[str, Any] | None = None, schema=None, handler=None):
    """The AG-UI interrupt the server shows for one ``deploy`` call (as the adapter rebuilds it)."""
    config: dict[str, Any] = {"action_name": "deploy", "allowed_decisions": allowed}
    if schema is not None:
        config["args_schema"] = schema
    action = {"name": "deploy", "args": ARGS if args is None else args, "description": "Deploy?"}
    (interrupt,) = (handler or ToolApprovalHandler()).to_agui(lg_interrupt(action, configs=[config]))
    return interrupt


def decide(
    interrupt: AGUIInterrupt, payload: Any, status: Literal["resolved", "cancelled"] = "resolved"
) -> dict[str, Any]:
    entry = ResumeEntry(interrupt_id=interrupt.id, status=status, payload=payload)
    resume = ToolApprovalHandler().to_resume([interrupt], {interrupt.id: entry})
    (decision,) = resume[LG]["decisions"]
    return decision


def assert_rejected(decision: dict[str, Any], *fragments: str) -> None:
    assert decision["type"] == "reject", decision
    assert "edited_action" not in decision
    for fragment in fragments:
        assert fragment in decision["message"]


def test_approve():
    assert decide(opened(), {"approved": True}) == {"type": "approve"}


def test_reject_with_reason():
    assert decide(opened(), {"approved": False, "reason": "not today"}) == {"type": "reject", "message": "not today"}


def test_cancelled_is_reject():
    assert decide(opened(), None, status="cancelled") == {"type": "reject"}


def test_unanswered_is_reject():
    resume = ToolApprovalHandler().to_resume([opened()], {})
    assert resume == {LG: {"decisions": [{"type": "reject"}]}}


def test_allowed_edit_gives_edit_decision():
    edited = {"target": "staging", "note": "try first"}
    decision = decide(opened(), {"approved": True, "args": edited})
    assert decision == {"type": "edit", "edited_action": {"name": "deploy", "args": edited}}


def test_edit_not_allowed_is_rejected():
    decision = decide(opened(["approve", "reject"]), {"approved": True, "args": {**ARGS, "target": "staging"}})
    assert_rejected(decision, "Edits aren't allowed for `deploy`")


@pytest.mark.parametrize("key", ["name", "tool", "action_name"])
def test_renamed_tool_is_pinned(key):
    edited = {"target": "staging", "note": ""}
    decision = decide(opened(), {"approved": True, "args": edited, key: "rm_rf"})
    assert decision["edited_action"]["name"] == "deploy"


@pytest.mark.parametrize("args", [[1], "x", 3, True])
def test_non_dict_args_rejected(args):
    assert_rejected(decide(opened(), {"approved": True, "args": args}), "weren't a JSON object")


def test_identical_args_is_plain_approve():
    assert decide(opened(), {"approved": True, "args": dict(ARGS)}) == {"type": "approve"}
    # Also for a policy without edit: nothing was edited.
    assert decide(opened(["approve", "reject"]), {"approved": True, "args": dict(ARGS)}) == {"type": "approve"}


def test_identical_args_on_edit_only_policy_is_an_edit():
    # LangChain raises on a decision type the policy doesn't list, so no plain approve here.
    decision = decide(opened(["edit", "reject"]), {"approved": True, "args": dict(ARGS)})
    assert decision == {"type": "edit", "edited_action": {"name": "deploy", "args": ARGS}}


def test_approve_unchanged_on_edit_only_policy_is_an_edit():
    # The panel sends {approved: true} with no args when nothing was edited.
    decision = decide(opened(["edit", "reject"]), {"approved": True})
    assert decision == {"type": "edit", "edited_action": {"name": "deploy", "args": ARGS}}


def test_approve_on_reject_only_policy_is_reject():
    assert_rejected(decide(opened(["reject"]), {"approved": True}), "can't be approved here")


@pytest.mark.parametrize(
    "payload",
    [{"approved": True, "args": {"target": "dev"}}, {"approved": True, "args": [1]}, {"approved": False}],
)
def test_refusal_on_policy_without_reject_is_refused_before_resume(payload):
    # HITL raises on a reject the policy doesn't list; refuse the answer instead of resuming.
    with pytest.raises(ApprovalAnswerRefused, match="`deploy` can't be declined"):
        decide(opened(["approve", "edit"], schema=SCHEMA), payload)


def test_unanswered_on_policy_without_reject_is_refused():
    with pytest.raises(ApprovalAnswerRefused):
        ToolApprovalHandler().to_resume([opened(["approve", "edit"])], {})


def test_refusal_error_carries_no_reviewer_text():
    secret = "sk-live-0123456789"  # gitleaks:allow
    with pytest.raises(ApprovalAnswerRefused) as excinfo:
        decide(opened(["approve", "edit"]), {"approved": False, "reason": secret})
    assert secret not in str(excinfo.value)
    with pytest.raises(ApprovalAnswerRefused) as excinfo:
        decide(opened(["approve", "edit"], schema=SCHEMA), {"approved": True, "args": {"target": secret}})
    assert secret not in str(excinfo.value) and "`enum`" in str(excinfo.value)


def test_server_marker_never_reaches_hitl():
    decision = decide(opened(), {"approved": True, "args": [1]})
    assert set(decision) == {"type", "message"}


def test_approved_false_with_args_is_reject():
    assert decide(opened(), {"approved": False, "args": {"target": "staging"}}) == {"type": "reject"}


def test_edit_failing_schema_is_rejected():
    interrupt = opened(schema=SCHEMA)
    assert_rejected(decide(interrupt, {"approved": True, "args": {"target": "dev"}}), "target", "`enum`")
    assert_rejected(decide(interrupt, {"approved": True, "args": {"note": "x"}}), "`required`")
    assert decide(interrupt, {"approved": True, "args": {"target": "staging"}})["type"] == "edit"


def test_schema_failure_reason_names_no_values():
    secret = "sk-live-0123456789"  # gitleaks:allow
    decision = decide(opened(schema=SCHEMA), {"approved": True, "args": {"target": secret}})
    assert_rejected(decision)
    assert secret not in decision["message"]


def test_invalid_schema_is_rejected():
    decision = decide(
        opened(schema={"type": "object", "properties": {"target": {"type": 5}}}),
        {"approved": True, "args": {"target": "staging"}},
    )
    assert_rejected(decision, "schema is invalid")


def test_schema_regexes_are_not_run():
    """A remote (A2A) supplies args_schema; a catastrophic pattern must not run on the event
    loop. Regex keywords are dropped; the tool or the remote validates again."""
    import time

    schema = {
        "type": "object",
        "properties": {"target": {"type": "string", "pattern": "^(a+)+$"}},
        "patternProperties": {"^(b+)+$": {"type": "integer"}},
    }
    started = time.monotonic()
    decision = decide(opened(schema=schema), {"approved": True, "args": {"target": "a" * 40 + "!"}})
    assert decision["type"] == "edit" and time.monotonic() - started < 1


def test_an_argument_named_pattern_keeps_its_schema():
    schema = {
        "type": "object",
        "properties": {"target": {"type": "string"}, "pattern": {"type": "string"}},
        "additionalProperties": False,
    }
    interrupt = opened(args={"target": "prod", "pattern": "x"}, schema=schema)
    assert_rejected(
        decide(interrupt, {"approved": True, "args": {"target": "prod", "pattern": 5}}), "pattern", "`type`"
    )
    assert decide(interrupt, {"approved": True, "args": {"target": "prod", "pattern": "y"}})["type"] == "edit"


def test_edited_tool_calls_key_matches_langchain():
    """ApprovalEditMiddleware reads HITL's private state key; an upgrade that renames it
    must fail here, not quietly show outer middleware the original args."""
    from langchain.agents.middleware import human_in_the_loop

    from backend.server.interrupts import EDITED_TOOL_CALLS_KEY

    assert human_in_the_loop._EDITED_TOOL_CALLS_KEY == EDITED_TOOL_CALLS_KEY


@pytest.mark.parametrize("key", ["runtime", "state", "tool_call_id", "extra"])
def test_unknown_key_without_schema_is_rejected(key):
    decision = decide(opened(), {"approved": True, "args": {**ARGS, key: "x"}})
    assert_rejected(decision, f"unexpected argument(s): {key}")


def test_schema_declared_key_may_be_added():
    decision = decide(
        opened(args={"target": "prod"}, schema=SCHEMA), {"approved": True, "args": {"target": "prod", "note": "added"}}
    )
    assert decision["type"] == "edit"


def test_injected_key_rejected_even_with_permissive_schema():
    schema = {"type": "object", "properties": {"target": {"type": "string"}}}
    decision = decide(opened(schema=schema), {"approved": True, "args": {"target": "prod", "runtime": {}}})
    assert_rejected(decision, "runtime")


@pytest.mark.parametrize(
    "metadata",
    [
        {"langgraph": {"interrupt_id": LG, "index": 0}},
        {"langgraph": {"interrupt_id": LG, "index": 0}, "action": {"name": "deploy", "args": ARGS}},
        {"langgraph": {"interrupt_id": LG, "index": 0}, "allowed_decisions": ALL},
        {"langgraph": {"interrupt_id": LG, "index": 0}, "action": "deploy", "allowed_decisions": "edit"},
    ],
    ids=["no-action-no-allowed", "no-allowed", "no-action", "wrong-types"],
)
def test_missing_metadata_fails_closed(metadata):
    interrupt = AGUIInterrupt(id=f"{LG}:0", reason="tool_approval", metadata=metadata)
    assert_rejected(decide(interrupt, {"approved": True, "args": {"target": "x"}}), "missing its tool call details")
    # Without args the answer is a plain approval, as before.
    assert decide(interrupt, {"approved": True}) == {"type": "approve"}


def test_plugin_request_without_edit_rejects_edited_args():
    """A plugin's own HITL-shaped request (jdbc's ``execute`` write) allows only approve/reject:
    edited SQL is a rejection, never an approval of the original statement."""
    from plugins.jdbc.middleware import EXECUTE, approval_request

    source = SimpleNamespace(name="wh", display_name="Warehouse")
    request = approval_request({}, source, "UPDATE t SET a = 1", [], None)
    (interrupt,) = ToolApprovalHandler().to_agui(SimpleNamespace(id=LG, value=request))
    assert interrupt.metadata is not None
    assert interrupt.metadata["action"]["name"] == EXECUTE
    edited = {**interrupt.metadata["action"]["args"], "sql": "DELETE FROM t"}
    assert_rejected(decide(interrupt, {"approved": True, "args": edited}), "Edits aren't allowed")


def test_several_actions_fold_in_order():
    handler = ToolApprovalHandler()
    a = {"name": "deploy", "args": ARGS}
    b = {"name": "deploy", "args": {"target": "staging"}}
    interrupts = handler.to_agui(lg_interrupt(a, b))
    answers = {
        interrupts[0].id: ResumeEntry(
            interrupt_id=interrupts[0].id,
            status="resolved",
            payload={"approved": True, "args": {"target": "staging", "note": "n"}},
        ),
        interrupts[1].id: ResumeEntry(interrupt_id=interrupts[1].id, status="resolved", payload={"approved": True}),
    }
    decisions = handler.to_resume(interrupts, answers)[LG]["decisions"]
    assert [d["type"] for d in decisions] == ["edit", "approve"]


# --- metadata: args_schema ---


def test_to_agui_metadata_args_schema():
    action = {"name": "deploy", "args": ARGS}
    # From the request's own review config.
    (interrupt,) = ToolApprovalHandler().to_agui(
        lg_interrupt(action, configs=[{"action_name": "deploy", "allowed_decisions": ALL, "args_schema": SCHEMA}])
    )
    assert interrupt.metadata is not None and interrupt.response_schema is not None
    assert interrupt.metadata["args_schema"] == SCHEMA
    assert interrupt.metadata["allowed_decisions"] == ALL
    assert interrupt.response_schema["properties"]["args"] == {"type": "object"}
    assert interrupt.response_schema["required"] == ["approved"]
    # From the constructor's fallback (LangChain drops args_schema from review configs).
    (interrupt,) = ToolApprovalHandler({"deploy": SCHEMA}).to_agui(lg_interrupt(action))
    assert interrupt.metadata is not None and interrupt.metadata["args_schema"] == SCHEMA
    # Absent otherwise.
    (interrupt,) = ToolApprovalHandler({"other": SCHEMA}).to_agui(lg_interrupt(action))
    assert interrupt.metadata is not None and "args_schema" not in interrupt.metadata


def test_review_config_schema_beats_profile_schema():
    plugin_schema = {"type": "object", "properties": {"target": {"type": "string"}}}
    action = {"name": "deploy", "args": ARGS}
    configs = [{"action_name": "deploy", "allowed_decisions": ALL, "args_schema": plugin_schema}]
    (interrupt,) = ToolApprovalHandler({"deploy": SCHEMA}).to_agui(lg_interrupt(action, configs=configs))
    assert interrupt.metadata is not None and interrupt.metadata["args_schema"] == plugin_schema


def test_approval_args_schemas_helper():
    interrupt_on = {
        "deploy": {"allowed_decisions": ALL, "args_schema": SCHEMA},
        "note": {"allowed_decisions": ALL},
        "edit_file": True,
        "skip": False,
        "odd": {"args_schema": "not a dict"},
    }
    assert approval_args_schemas(interrupt_on) == {"deploy": SCHEMA}
    assert approval_args_schemas(None) == {}


# --- secrets ---


def test_decisions_log_no_args_or_reasons(caplog):
    secret = "ghp_secretTOKEN123"
    with caplog.at_level(logging.DEBUG):
        decide(opened(), {"approved": True, "args": {"target": secret, "note": secret}})
        decide(opened(), {"approved": False, "reason": secret})
        decide(opened(["approve", "reject"]), {"approved": True, "args": {"target": secret}})
    assert secret not in caplog.text


@pytest.mark.parametrize(
    "ref", ["http://169.254.169.254/latest/meta-data/x", "https://example.invalid/s.json", "file:///etc/hosts"]
)
def test_schema_remote_ref_is_never_fetched(ref, monkeypatch):
    # args_schema can come from an A2A remote: validating must not fetch what its $refs name.
    fetched: list[Any] = []

    def no_fetch(url, *_a, **_k):
        fetched.append(url)  # recorded: the handler's broad except would swallow a raise
        raise OSError("no network in tests")

    monkeypatch.setattr("urllib.request.urlopen", no_fetch)
    schema = {"type": "object", "properties": {"target": {"$ref": ref}}}
    decision = decide(opened(schema=schema), {"approved": True, "args": {"target": "staging"}})
    assert_rejected(decision, "schema is invalid")
    assert fetched == []


def test_schema_file_ref_is_not_applied(tmp_path):
    target = tmp_path / "s.json"
    target.write_text('{"type": "string", "enum": ["staging"]}')
    schema = {"type": "object", "properties": {"target": {"$ref": target.as_uri()}}}
    assert_rejected(
        decide(opened(schema=schema), {"approved": True, "args": {"target": "staging"}}), "schema is invalid"
    )


def test_schema_local_ref_still_resolves():
    schema = {
        "type": "object",
        "$defs": {"target": {"type": "string", "enum": ["prod", "staging"]}},
        "properties": {"target": {"$ref": "#/$defs/target"}, "note": {"type": "string"}},
    }
    interrupt = opened(schema=schema)
    assert decide(interrupt, {"approved": True, "args": {"target": "staging"}})["type"] == "edit"
    assert_rejected(decide(interrupt, {"approved": True, "args": {"target": "dev"}}), "`enum`")


# --- args_schema_for: the approval schema derived from the tool ---

INJECTED = {"runtime", "state", "tool_call_id", "store", "config", "extra"}


@tool
def create_thing(project: str, summary: str, priority: int = 3, *, runtime: ToolRuntime) -> str:
    """Create a thing."""
    return "ok"


@tool
def note_thing(
    text: str,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    store: Annotated[Any, InjectedStore()],
    extra: Annotated[str, InjectedToolArg],
) -> str:
    """Note a thing."""
    return "ok"


class Inner(BaseModel):
    key: str
    count: int = 0


class DeployArgs(BaseModel):
    project: str
    labels: list[str] = []
    inner: Inner | None = None
    priority: int = 3
    tool_call_id: Annotated[str, InjectedToolCallId]


@tool("deploy", args_schema=DeployArgs)
def deploy_like(
    project: str, tool_call_id: str, labels: list[str] | None = None, inner: Any = None, priority: int = 3
) -> str:
    """Deploy a thing."""
    return "ok"


def test_args_schema_for_tool_with_runtime():
    schema = args_schema_for(create_thing)
    assert set(schema["properties"]) == {"project", "summary", "priority"}
    assert schema["required"] == ["project", "summary"]
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]).isdisjoint(INJECTED)
    Draft202012Validator.check_schema(schema)


def test_args_schema_for_drops_injected_state_store_call_id_and_tool_args():
    schema = args_schema_for(note_thing)
    assert set(schema["properties"]) == {"text"}
    assert schema["required"] == ["text"]
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]).isdisjoint(INJECTED)


def test_args_schema_for_pydantic_args_schema():
    schema = args_schema_for(deploy_like)
    assert set(schema["properties"]) == {"project", "labels", "inner", "priority"}
    assert set(schema["properties"]).isdisjoint(INJECTED)
    assert schema["required"] == ["project"]
    assert schema["additionalProperties"] is False
    assert {"$ref": "#/$defs/Inner"} in schema["properties"]["inner"]["anyOf"]
    # Nested models are closed too: pydantic would drop an unknown nested key silently.
    assert schema["$defs"]["Inner"]["additionalProperties"] is False
    Draft202012Validator.check_schema(schema)


def test_args_schema_for_no_args_tool_is_closed():
    @tool
    def ping() -> str:
        """Ping."""
        return "pong"

    schema = args_schema_for(ping)
    assert schema["properties"] == {}
    assert "required" not in schema
    assert schema["additionalProperties"] is False


def test_args_schema_for_alias_read_only_by_alias_is_refused():
    # LangChain shows the model the field name, but the tool validates by alias: the reviewer
    # would approve `issue_type` and the tool would run with the default.
    class Aliased(BaseModel):
        project: str
        issue_type: str = Field(default="Task", alias="issueType")

    @tool("aliased", args_schema=Aliased)
    def aliased(project: str, issue_type: str = "Task") -> str:
        """Aliased."""
        return f"{project}/{issue_type}"

    with pytest.raises(ValueError, match="`aliased`: argument `issue_type` has an alias"):
        args_schema_for(aliased)


def test_args_schema_for_alias_validated_by_name_shows_the_sent_name():
    class Aliased(BaseModel):
        model_config = ConfigDict(validate_by_name=True)
        project: str
        issue_type: str = Field(default="Task", alias="issueType")

    @tool("aliased", args_schema=Aliased)
    def aliased(project: str, issue_type: str = "Task") -> str:
        """Aliased."""
        return f"{project}/{issue_type}"

    schema = args_schema_for(aliased)
    assert set(schema["properties"]) == {"project", "issue_type"}
    # The name the schema shows is the one the tool honours.
    assert aliased.invoke({"project": "p", "issue_type": "Bug"}) == "p/Bug"


def _dict_tool(schema: dict[str, Any]) -> StructuredTool:
    return StructuredTool(name="remote_thing", description="d", args_schema=schema, func=lambda **_: "ok")


def test_args_schema_for_dict_schema_tool():
    own = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
    before = copy.deepcopy(own)
    t = _dict_tool(own)
    schema = args_schema_for(t)
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["q"]
    assert t.args_schema == before  # the tool's own dict is untouched
    assert own == before


def test_args_schema_for_leaves_conditional_and_allof_branches_open():
    """Closing an ``if`` would stop it matching (skipping its ``then``); closing ``allOf``
    branches would make every edit fail. Only the enclosing object is closed."""
    own = {
        "type": "object",
        "properties": {"kind": {"type": "string"}, "y": {"type": "string"}, "other": {}},
        "if": {"properties": {"kind": {"const": "x"}}},
        "then": {"required": ["y"]},
        "allOf": [{"properties": {"kind": {}}}, {"properties": {"y": {}}}],
    }
    schema = args_schema_for(_dict_tool(own))
    assert schema["additionalProperties"] is False
    assert "additionalProperties" not in schema["if"]
    assert all("additionalProperties" not in branch for branch in schema["allOf"])
    validator = Draft202012Validator(schema)
    assert not validator.is_valid({"kind": "x", "other": 1})  # `then` still applies
    assert validator.is_valid({"kind": "x", "y": "ok", "other": 1})


def test_args_schema_for_keeps_explicit_additional_properties():
    own = {
        "type": "object",
        "properties": {
            "q": {"type": "string"},
            "meta": {"type": "object", "properties": {"a": {}}, "additionalProperties": True},
        },
        "additionalProperties": True,
    }
    schema = args_schema_for(_dict_tool(own))
    assert schema["additionalProperties"] is True
    assert schema["properties"]["meta"]["additionalProperties"] is True


def test_args_schema_for_closes_nested_objects():
    obj = {"type": "object", "properties": {"a": {"type": "string"}}}
    own = {
        "type": "object",
        "properties": {
            "items": {"type": "array", "items": copy.deepcopy(obj)},
            "any": {"anyOf": [copy.deepcopy(obj), {"type": "null"}]},
            "one": {"oneOf": [copy.deepcopy(obj)]},
            "all": {"allOf": [copy.deepcopy(obj)]},
            "free": {"type": "object"},  # no properties: a free-form dict stays open
        },
        "definitions": {"D": copy.deepcopy(obj)},
    }
    p = args_schema_for(_dict_tool(own))["properties"]
    assert p["items"]["items"]["additionalProperties"] is False
    assert p["any"]["anyOf"][0]["additionalProperties"] is False
    assert p["one"]["oneOf"][0]["additionalProperties"] is False
    assert "additionalProperties" not in p["all"]["allOf"][0]  # allOf branches stay open
    assert "additionalProperties" not in p["free"]
    assert args_schema_for(_dict_tool(own))["definitions"]["D"]["additionalProperties"] is False


@pytest.mark.parametrize(
    "where",
    [
        {"properties": {"q": {"$ref": "https://example.invalid/s.json"}}},
        {"properties": {"q": {"$dynamicRef": "https://example.invalid/s.json#x"}}},
        {"properties": {"q": {"$recursiveRef": "other.json"}}},
        {"$defs": {"D": {"$id": "https://example.invalid/d.json"}}, "properties": {"q": {"$ref": "#/$defs/D"}}},
    ],
)
def test_args_schema_for_rejects_non_local_refs_and_ids(where):
    secret_marker = "example.invalid"
    with pytest.raises(ValueError) as err:
        args_schema_for(_dict_tool({"type": "object", **where}))
    assert "`remote_thing`" in str(err.value)
    assert secret_marker not in str(err.value)  # a pointer, not the value


def test_args_schema_for_ref_shaped_names_and_data_are_not_refs():
    own = {
        "type": "object",
        "properties": {
            "$ref": {"type": "string", "default": "https://example.invalid/x"},
            "opts": {
                "type": "object",
                "default": {"$ref": "https://example.invalid/y"},
                "enum": [{"$ref": "http://a"}],
                "const": {"$id": "http://b"},
                "examples": [{"$ref": "c"}],
            },
        },
        "$defs": {"$ref": {"type": "string"}},
    }
    schema = args_schema_for(_dict_tool(own))
    assert "$ref" in schema["properties"]
    # Data under default/enum/const/examples is copied as is, not closed.
    assert schema["properties"]["opts"]["default"] == {"$ref": "https://example.invalid/y"}


def test_args_schema_for_error_pointer_names_the_location():
    own = {"type": "object", "properties": {"a/b": {"items": [{"$ref": "http://x"}]}}}
    with pytest.raises(ValueError, match=r"at /properties/a~1b/items/0 "):
        args_schema_for(_dict_tool(own))


def test_args_schema_for_rejects_non_object_and_unknown_schemas():
    with pytest.raises(ValueError, match="not an object schema"):
        args_schema_for(_dict_tool({"type": "string"}))
    with pytest.raises(TypeError, match="`odd`"):
        args_schema_for(SimpleNamespace(name="odd", tool_call_schema=42))


def test_args_schema_for_returns_fresh_copy():
    first = args_schema_for(deploy_like)
    first["properties"]["project"]["type"] = "integer"
    first["additionalProperties"] = True
    second = args_schema_for(deploy_like)
    assert second["properties"]["project"]["type"] == "string"
    assert second["additionalProperties"] is False
    assert second is not first


# The profile path: INTERRUPT_ON -> approval_args_schemas -> ToolApprovalHandler.
DERIVED_HANDLER = ToolApprovalHandler(
    args_schemas=approval_args_schemas(
        {"deploy": {"allowed_decisions": ALL, "args_schema": args_schema_for(deploy_like)}}
    )
)
CALL = {"project": "OPS", "labels": ["a"], "inner": {"key": "k", "count": 1}, "priority": 2}


def derived_opened() -> AGUIInterrupt:
    return opened(args=CALL, handler=DERIVED_HANDLER)


def runs(args: dict[str, Any]) -> None:
    """The tool accepts what the reviewer approved, with nothing dropped."""
    validated = cast(type[BaseModel], deploy_like.tool_call_schema).model_validate(args)
    assert validated.model_dump(exclude_unset=True, mode="json") == args


@pytest.mark.parametrize(
    ("args", "fragments"),
    [
        ({**CALL, "bogus": 1}, ("unexpected argument(s): bogus",)),
        ({**CALL, "runtime": {}}, ("unexpected argument(s): runtime",)),
        ({**CALL, "tool_call_id": "x"}, ("unexpected argument(s): tool_call_id",)),
        ({**CALL, "priority": "high"}, ("priority fails the schema's `type` rule",)),
        ({k: v for k, v in CALL.items() if k != "project"}, ("`required` rule",)),
        ({**CALL, "inner": {"key": "k", "foo": 1}}, ("inner fails the schema's",)),
        ({**CALL, "inner": {"count": 2}}, ("inner fails the schema's",)),
    ],
)
def test_handler_with_derived_schema_rejects(args, fragments):
    interrupt = derived_opened()
    assert interrupt.metadata is not None and interrupt.metadata["args_schema"] == args_schema_for(deploy_like)
    assert_rejected(decide(interrupt, {"approved": True, "args": args}), *fragments)


@pytest.mark.parametrize(
    "args",
    [
        {**CALL, "project": "INFRA", "priority": 1},  # a real edit
        {"project": "OPS"},  # optional args left out
        {**CALL, "inner": None},  # the optional nested model cleared (anyOf null)
    ],
)
def test_handler_with_derived_schema_accepts_and_the_tool_runs_it(args):
    decision = decide(derived_opened(), {"approved": True, "args": args})
    assert decision == {"type": "edit", "edited_action": {"name": "deploy", "args": args}}
    runs(args)


def test_handler_with_derived_schema_unchanged_edit_is_approved():
    decision = decide(derived_opened(), {"approved": True, "args": copy.deepcopy(CALL)})
    assert decision == {"type": "approve"}
    runs(CALL)
    # On an edit-only gate the unchanged call is an edit, and it passes the derived schema.
    interrupt = opened(["edit", "reject"], args=CALL, handler=DERIVED_HANDLER)
    assert decide(interrupt, {"approved": True, "args": copy.deepcopy(CALL)})["type"] == "edit"


def test_handler_with_derived_schema_from_a_runtime_tool():
    handler = ToolApprovalHandler({"deploy": args_schema_for(create_thing)})
    interrupt = opened(args={"project": "P", "summary": "s"}, handler=handler)
    assert (
        decide(interrupt, {"approved": True, "args": {"project": "P", "summary": "t", "priority": 1}})["type"] == "edit"
    )
    assert_rejected(
        decide(interrupt, {"approved": True, "args": {"project": "P", "summary": "t", "runtime": 1}}),
        "unexpected argument(s): runtime",
    )
