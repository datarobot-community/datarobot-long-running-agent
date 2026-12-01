"""LangGraph interrupt <-> AG-UI interrupt mapping, extensible by interrupt kind.

A LangGraph interrupt reaches the browser as one or more AG-UI interrupts, and the browser's
answers come back as ``RunAgentInput.resume[]``. By default (``ag-ui-langgraph``) a dict
interrupt value becomes one AG-UI interrupt whose ``reason`` is the value's ``reason`` key and
whose id is the LangGraph interrupt id; the answer payload is passed back unchanged. So a plugin
that raises ``interrupt({"reason": "...", ...})`` needs no backend handler, only a frontend
renderer for that reason.

An ``InterruptHandler`` is for interrupts whose shape doesn't map one-to-one, such as LangChain's
``HumanInTheLoopMiddleware``, which asks about several tool calls in one interrupt. Handlers are
registered by plugins (``AgentPlugin.interrupt_handlers``) and applied by ``agui.AgentAdapter``.
The frontend has the matching registry: renderers by ``reason`` in ``src/plugins.ts``.
"""

from __future__ import annotations

import copy
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Protocol, override

from ag_ui.core import Interrupt as AGUIInterrupt
from jsonschema import Draft202012Validator
from langchain.agents.middleware import AgentMiddleware
from pydantic import BaseModel
from referencing import Registry

# Where HumanInTheLoopMiddleware keeps edit decisions (tool call id -> {name, args}) for its
# wrap_tool_call; private to LangChain, so read defensively.
EDITED_TOOL_CALLS_KEY = "hitl_edited_tool_calls"


class InterruptHandler(Protocol):
    reason: str

    def matches(self, value: Any) -> bool:
        """Whether this handler owns a LangGraph interrupt with this value."""

    def to_agui(self, lg_interrupt: Any) -> list[AGUIInterrupt]:
        """AG-UI interrupts to show for one LangGraph interrupt (all with ``reason``)."""

    def to_resume(self, interrupts: list[AGUIInterrupt], answers: dict[str, Any]) -> dict[str, Any]:
        """Resume values keyed by LangGraph interrupt id, from this handler's open interrupts
        and the browser's resume entries (keyed by AG-UI interrupt id; missing = unanswered)."""


class ToolApprovalHandler:
    """``HumanInTheLoopMiddleware`` requests as one AG-UI interrupt per tool call.

    The middleware raises a single LangGraph interrupt holding every tool call that needs
    review, and resumes with ``{"decisions": [...]}`` in the same order. Here each action
    becomes its own AG-UI interrupt (id ``<langgraph id>:<index>``) answered with
    ``{"approved": bool, "reason"?: str, "args"?: object}``, and the answers are folded back
    into one decisions list per LangGraph interrupt.

    The metadata carries the exact call (``action``), the policy's ``allowed_decisions`` and,
    when known, its ``args_schema``: from the request's review config, or else from
    ``args_schemas`` (tool name -> schema; LangChain drops ``args_schema`` from
    ``InterruptOnConfig``, so the composition root passes the profile's here).

    An answer becomes a decision like this, checked against that server-side metadata, never
    against anything else the client sends:

    * not approved (or cancelled): ``reject``, with the reason as its message;
    * approved without ``args``: ``approve`` (an ``edit`` with the call's own args when the
      policy lists ``edit`` but not ``approve``);
    * approved with ``args`` equal to the call's: ``approve``;
    * approved with other ``args``: ``edit`` with ``edited_action = {name: <the call's tool>,
      args}`` when the policy allows ``edit`` and the args are an object that passes
      ``args_schema`` (or, without one, names no argument the call didn't have). The tool name
      is always the original one. Anything else (edits not allowed, args not an object, a
      schema failure, missing metadata) is a ``reject`` with a reason: an edit the server can't
      apply never runs the original call instead.

    Every decision is one the policy lists: a refusal on a gate without ``reject`` raises
    ``ApprovalAnswerRefused`` before the graph resumes (HITL would raise after it).

    A plugin that raises its own HITL-shaped request and lists ``edit`` in its
    ``review_configs`` must handle ``{"type": "edit", "edited_action": ...}`` itself. Answers
    and their arguments are never logged: a reviewer may paste a secret into an edit.
    """

    reason = "tool_approval"
    _schema = {
        "type": "object",
        "properties": {"approved": {"type": "boolean"}, "reason": {"type": "string"}, "args": {"type": "object"}},
        "required": ["approved"],
    }

    def __init__(self, args_schemas: Mapping[str, dict[str, Any]] | None = None) -> None:
        self._args_schemas = dict(args_schemas or {})

    def matches(self, value: Any) -> bool:
        return isinstance(value, dict) and isinstance(value.get("action_requests"), list)

    def to_agui(self, lg_interrupt: Any) -> list[AGUIInterrupt]:
        value = lg_interrupt.value
        configs = {c.get("action_name"): c for c in value.get("review_configs") or []}
        interrupts = []
        for index, action in enumerate(value["action_requests"]):
            name = action.get("name")
            config = configs.get(name) or {}
            metadata: dict[str, Any] = {
                "langgraph": {"interrupt_id": lg_interrupt.id, "index": index},
                "action": {"name": name, "args": action.get("args")},
                "allowed_decisions": config.get("allowed_decisions"),
            }
            # The request's own schema wins; the profile's is keyed by bare tool name.
            schema = config.get("args_schema")
            if not isinstance(schema, dict):
                schema = self._args_schemas.get(name)
            if isinstance(schema, dict):
                metadata["args_schema"] = schema
            interrupts.append(
                AGUIInterrupt(
                    id=f"{lg_interrupt.id}:{index}",
                    reason=self.reason,
                    message=action.get("description") or f"Approve {name}?",
                    response_schema=self._schema,
                    metadata=metadata,
                )
            )
        return interrupts

    def to_resume(self, interrupts: list[AGUIInterrupt], answers: dict[str, Any]) -> dict[str, Any]:
        resume: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for interrupt in interrupts:
            entry = answers.get(interrupt.id)
            payload = entry.payload if entry is not None and entry.status == "resolved" else None
            lg_id = (interrupt.metadata or {})["langgraph"]["interrupt_id"]
            resume.setdefault(lg_id, {"decisions": []})["decisions"].append(self._decision(interrupt, payload))
        return resume

    @staticmethod
    def _decision(interrupt: AGUIInterrupt, payload: Any) -> dict[str, Any]:
        metadata = interrupt.metadata if isinstance(interrupt.metadata, dict) else {}
        allowed = metadata.get("allowed_decisions")
        allowed = allowed if isinstance(allowed, list) else None
        decision = _answer_decision(metadata, allowed, payload)
        # HITL raises on a decision type its policy doesn't list, after the graph resumed. A
        # refusal the policy can't express is refused here instead, before resuming: the run
        # ends with this error and the approval stays pending for another answer.
        if decision["type"] == "reject" and allowed is not None and "reject" not in allowed:
            action = metadata.get("action")
            name = action.get("name") if isinstance(action, dict) else None
            why = decision.get("message") if decision.get("server") else None
            raise ApprovalAnswerRefused(
                f"`{name}` can't be declined (its policy allows only {', '.join(map(str, allowed))})"
                + (f": {why}" if why else "")
                + ". Answer the approval again."
            )
        decision.pop("server", None)
        return decision


class ApprovalAnswerRefused(ValueError):
    """An approval answer the policy can't express as a decision (a refusal on a gate without
    ``reject``). Raised before resuming, so the interrupt stays pending. The message holds
    only server-side text (tool name, policy, a reason naming keys), never the reviewer's."""


def _answer_decision(metadata: dict[str, Any], allowed: list[Any] | None, payload: Any) -> dict[str, Any]:
    """The HITL decision for one answer, before the ``reject`` check in ``_decision``.

    A server-composed rejection carries ``server: True`` (popped before resuming)."""
    if not isinstance(payload, dict) or not payload.get("approved"):
        decision: dict[str, Any] = {"type": "reject"}
        if isinstance(payload, dict) and payload.get("reason"):
            decision["message"] = str(payload["reason"])
        return decision
    args = payload.get("args")
    if args is None and (allowed is None or "approve" in allowed):
        return {"type": "approve"}

    action = metadata.get("action")
    name = action.get("name") if isinstance(action, dict) else None
    if not isinstance(action, dict) or not isinstance(name, str) or not name or allowed is None:
        return _reject(
            "The approval request is missing its tool call details, so the reviewer's edit "
            "couldn't be applied and the call was not run."
        )
    original = action.get("args")
    if args is None:
        # Approved unchanged on a gate without ``approve``: the same call, as an edit.
        args = original
    if not isinstance(args, dict):
        return _reject(f"The reviewer's edited arguments weren't a JSON object, so `{name}` was not run.")
    if args == original:
        if "approve" in allowed:
            return {"type": "approve"}
    elif "edit" not in allowed:
        return _reject(f"Edits aren't allowed for `{name}`; the call was not run.")
    if "edit" not in allowed:
        return _reject(f"`{name}` can't be approved here; the call was not run.")
    if problem := _args_problem(args, original, metadata.get("args_schema")):
        return _reject(f"The reviewer's edited arguments for `{name}` were refused ({problem}); the call was not run.")
    return {"type": "edit", "edited_action": {"name": name, "args": args}}


def _reject(message: str) -> dict[str, Any]:
    return {"type": "reject", "message": message, "server": True}


_NO_REMOTE_REFS: Registry = Registry()


def _args_problem(args: dict[str, Any], original: Any, schema: Any) -> str | None:
    """Why ``args`` can't replace the call's ``original`` args, or None.

    Only argument names the call already had, or that the schema declares, are accepted, so a
    reviewer can't add a key that collides with an injected tool parameter (``runtime``,
    ``state``, ...). The reason names keys and schema keywords, never values."""
    known = set(original) if isinstance(original, dict) else set()
    if isinstance(schema, dict) and isinstance(schema.get("properties"), dict):
        known |= set(schema["properties"])
    if unknown := sorted(str(k) for k in args if k not in known):
        return "unexpected argument(s): " + ", ".join(unknown[:5])
    if not isinstance(schema, dict):
        return None
    try:
        # Regex keywords are dropped: Python's re can backtrack catastrophically on a pattern a
        # remote (A2A) supplies, on the event loop. The tool (or the remote) validates again.
        schema = _without_patterns(schema)
        Draft202012Validator.check_schema(schema)
        # An empty registry: only refs inside the schema resolve. jsonschema's default fetches
        # http(s)/file $refs with urlopen, and a schema can come from an A2A remote.
        validator = Draft202012Validator(schema, registry=_NO_REMOTE_REFS)
        errors = sorted(validator.iter_errors(args), key=lambda e: [str(p) for p in e.path])
    except Exception:  # noqa: BLE001 - SchemaError or a validator crash: refuse the edit
        return "the tool's argument schema is invalid"
    if errors:
        error = errors[0]
        where = "/".join(str(p) for p in error.path) or "arguments"
        return f"{where} fails the schema's `{error.validator}` rule"
    return None


def _without_patterns(schema: Any) -> Any:
    """A copy of ``schema`` without the ``pattern``/``patternProperties`` keywords. Names under
    ``properties``/``$defs`` are kept (an argument may be called ``pattern``), and data
    keywords (``enum``, ``const``, ``default``, ``examples``) are copied as they are."""
    if isinstance(schema, list):
        return [_without_patterns(v) for v in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in ("pattern", "patternProperties"):
            continue
        if key in _SCHEMA_MAPS and isinstance(value, dict):
            out[key] = {name: _without_patterns(sub) for name, sub in value.items()}
        elif key in _DATA_KEYWORDS:
            out[key] = value
        else:
            out[key] = _without_patterns(value)
    return out


_SCHEMA_MAPS = frozenset({"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"})
_DATA_KEYWORDS = frozenset({"enum", "const", "default", "examples"})
_REF_KEYWORDS = ("$ref", "$dynamicRef", "$recursiveRef")


def args_schema_for(tool: Any) -> dict[str, Any]:
    """The approval ``args_schema`` for ``tool``, derived from its call schema, so it can't drift.

    Use it in a profile's ``INTERRUPT_ON``::

        INTERRUPT_ON = {"create_thing": {"allowed_decisions": ["approve", "edit", "reject"],
                                         "args_schema": args_schema_for(create_thing)}}

    The schema is LangChain's ``tool.tool_call_schema``: the arguments the model sees and sends.
    Injected parameters (``runtime: ToolRuntime``, ``InjectedState``, ``InjectedStore``,
    ``InjectedToolCallId``, ``InjectedToolArg``) are never in it, which matters: every property
    the schema declares is a key a reviewer may add (``_args_problem``).

    Every object schema that declares ``properties`` and says nothing about
    ``additionalProperties`` (the root, nested models under ``$defs``, ``items``, ``anyOf``, ...;
    not under ``not``/``if``/``contains``/``propertyNames``/``allOf``) is closed with ``additionalProperties: false``: pydantic drops unknown keys silently, so an
    added key would show on the approval card and never be sent. An explicit
    ``additionalProperties`` is kept. Local ``$ref``s stay (the validator resolves them inside the
    schema); a remote ``$ref``/``$dynamicRef``/``$recursiveRef`` or a non-fragment ``$id`` raises
    ``ValueError``. A pydantic field with an alias the model can't validate by name raises too:
    the model is shown the field name, and the tool would ignore it. Errors name the tool and a
    JSON pointer, never schema values. Returns a fresh dict on every call.
    """
    name = getattr(tool, "name", None) or repr(tool)
    schema = tool.tool_call_schema
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        _check_aliases(name, getattr(tool, "args_schema", None), schema)
        out = schema.model_json_schema(mode="validation")
    elif isinstance(schema, Mapping):
        out = copy.deepcopy(dict(schema))
    else:
        raise TypeError(f"`{name}`: tool_call_schema is neither a pydantic model nor a JSON Schema dict")
    if out.get("type", "object") != "object":
        raise ValueError(f"`{name}`: the call schema is not an object schema")
    out.setdefault("properties", {})
    if not out.get("required"):
        out.pop("required", None)
    _close_and_check(out, name, "")
    out.setdefault("additionalProperties", False)
    return out


def _check_aliases(name: str, args_schema: Any, call_schema: type[BaseModel]) -> None:
    """Refuse a model field the model is shown by name but the tool only reads by alias."""
    model = args_schema if isinstance(args_schema, type) and issubclass(args_schema, BaseModel) else call_schema
    config = model.model_config
    if config.get("validate_by_name") or config.get("populate_by_name"):
        return
    for field_name, field in model.model_fields.items():
        if field_name not in call_schema.model_fields:
            continue  # injected
        if field.alias not in (None, field_name) or field.validation_alias not in (None, field_name):
            raise ValueError(
                f"`{name}`: argument `{field_name}` has an alias the tool reads instead of its name; "
                "set validate_by_name=True on the args model or drop the alias"
            )


def _close_and_check(node: Any, name: str, pointer: str, close: bool = True) -> None:
    """Close object schemas and refuse remote refs in place, walking schema positions only
    (names under ``properties``/``$defs`` and data under ``enum``/``default``/... are not schemas).

    Nothing under ``not``/``if``/``contains``/``propertyNames``/``allOf`` is closed: there a
    stricter subschema makes the whole schema looser (an ``if`` that stops matching skips its
    ``then``), or splits one object's properties across branches that would each refuse the
    others'. Refs are still checked there."""
    if isinstance(node, list):
        for index, item in enumerate(node):
            _close_and_check(item, name, f"{pointer}/{index}", close)
        return
    if not isinstance(node, dict):
        return
    for key in _REF_KEYWORDS:
        ref = node.get(key)
        if isinstance(ref, str) and not ref.startswith("#"):
            raise ValueError(f"`{name}`: {key} at {pointer or '/'} is not local to the schema")
    schema_id = node.get("$id")
    if isinstance(schema_id, str) and not schema_id.startswith("#"):
        raise ValueError(f"`{name}`: $id at {pointer or '/'} changes the base URI")
    if close and isinstance(node.get("properties"), dict):
        node.setdefault("additionalProperties", False)
    for key, value in node.items():
        here = f"{pointer}/{_pointer_token(key)}"
        inner = close and key not in _OPEN_KEYWORDS
        if key in _SCHEMA_MAPS and isinstance(value, dict):
            for sub_name, sub in value.items():
                _close_and_check(sub, name, f"{here}/{_pointer_token(sub_name)}", inner)
        elif key not in _DATA_KEYWORDS:
            _close_and_check(value, name, here, inner)


_OPEN_KEYWORDS = frozenset({"not", "if", "contains", "propertyNames", "allOf"})


def _pointer_token(key: Any) -> str:
    return str(key).replace("~", "~0").replace("/", "~1")


def approval_args_schemas(interrupt_on: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Tool name -> ``args_schema`` for the ``interrupt_on`` entries that declare one (a dict).

    Only the main agent's gates: a gate that exists only on a subagent, or one a plugin
    raises, supplies its schema in its own review config."""
    return {
        name: config["args_schema"]
        for name, config in (interrupt_on or {}).items()
        if isinstance(config, Mapping) and isinstance(config.get("args_schema"), dict)
    }


class ApprovalEditMiddleware(AgentMiddleware):
    """Runs every outer ``wrap_tool_call`` on a reviewer's edited arguments.

    ``HumanInTheLoopMiddleware`` keeps the model's own call in the message and swaps in an
    ``edit`` decision's arguments only inside its own ``wrap_tool_call``, which deepagents
    places innermost. Middleware outside it (tracing, credentials, plugins that check a call
    before it runs) would otherwise see, record and vet arguments that never ran. Listed first,
    this applies the same edit (``hitl_edited_tool_calls`` in state, by tool call id) to the
    request everything else sees; HITL then applies it again (a no-op) and adds its notice.
    Only arguments: an edit naming another tool is left to HITL.
    """

    name = "ApprovalEdits"

    @staticmethod
    def _edited(request: Any) -> Any:
        call = request.tool_call
        state = request.state
        edits = state.get(EDITED_TOOL_CALLS_KEY) if isinstance(state, Mapping) else None
        action = edits.get(call.get("id")) if isinstance(edits, Mapping) and call.get("id") else None
        if not isinstance(action, Mapping) or action.get("name") != call.get("name"):
            return request
        if not isinstance(action.get("args"), dict):
            return request
        return request.override(tool_call={**call, "args": action["args"]})

    @override
    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return handler(self._edited(request))

    @override
    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        return await handler(self._edited(request))
