"""infra/contract.py (the API contract check of `task start` and the stack) against a fake DataRobot."""

from __future__ import annotations

import re
import tomllib
from typing import Any

import pytest
from contract import CONTRACT, applies, artifact_type, check, main, problems

REAL = tomllib.loads(CONTRACT.read_text())
ALL_ON = {"PLUGINS": "mem0,a2a,oauth"}


class FakeDataRobot:
    """Answers like DataRobot did on 2026-12-07: a FastAPI spec for the Memory Service, list
    routes, and an entitlements API that 422s on unknown flag names (naming them in ``errors``)."""

    def __init__(self, contract: dict[str, Any]) -> None:
        # A spec with every operation the contract lists, its body behind a $ref and an allOf.
        self.specs: dict[str, dict[str, Any]] = {}
        for entry in contract.get("spec", []):
            paths: dict[str, Any] = {}
            schemas: dict[str, Any] = {}
            for i, op in enumerate(entry["operations"]):
                path = op["path"].replace("{", "{x_")  # other parameter names than the contract's
                operation: dict[str, Any] = {
                    "parameters": [{"name": q, "in": "query"} for q in op.get("query", [])],
                }
                if op.get("body"):
                    schemas[f"B{i}"] = {"allOf": [{"properties": {f: {} for f in op["body"]}}]}
                    ref = {"$ref": f"#/components/schemas/B{i}"}
                    operation["requestBody"] = {"content": {"application/json": {"schema": ref}}}
                paths.setdefault(path, {})[op["method"].lower()] = operation
            self.specs[entry["url"]] = {"paths": paths, "components": {"schemas": schemas}}
        self.routes = {r["path"]: 200 for r in contract.get("route", [])}
        self.flags = {e["name"]: True for e in contract.get("entitlement", [])}
        self.calls: list[tuple[str, str]] = []

    def __call__(self, method: str, path: str, body: Any = None) -> tuple[int, Any]:
        self.calls.append((method, path))
        if path in self.specs:
            return 200, self.specs[path]
        if path in self.routes:
            return self.routes[path], {}
        if path == "entitlements/evaluate/":
            names = [e["name"] for e in body["entitlements"]]
            unknown = {f"entitlements[{i}].name": n for i, n in enumerate(names) if n not in self.flags}
            if unknown:
                return 422, {"message": "Invalid entitlement names were provided", "errors": unknown}
            return 200, {"entitlements": [{"name": n, "value": self.flags[n]} for n in names]}
        return 404, {"message": "Not Found"}


def memory_op(fake: FakeDataRobot, method: str, path: str) -> dict[str, Any]:
    return fake.specs["memory/openapi.json"]["paths"][path.replace("{", "{x_")][method.lower()]


def test_the_shipped_contract_passes_silently_against_a_datarobot_that_meets_it():
    fake = FakeDataRobot(REAL)
    assert check(REAL, fake, ALL_ON, "agent") == []


def test_a_missing_operation_is_named():
    fake = FakeDataRobot(REAL)
    del fake.specs["memory/openapi.json"]["paths"]["/{x_space}/sessions/{x_session}/events/batch/"]["patch"]
    assert check(REAL, fake, {}, "service") == [
        "Agentic Memory Service: PATCH /{space}/sessions/{session}/events/batch/ is missing"
    ]


def test_a_missing_query_parameter_and_body_field_are_named():
    fake = FakeDataRobot(REAL)
    memory_op(fake, "GET", "/{space}/sessions/")["parameters"] = [{"name": "offset", "in": "query"}]
    schemas = fake.specs["memory/openapi.json"]["components"]["schemas"]
    post = memory_op(fake, "POST", "/{space}/sessions/")["requestBody"]["content"]["application/json"]["schema"]
    schemas[post["$ref"].rsplit("/", 1)[1]] = {"properties": {"participants": {}, "description": {}, "metadata": {}}}
    assert check(REAL, fake, {}, "service") == [
        "Agentic Memory Service: POST /{space}/sessions/ has no body field deduplicationKey",
        "Agentic Memory Service: POST /{space}/sessions/ has no body field lifecycleStrategies",
        "Agentic Memory Service: GET /{space}/sessions/ has no query parameter limit",
        "Agentic Memory Service: GET /{space}/sessions/ has no query parameter description",
        "Agentic Memory Service: GET /{space}/sessions/ has no query parameter deduplicationKey",
    ]


def test_no_spec_means_the_service_is_missing():
    fake = FakeDataRobot(REAL)
    del fake.specs["memory/openapi.json"]
    assert check(REAL, fake, {}, "service") == [
        "Agentic Memory Service: no API spec at memory/openapi.json (HTTP 404), so the service is missing or unreachable"
    ]


@pytest.mark.parametrize(
    ("status", "gap"),
    [
        (404, "Workload API (workloads/) is missing (HTTP 404)"),
        (403, "Workload API (workloads/) refused the token (HTTP 403): a missing permission or feature flag"),
        (500, "Workload API (workloads/) answered HTTP 500"),
    ],
)
def test_a_route_that_does_not_answer_2xx_is_named(status, gap):
    fake = FakeDataRobot(REAL)
    fake.routes["workloads/?limit=1"] = status
    assert check(REAL, fake, {}, "service") == [gap]


def test_an_unknown_flag_and_a_flag_that_is_off_are_both_named():
    fake = FakeDataRobot(REAL)
    del fake.flags["ENABLE_AGENTIC_MEMORY_API"]
    fake.flags["ENABLE_WORKLOAD_API_AGENT"] = False
    assert check(REAL, fake, ALL_ON, "agent") == [
        "feature flag ENABLE_AGENTIC_MEMORY_API does not exist on this DataRobot",
        "feature flag ENABLE_WORKLOAD_API_AGENT is off for this user",
    ]


def test_conditional_entries_are_skipped_when_their_condition_does_not_hold():
    fake = FakeDataRobot(REAL)
    check(REAL, fake, {"LLM_WORKLOAD_ID": "abc"}, "service")
    assert ("GET", "genai/llmgw/catalog/?limit=1") not in fake.calls
    assert ("GET", "externalOAuth/providers/") not in fake.calls  # no oauth
    assert ("POST", "entitlements/evaluate/") not in fake.calls  # no mem0, a service artifact
    assert not applies({"plugin": "mem0"}, {"PLUGINS": "a2a, guardrails"}, None)
    assert applies({"plugin": "mem0"}, {"PLUGINS": "a2a, mem0"}, None)
    assert not applies({"artifact_type": "agent"}, {}, "service")


def test_artifact_type_reads_the_artifact_block_only():
    manifest = "name: x\nartifact:\n  name: x\n  type: agent\n  spec:\n    type: other\nimportance: low\n"
    assert artifact_type(manifest) == "agent"
    assert artifact_type("artifact:\n  name: x\nother:\n  type: agent\n") is None


def test_main_prints_every_gap_and_exits_1(capsys):
    fake = FakeDataRobot(REAL)
    fake.routes["useCases/?limit=1"] = 404
    env = {"DATAROBOT_ENDPOINT": "https://dr.example/api/v2"}
    assert main(env, fake) == 1
    out = capsys.readouterr().out
    assert "The DataRobot at https://dr.example/api/v2 lacks" in out
    assert f"contract {REAL['version']}" in out
    assert "  - Use cases (useCases/) is missing (HTTP 404)" in out


def test_main_is_silent_when_the_contract_holds(capsys):
    assert main({}, FakeDataRobot(REAL)) == 0
    assert capsys.readouterr().out == ""
    assert problems({}, FakeDataRobot(REAL)) is None


def test_main_without_credentials_says_what_to_set(capsys):
    assert main({}) == 1
    assert "DATAROBOT_ENDPOINT and DATAROBOT_API_TOKEN must be set" in capsys.readouterr().out


def test_main_reports_an_unreachable_datarobot(capsys):
    def down(method: str, path: str, body: Any = None) -> tuple[int, Any]:
        raise OSError("connection refused")

    assert main({"DATAROBOT_ENDPOINT": "https://dr.example/api/v2"}, down) == 1
    assert "could not reach DataRobot at https://dr.example/api/v2" in capsys.readouterr().out


def test_the_contract_version_is_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+", REAL["version"])
