"""Check the DataRobot at DATAROBOT_ENDPOINT against the API contract in contract.toml.

    uv run --no-project infra/contract.py

`task start` (so `dr start`) runs it before `task install`, and the stack (`__main__.py`) on every
`pulumi up`. Silent and exit 0 when DataRobot has everything; otherwise it names each gap and exits
1. Standard library only, so it runs before `task install`. docs/reference/api-contract.md explains
the contract.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CONTRACT = HERE / "contract.toml"
MANIFEST = HERE.parent / ".datarobot.yaml"

# (method, path relative to the endpoint, JSON body or None) -> (status, parsed JSON or None).
Fetch = Callable[[str, str, Any], tuple[int, Any]]


def http_fetch(endpoint: str, token: str, timeout: float = 15.0) -> Fetch:
    def fetch(method: str, path: str, body: Any = None) -> tuple[int, Any]:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(f"{endpoint.rstrip('/')}/{path}", data=data, method=method)
        request.add_header("Authorization", f"Bearer {token}")
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status, raw = response.status, response.read()
        except urllib.error.HTTPError as exc:
            status, raw = exc.code, exc.read()
        try:
            return status, json.loads(raw)
        except ValueError:
            return status, None

    return fetch


def artifact_type(manifest: str) -> str | None:
    """``artifact.type`` in .datarobot.yaml, read without a YAML parser (the stdlib has none)."""
    inside = False
    for line in manifest.splitlines():
        if re.match(r"^\S", line):
            inside = line.rstrip() == "artifact:"
        elif inside and (m := re.match(r"^  type:\s*([\w-]+)", line)):
            return str(m.group(1))
    return None


def applies(entry: Mapping[str, Any], env: Mapping[str, str], kind: str | None) -> bool:
    """Whether a contract entry's conditions hold for this checkout."""
    plugins = {p.strip() for p in env.get("PLUGINS", "").split(",")}
    if "plugin" in entry and entry["plugin"] not in plugins:
        return False
    if "unless_env" in entry and env.get(entry["unless_env"]):
        return False
    return "artifact_type" not in entry or bool(entry["artifact_type"] == kind)


def normalise(path: str) -> str:
    return re.sub(r"\{[^}]*\}", "{}", path)


def _resolve(spec: Mapping[str, Any], schema: Mapping[str, Any]) -> Mapping[str, Any]:
    while "$ref" in schema:
        node: Any = spec
        for part in schema["$ref"].removeprefix("#/").split("/"):
            node = node[part]
        schema = node
    return schema


def body_fields(spec: Mapping[str, Any], schema: Mapping[str, Any]) -> set[str]:
    """Top-level property names of a request body schema, through $ref, allOf, anyOf and oneOf."""
    schema = _resolve(spec, schema)
    names: set[str] = set(schema.get("properties", {}))
    for key in ("allOf", "anyOf", "oneOf"):
        for part in schema.get(key, []):
            names |= body_fields(spec, part)
    return names


def check_spec(entry: Mapping[str, Any], fetch: Fetch, env: Mapping[str, str], kind: str | None) -> list[str]:
    name = entry["name"]
    status, spec = fetch("GET", entry["url"], None)
    if status != 200 or not isinstance(spec, dict):
        return [f"{name}: no API spec at {entry['url']} (HTTP {status}), so the service is missing or unreachable"]
    paths = {normalise(p): item for p, item in spec.get("paths", {}).items()}
    gaps: list[str] = []
    for op in entry.get("operations", []):
        if not applies(op, env, kind):
            continue
        label = f"{name}: {op['method']} {op['path']}"
        item = paths.get(normalise(op["path"]), {})
        operation = item.get(op["method"].lower())
        if operation is None:
            gaps.append(f"{label} is missing")
            continue
        params = [_resolve(spec, p) for p in [*item.get("parameters", []), *operation.get("parameters", [])]]
        query = {p.get("name") for p in params if p.get("in") == "query"}
        gaps += [f"{label} has no query parameter {q}" for q in op.get("query", []) if q not in query]
        if wanted := op.get("body", []):
            schema = operation.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema")
            fields = body_fields(spec, schema) if schema else set()
            gaps += [f"{label} has no body field {f}" for f in wanted if f not in fields]
    return gaps


def check_route(entry: Mapping[str, Any], fetch: Fetch) -> list[str]:
    status, _ = fetch("GET", entry["path"], None)
    where = f"{entry['name']} ({entry['path'].split('?')[0]})"
    if 200 <= status < 300:
        return []
    if status == 404:
        return [f"{where} is missing (HTTP 404)"]
    if status in (401, 403):
        return [f"{where} refused the token (HTTP {status}): a missing permission or feature flag"]
    return [f"{where} answered HTTP {status}"]


def check_entitlements(names: list[str], fetch: Fetch) -> list[str]:
    """DataRobot answers an unknown flag name with a 422 naming it, then only the rest are evaluated."""
    if not names:
        return []
    gaps: list[str] = []
    status, body = fetch("POST", "entitlements/evaluate/", {"entitlements": [{"name": n} for n in names]})
    if status == 422 and isinstance(body, dict) and isinstance(body.get("errors"), dict):
        unknown = set(body["errors"].values()) & set(names)
        gaps += [f"feature flag {n} does not exist on this DataRobot" for n in names if n in unknown]
        names = [n for n in names if n not in unknown]
        if not names:
            return gaps
        status, body = fetch("POST", "entitlements/evaluate/", {"entitlements": [{"name": n} for n in names]})
    if status != 200 or not isinstance(body, dict):
        return [*gaps, f"could not evaluate feature flags {', '.join(names)} (HTTP {status})"]
    values = {e.get("name"): e.get("value") for e in body.get("entitlements", [])}
    return gaps + [f"feature flag {n} is off for this user" for n in names if values.get(n) is not True]


def check(contract: Mapping[str, Any], fetch: Fetch, env: Mapping[str, str], kind: str | None) -> list[str]:
    """Every gap between the contract and the DataRobot behind ``fetch``; empty when it meets it."""
    gaps: list[str] = []
    for spec in contract.get("spec", []):
        if applies(spec, env, kind):
            gaps += check_spec(spec, fetch, env, kind)
    for route in contract.get("route", []):
        if applies(route, env, kind):
            gaps += check_route(route, fetch)
    flags = [e["name"] for e in contract.get("entitlement", []) if applies(e, env, kind)]
    return gaps + check_entitlements(flags, fetch)


def problems(env: Mapping[str, str] = os.environ, fetch: Fetch | None = None) -> str | None:
    """What to tell the user when DataRobot falls short of the contract; None when it meets it."""
    contract = tomllib.loads(CONTRACT.read_text())
    endpoint, token = env.get("DATAROBOT_ENDPOINT", ""), env.get("DATAROBOT_API_TOKEN", "")
    if fetch is None:
        if not endpoint or not token:
            return "API contract: DATAROBOT_ENDPOINT and DATAROBOT_API_TOKEN must be set (`dr auth login`, then `dr dotenv setup`)."
        fetch = http_fetch(endpoint, token)
    kind = artifact_type(MANIFEST.read_text()) if MANIFEST.exists() else None
    try:
        gaps = check(contract, fetch, env, kind)
    except OSError as exc:  # URLError and timeouts: nothing after this step would work either
        return f"API contract: could not reach DataRobot at {endpoint}: {exc}"
    if not gaps:
        return None
    return "\n".join(
        [
            f"The DataRobot at {endpoint} lacks parts of the API this template needs",
            f"(infra/contract.toml, contract {contract['version']}):",
            *(f"  - {gap}" for gap in gaps),
            "Use a DataRobot release that has them, or ask your admin to turn the flags on.",
            "See docs/reference/api-contract.md.",
        ]
    )


def main(env: Mapping[str, str] = os.environ, fetch: Fetch | None = None) -> int:
    if message := problems(env, fetch):
        print(message)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
