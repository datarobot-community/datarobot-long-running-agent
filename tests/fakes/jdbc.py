"""A fake of DataRobot's pass-through JDBC routes (``/jdbcDataPreview/``, ``/jdbcExecution/``)
as an ``httpx.MockTransport``, following the contract in the connectivity skill's API reference.

Every request is recorded (``requests``: route, headers, body). By default a preview answers
``rows`` (capped at ``maxRows``) and an execute ``{"message": "OK"}``. ``accept(parameters)``
decides whether the login works (default: always); a refused login is the 403 the platform
returns for bad database credentials. ``script(route, *responses)`` queues one-off responses.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

PREVIEW, EXECUTE = "/jdbcDataPreview/", "/jdbcExecution/"
AUTH_403 = {
    "message": "You do not have the required permissions. Details: FATAL: password authentication failed for user"
}
GRANT_403 = {
    "message": "You do not have the required permissions. Details: SQL [select 1]; ERROR: permission denied for schema s"
}
COLUMNS = ["id", "name", "active"]
SCHEMA = [
    {"name": "id", "dataType": "INTEGER", "precision": "10", "scale": "0", "dataTypeInt": 4},
    {"name": "name", "dataType": "VARCHAR", "precision": "255", "scale": "0", "dataTypeInt": 12},
    {"name": "active", "dataType": "BOOLEAN", "precision": "1", "scale": "0", "dataTypeInt": 16},
]


def row(i: int) -> list[str | None]:
    return [str(i), f"name-{i}" if i % 7 else None, "True" if i % 2 else "False"]


@dataclass
class FakeJdbcRoutes:
    rows: int = 3
    accept: Callable[[dict[str, Any]], bool] = lambda parameters: True
    requests: list[dict[str, Any]] = field(default_factory=list)
    queued: dict[str, list[httpx.Response]] = field(default_factory=lambda: {PREVIEW: [], EXECUTE: []})
    count_answer: int = 7  # what a COUNT(*) AS n preview returns

    def __post_init__(self) -> None:
        self.transport = httpx.MockTransport(self.handle)

    def script(self, route: str, *responses: httpx.Response) -> None:
        self.queued[route].extend(responses)

    def calls(self, route: str | None = None) -> list[dict[str, Any]]:
        return [r for r in self.requests if route is None or r["route"] == route]

    def handle(self, request: httpx.Request) -> httpx.Response:
        route = request.url.path[request.url.path.rindex("/jdbc") :]
        body = json.loads(request.content)
        self.requests.append({"route": route, "headers": dict(request.headers), "body": body})
        if self.queued.get(route):
            return self.queued[route].pop(0)
        if not self.accept(body.get("parameters") or {}):
            return httpx.Response(403, json=AUTH_403)
        if route == EXECUTE:
            if "maxRows" in body:
                return httpx.Response(422, json={"message": "maxRows is not allowed key"})
            return httpx.Response(200, json={"message": "OK"})
        if "COUNT(*) AS n" in body["sql"]:
            return httpx.Response(
                200,
                json={
                    "columns": ["n"],
                    "records": [[str(self.count_answer)]],
                    "resultSchema": [{"name": "n", "dataType": "BIGINT"}],
                },
            )
        records = [row(i) for i in range(1, min(self.rows, body.get("maxRows", 1000)) + 1)]
        return httpx.Response(200, json={"columns": COLUMNS, "records": records, "resultSchema": SCHEMA})
