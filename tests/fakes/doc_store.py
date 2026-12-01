"""An in-memory ``core.storage.DocStore`` for tests that build a graph without the Memory Service."""

from __future__ import annotations

from typing import Any


class DictDocStore:
    def __init__(self) -> None:
        self.docs: dict[tuple[str, str, str], dict[str, Any]] = {}

    async def get(self, namespace: str, scope: str, doc_id: str) -> dict[str, Any] | None:
        return self.docs.get((namespace, scope, doc_id))

    async def put(self, namespace: str, scope: str, doc_id: str, data: dict[str, Any]) -> None:
        self.docs[(namespace, scope, doc_id)] = data

    async def delete(self, namespace: str, scope: str, doc_id: str) -> None:
        self.docs.pop((namespace, scope, doc_id), None)
