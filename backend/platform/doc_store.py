"""MemoryDocStore: small JSON documents for app features and plugins, in the Memory Service.

A document is a JSON object addressed by ``(namespace, scope, doc_id)``:

* ``namespace`` names the feature that owns it (``"settings"``, ``"oauth"``, ...).
* ``scope`` is whose it is: a user scope (``identity.current_scope()`` or ``Caller.scope``,
  shaped ``"user:<hash>"``) or ``core.credentials.APP_SCOPE`` for documents not tied to a user, such as an
  OAuth flow looked up by its ``state``.
* ``doc_id`` is the document's name within that namespace and scope.

Each document is one ``AppDoc`` session in the app's memory space, with the JSON in session
metadata, so a read is one call. Its range key is a hash of (namespace, scope), so ``list``
is one prefix query, and its dedup key is a hash of all three parts. Hashing keeps the keys
inside the 72-character dedup limit and the case-insensitive range-key match.

Memory Service calls per operation:

==========================  =====================================================
``get``                     1 (list by dedup key)
``put``, new doc            1 (POST)
``put``, existing doc       3 (POST answered 409, GET of the existing doc, PATCH); 2 with ``replace=False``
``patch``, existing doc     2 (get + PATCH)
``patch``, missing doc      2 (get + POST); 2 more (GET, PATCH) if another writer
                            created it in between and the change is merged into theirs;
                            1 (get, no write) if every value in ``changes`` is ``None``
``delete``                  2 (get + DELETE)
``take``                    3 (get + PATCH marking it consumed + DELETE)
``list``                    1 per 100 docs in the namespace + scope
each version-conflict retry 2 more (get + PATCH)
==========================  =====================================================

Rules:

* ``patch`` is a JSON merge patch (RFC 7386): nested objects merge, ``None`` removes a key.
  It is applied to a fresh read on every retry, so concurrent patches never lose a change.
  An optional ``finalize`` callback sees each merged document before it is written, and can
  validate it (raise) or return a cleaned copy (drop stale keys).
* ``delete`` returns what it removed but is not a single-use guarantee: two concurrent
  callers can both get the data back. Use ``take`` for read-once values (OAuth ``state``).
* Encryption is the caller's job: seal secrets (tokens, PKCE verifiers) before storing them.
* ``namespace`` and ``doc_id`` are stored in plain text in the session metadata; ``scope``
  is stored only as a hash, so an app-scope doc that belongs to a user must carry the user
  scope inside its data.
* A document that holds what a user or a tool wrote is made with ``core.storage.content``.
* Documents are small: the service caps session metadata at 16 KiB, so a document whose JSON
  is over ``MAX_DOC_CHARS`` (15,000, non-ASCII escaped) raises ``DocTooLarge``. Documents are
  never split; keep large values (files, transcripts) elsewhere and store a reference.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Any, cast

from datarobot.application_utils.persistence import (
    DRConcurrencyField,
    DRDeduplicationKey,
    DRMemoryNotFoundError,
    DRMemoryVersionConflictError,
    DRRangeKey,
    DRSession,
)

from core.storage import APP_SCOPE  # noqa: F401 - re-exported for callers of this module

from .memory import PATCH_RETRIES, MemoryContext, cas_patch, create_or_adopt, find, short_hash

# The service caps a session's whole metadata at 16384 bytes of JSON, counted with non-ASCII
# characters escaped (measured 2026-10-17). The document is
# measured the same way, with json.dumps' default separators, leaving room for the other
# metadata fields (namespace and doc_id are capped at MAX_NAME_CHARS each).
MAX_DOC_CHARS = 15_000
MAX_NAME_CHARS = 200


class DocTooLarge(ValueError):
    """The document's JSON is over ``MAX_DOC_CHARS``."""


class AppDoc(DRSession):
    __description_prefix__ = "da-app"

    bucket_key: Annotated[str, DRRangeKey]  # short_hash("app", namespace, scope)
    doc_key: Annotated[str, DRDeduplicationKey]  # short_hash("app", namespace, scope, doc_id)
    rev: Annotated[int, DRConcurrencyField] = 0
    namespace: str = ""
    doc_id: str = ""
    data: dict[str, Any] = {}
    updated_at: str = ""
    consumed: bool = False  # set by take(), so only one caller wins
    nonce: str = ""  # see memory.create_or_adopt
    layout_version: int = 0


def bucket_key(namespace: str, scope: str) -> str:
    # The leading "app" keeps these apart from other key families in the space's
    # dedup namespace (thread keys are short_hash(scope, thread_id)).
    return short_hash("app", namespace, scope)


def doc_key(namespace: str, scope: str, doc_id: str) -> str:
    return short_hash("app", namespace, scope, doc_id, length=64)


def _check_part(name: str, value: str) -> None:
    if not isinstance(value, str) or not value or "\x1f" in value or len(value) > MAX_NAME_CHARS:
        raise ValueError(f"{name} must be a non-empty string of at most {MAX_NAME_CHARS} characters without \\x1f")


def _check_json(value: Any, path: str = "$") -> None:
    """Reject what ``json.dumps`` would silently change: non-string keys, tuples, NaN."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path}: object keys must be strings, got {key!r}")
            _check_json(item, f"{path}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _check_json(item, f"{path}[{i}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise TypeError(f"{path}: {value!r} is not valid JSON")
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise TypeError(f"{path}: {type(value).__name__} is not JSON")


def encode(data: Any) -> dict[str, Any]:
    """Validate a document and return it exactly as ``get`` will return it."""
    if not isinstance(data, dict):
        raise TypeError(f"A document must be a JSON object (dict), got {type(data).__name__}")
    _check_json(data)
    text = json.dumps(data, allow_nan=False)  # ASCII-escaped, default separators: as the service counts
    if len(text) > MAX_DOC_CHARS:
        raise DocTooLarge(f"Document is {len(text)} characters of JSON; the limit is {MAX_DOC_CHARS}")
    return json.loads(text)


def merge_patch(target: Any, patch: Any) -> Any:
    """RFC 7386 JSON merge patch; returns a new value and leaves ``target`` untouched."""
    if not isinstance(patch, dict):
        return copy.deepcopy(patch)
    result = copy.deepcopy(target) if isinstance(target, dict) else {}
    for key, value in patch.items():
        if value is None:
            result.pop(key, None)
        else:
            result[key] = merge_patch(result.get(key), value)
    return result


def _now() -> str:
    return datetime.now(UTC).isoformat()


class MemoryDocStore:
    """Namespaced, scoped JSON documents for app features and plugins (see module docstring)."""

    def __init__(self, memory: MemoryContext) -> None:
        self._memory = memory

    async def _find(self, namespace: str, scope: str, doc_id: str) -> AppDoc | None:
        _check_part("namespace", namespace)
        _check_part("scope", scope)
        _check_part("doc_id", doc_id)
        doc = await find(AppDoc, await self._memory.space(), doc_key=doc_key(namespace, scope, doc_id))
        return None if doc is None or doc.consumed else doc

    async def _create(self, namespace: str, scope: str, doc_id: str, data: dict[str, Any]) -> tuple[AppDoc, bool]:
        return await create_or_adopt(
            AppDoc,
            await self._memory.space(),
            bucket_key=bucket_key(namespace, scope),
            doc_key=doc_key(namespace, scope, doc_id),
            namespace=namespace,
            doc_id=doc_id,
            data=data,
            updated_at=_now(),
        )

    async def get(self, namespace: str, scope: str, doc_id: str) -> dict[str, Any] | None:
        doc = await self._find(namespace, scope, doc_id)
        return None if doc is None else doc.data

    async def put(
        self, namespace: str, scope: str, doc_id: str, data: dict[str, Any], *, replace: bool = True
    ) -> dict[str, Any]:
        """Create the document, or replace it whole if it exists; ``replace=False`` keeps that one."""
        _check_part("namespace", namespace)
        _check_part("scope", scope)
        _check_part("doc_id", doc_id)
        data = encode(data)
        doc, created = await self._create(namespace, scope, doc_id, data)
        if not created and replace:
            fields = {"data": data, "updated_at": _now(), "consumed": False}
            doc = await cas_patch(doc, lambda: self._refetch(namespace, scope, doc_id), fields)
        return doc.data

    async def patch(
        self,
        namespace: str,
        scope: str,
        doc_id: str,
        changes: dict[str, Any],
        *,
        finalize: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Merge ``changes`` into the document (RFC 7386), creating it if missing.

        ``finalize``, if given, is applied to every merged document (each CAS attempt, and the
        create) before it is encoded and written; it may raise to reject the write. A patch of
        only ``None`` values on a missing document writes nothing and returns ``finalize({})``.
        """
        if not isinstance(changes, dict):
            raise TypeError(f"changes must be a dict, got {type(changes).__name__}")
        _check_json(changes)

        def apply(base: dict[str, Any]) -> dict[str, Any]:
            data = merge_patch(base, changes)
            return encode(finalize(data) if finalize else data)

        def merged(doc: AppDoc) -> dict[str, Any]:
            base = {} if doc.consumed else doc.data  # a taken doc counts as missing
            return {"data": apply(base), "updated_at": _now(), "consumed": False}

        doc = await self._find(namespace, scope, doc_id)
        if doc is None:
            if all(v is None for v in changes.values()):
                return apply({})  # removing keys from nothing: no write
            doc, created = await self._create(namespace, scope, doc_id, apply({}))
            if created:
                return doc.data
            # Another writer created it in between: merge into theirs rather than replace it.
        doc = await cas_patch(doc, lambda: self._refetch(namespace, scope, doc_id), merged)
        return doc.data

    async def _refetch(self, namespace: str, scope: str, doc_id: str) -> AppDoc | None:
        return await find(AppDoc, await self._memory.space(), doc_key=doc_key(namespace, scope, doc_id))

    async def delete(self, namespace: str, scope: str, doc_id: str) -> dict[str, Any] | None:
        """Delete the document and return what it held (``None`` if it didn't exist).

        Not a single-use guarantee under concurrency; use ``take`` for that.
        """
        doc = await self._find(namespace, scope, doc_id)
        if doc is None:
            return None
        try:
            await doc.delete()
        except DRMemoryNotFoundError:
            return None
        return doc.data

    async def take(self, namespace: str, scope: str, doc_id: str) -> dict[str, Any] | None:
        """Read the document once and delete it; of concurrent callers, exactly one gets it.

        The winner is whoever flips ``consumed`` under the ``If-Match`` version first. A
        conflict caused by some other write is retried against a fresh read.
        """
        doc = await self._find(namespace, scope, doc_id)
        for _ in range(PATCH_RETRIES):
            if doc is None or doc.consumed:
                return None
            try:
                await doc.patch(consumed=True)
                break
            except DRMemoryNotFoundError:
                return None
            except DRMemoryVersionConflictError:
                doc = await self._refetch(namespace, scope, doc_id)
        else:
            return None
        data = doc.data
        try:
            await doc.delete()
        except DRMemoryNotFoundError:
            pass  # consumed is already set, so nobody else can take it
        return data

    async def list(self, namespace: str, scope: str) -> dict[str, dict[str, Any]]:
        """Every document in ``namespace`` + ``scope``, as ``{doc_id: data}``."""
        _check_part("namespace", namespace)
        _check_part("scope", scope)
        # The SDK's list() is typed as returning the base class; it returns AppDoc instances.
        docs = cast(
            list[AppDoc], await AppDoc.list(await self._memory.space(), bucket_key=bucket_key(namespace, scope))
        )
        return {d.doc_id: d.data for d in docs if not d.consumed}
