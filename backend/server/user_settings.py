"""Per-user settings (``/api/settings``), stored as one MemoryDocStore document per user.

Not to be confused with ``config.Settings``, which is the app's own configuration.

Each user's settings are the MemoryDocStore document ``(NAMESPACE, current_scope(), DOC_ID)``.
Only the keys a user changed are stored; reads overlay them on the ``UserSettings`` defaults.

To add a field: give ``UserSettings`` an optional field with a default (``None`` means "not
chosen"). ``normalize_patch`` checks the patch up front (a 422 before any store call), and
``finalize`` validates the whole merged document inside ``MemoryDocStore.patch``'s CAS merge, so a
required or cross-field rule holds against what is actually stored. ``finalize`` also drops
stored keys the model no longer has (or that no longer validate), so a stale key, even an
oversize one, goes away on the next PATCH instead of wedging it.

The ``model`` parameter on these helpers and on ``routes.settings_router`` is a test seam
(a wider model reaches the DocTooLarge and CAS paths); it is not a plugin settings-fields hook.
"""

from __future__ import annotations

import logging
from functools import cache
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

logger = logging.getLogger(__name__)

NAMESPACE = "settings"
DOC_ID = "user"


class UserSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    theme: Literal["light", "dark"] | None = None  # None: follow prefers-color-scheme


@cache
def _field_adapter(model: type[UserSettings], key: str) -> TypeAdapter[Any]:
    field = model.model_fields[key]
    return TypeAdapter(Annotated[field.annotation, field])  # ty: ignore[invalid-type-form]  # a type built at runtime


def _valid_fields(doc: dict[str, Any] | None, model: type[UserSettings]) -> dict[str, Any]:
    """The stored keys the model has and whose values still fit the field's type on their own.

    Only the field is checked, not model validators, so a cross-field rule can't drop a key.
    """
    kept: dict[str, Any] = {}
    for key, value in (doc or {}).items():
        if key not in model.model_fields:
            continue
        try:
            _field_adapter(model, key).validate_python(value)
        except ValidationError:
            logger.warning("Dropping invalid stored user setting %r", key)
            continue
        kept[key] = value
    return kept


def effective(doc: dict[str, Any] | None, model: type[UserSettings] = UserSettings) -> UserSettings:
    """The defaults overlaid with the stored document, field by field.

    A stored value that no longer validates (a narrowed field, a key an older build or a
    script left behind) is dropped and logged, so a bad document never fails a read.
    """
    return model.model_validate(_valid_fields(doc, model))


def normalize_patch(changes: dict[str, Any], model: type[UserSettings] = UserSettings) -> dict[str, Any]:
    """Validate an RFC 7386 merge patch and return it with values as the model parses them.

    ``None`` resets a key to its default; for a key the model doesn't have, it removes that
    stored key (RFC 7386). Raises ``ValueError`` (``ValidationError`` is one) for an unknown
    key with a non-null value, or an invalid value.
    """
    unknown = sorted(k for k, v in changes.items() if k not in model.model_fields and v is not None)
    if unknown:
        raise ValueError(f"Unknown setting(s): {', '.join(unknown)}")
    values = {k: v for k, v in changes.items() if v is not None}
    parsed = model.model_validate(values).model_dump(mode="json", include=set(values))
    return {**{k: None for k, v in changes.items() if v is None}, **parsed}


def finalize(doc: dict[str, Any], model: type[UserSettings] = UserSettings) -> dict[str, Any]:
    """The merged document to store, validated as a whole.

    Runs on every CAS attempt of ``MemoryDocStore.patch``. Stale stored keys (unknown to the model,
    or no longer valid on their own) are dropped as ``effective`` drops them on read; the
    patch's own values were already checked by ``normalize_patch``. Raises
    ``ValidationError`` if what remains fails the model (a required or cross-field rule).
    """
    kept = _valid_fields(doc, model)
    model.model_validate(kept)
    return kept
