"""The formats list and mapping settings use, in env vars and plugin arguments alike."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def parse_list(value: str | Sequence[str]) -> list[str]:
    """``"a, b"`` -> ``["a", "b"]`` (a sequence passes through, blanks dropped)."""
    items = value.split(",") if isinstance(value, str) else value
    return [i.strip() for i in items if i and i.strip()]


def parse_mapping(value: str | Mapping[str, str]) -> dict[str, str]:
    """``"a=b, c=d"`` -> ``{"a": "b", "c": "d"}`` (a mapping passes through)."""
    if not isinstance(value, str):
        return dict(value)
    mapping: dict[str, str] = {}
    for item in parse_list(value):
        key, sep, val = item.partition("=")
        if not sep or not key.strip() or not val.strip():
            raise ValueError(f"Expected name=value, got {item!r}")
        mapping[key.strip()] = val.strip()
    return mapping
