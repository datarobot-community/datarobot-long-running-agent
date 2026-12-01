"""Helpers for the stack (``__main__.py``). Stdlib only: infra can't import the app."""

from __future__ import annotations

import os


def plugin_enabled(name: str) -> bool:
    """Whether PLUGINS in ../.env lists ``name``, read as the app reads it."""
    return name in {p.strip() for p in os.environ.get("PLUGINS", "").split(",")}
