"""ASGI entry point (``uvicorn backend.main:app``): logging, then the app with the plugins
named in ``PLUGINS`` (``Settings.plugins``), loaded in order.

``plugins.<name>`` imports because the root ``pyproject.toml`` installs ``backend``, ``plugins/``,
``agent/`` and ``examples/`` as one editable project (``uv sync``, locally and in the image).
"""

from __future__ import annotations

import logging
import os

from .config import get_settings
from .extensions import load_plugins
from .platform.net import patch_httpcore
from .server.factory import create_app

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
# One INFO line per outgoing request (about 25 per run) is noise, and costs CPU.
for _name in ("httpx", "httpx2"):
    logging.getLogger(_name).setLevel(logging.WARNING)
patch_httpcore()

settings = get_settings()
plugins = load_plugins(settings.plugins)
app = create_app(settings, plugins)
