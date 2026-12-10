"""ASGI entry point (``uvicorn backend.main:app``): logging, then the app with the plugins
named in ``PLUGINS`` (``Settings.plugins``), loaded in order.

``plugins.<name>`` imports because the root ``pyproject.toml`` installs ``backend``, ``plugins/``,
``agent/`` and ``examples/`` as one editable project (``uv sync``, locally and in the image).
"""

from __future__ import annotations

import logging
import os

from .config import describe, plugin_names
from .extensions import load_plugins, load_settings
from .platform.net import patch_httpcore
from .server.factory import create_app

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
# LOG_LEVEL is read from env before the settings exist; log_level in workflow.yaml applies after.
# One INFO line per outgoing request (about 25 per run) is noise, and costs CPU.
for _name in ("httpx", "httpx2"):
    logging.getLogger(_name).setLevel(logging.WARNING)
patch_httpcore()

plugins = load_plugins(plugin_names())
settings = load_settings(plugins)
logging.getLogger().setLevel(settings.log_level)
for _line in describe(settings):
    logging.getLogger("backend.config").info("Config: %s", _line)
app = create_app(settings, plugins)
