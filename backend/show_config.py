"""``task config``: every setting the app would run with, and where each comes from (``--all``
adds the defaults)."""

import sys

from .config import describe, plugin_names
from .extensions import load_plugins, load_settings

if __name__ == "__main__":
    settings = load_settings(load_plugins(plugin_names()))
    print("\n".join(describe(settings, everything="--all" in sys.argv)))
