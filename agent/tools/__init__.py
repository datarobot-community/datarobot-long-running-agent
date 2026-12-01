"""The agent's tools: one module per tool, collected by ``backend.loader.load_profile``.

- A module exports its ``BaseTool`` objects (e.g. ``@tool`` functions). If it defines
  ``__all__``, only those names are collected, so imported helper tools aren't registered.
- A module may set ``INTERRUPT_ON = {"<tool>": {...}}`` to pause its tools for user approval
  (LangChain ``InterruptOnConfig``). It may only name tools the same module exports; gating
  a built-in or plugin tool is not done here.
- Modules starting with ``_`` are skipped (shared helpers).
"""
