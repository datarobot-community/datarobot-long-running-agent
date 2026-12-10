"""Tool progress: a running tool tells the user how far along it is.

``await report_progress(runtime.tool_call_id, "Receiving objects: 45%")`` sends an AG-UI ``CUSTOM``
event named ``tool_progress`` with ``{"toolCallId": ..., "text": ...}``. The UI shows the latest
text under that tool call while it runs; each event replaces the one before. It goes to the live
stream only (not the thread's history), and it never fails the tool: outside a run it does nothing.
"""

from __future__ import annotations

import contextlib

from langchain_core.callbacks import adispatch_custom_event

TOOL_PROGRESS = "tool_progress"


async def report_progress(tool_call_id: str | None, text: str) -> None:
    if not tool_call_id:
        return
    with contextlib.suppress(Exception):
        await adispatch_custom_event(TOOL_PROGRESS, {"toolCallId": tool_call_id, "text": text})
