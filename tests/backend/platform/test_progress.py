"""``core.progress.report_progress`` outside a run: it never fails the tool."""

from __future__ import annotations

from core.progress import report_progress


async def test_outside_a_run_or_without_a_call_id_it_does_nothing():
    await report_progress("c1", "Receiving objects: 45%")
    await report_progress(None, "ignored")
