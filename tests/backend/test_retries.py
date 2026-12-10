"""``core.retries``: one call's delays, budget and WARNING line."""

from __future__ import annotations

import logging

import pytest

from core import retries
from core.retries import retrying

logger = logging.getLogger(__name__)


def failing(sleeps: list[float], reason: str | None):
    calls: list[int] = []

    @retrying("GET dr.test/ping/", logger, lambda error: reason, sleeps.append)
    def ping() -> None:
        calls.append(1)
        raise ValueError("down")

    return ping, calls


def test_a_transient_failure_is_retried_after_each_delay_then_raised(caplog):
    ping, calls = failing(sleeps := [], "503")
    with pytest.raises(ValueError, match="down"):
        ping()
    assert len(calls) == 4 and sleeps == [0.5, 1.0, 2.0]
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == [
        f"Retrying GET dr.test/ping/ after 503 (retry {n}/3, in {delay:.2f}s)"
        for n, delay in ((1, 0.5), (2, 1.0), (3, 2.0))
    ]


@pytest.mark.parametrize(
    ("reason", "budget"), [(None, retries.BUDGET), ("503", 0.0)], ids=["no reason", "past the budget"]
)
def test_a_failure_with_no_reason_or_past_the_budget_is_raised_at_once(monkeypatch, reason, budget):
    monkeypatch.setattr(retries, "BUDGET", budget)
    ping, calls = failing(sleeps := [], reason)
    with pytest.raises(ValueError):
        ping()
    assert len(calls) == 1 and sleeps == []
