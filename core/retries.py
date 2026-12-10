"""Retries for a call that isn't an httpx request, so ``RetryTransport`` can't wrap it: the guardrails'
credential check, mem0's ping and a git fetch. ``tenacity`` retries a transient failure after 0.5, 1 and 2 s,
none once 10 s have passed since the first try, each retry logged at WARNING.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, TypeVar

import tenacity

F = TypeVar("F", bound=Callable[..., Any])

RETRIES = 3
BUDGET = 10.0  # seconds since the first try after which a failure isn't retried


def retrying(
    what: str, logger: logging.Logger, reason: Callable[[Exception], str | None], sleep: Callable[[float], Any]
) -> Callable[[F], F]:
    """Retries the decorated call while ``reason(error)`` says why it failed transiently (None: raise it),
    each retry logged on ``logger`` as ``Retrying <what> after <reason>``. ``sleep`` waits between tries."""

    def log(state: tenacity.RetryCallState) -> None:
        error = state.outcome.exception() if state.outcome else None
        assert isinstance(error, Exception)  # only an Exception is retried
        logger.warning(
            "Retrying %s after %s (retry %d/%d, in %.2fs)",
            what,
            reason(error),
            state.attempt_number,
            RETRIES,
            state.upcoming_sleep,
        )

    return tenacity.retry(
        retry=tenacity.retry_if_exception(lambda error: isinstance(error, Exception) and reason(error) is not None),
        stop=tenacity.stop_after_attempt(RETRIES + 1) | tenacity.stop_after_delay(BUDGET),
        wait=tenacity.wait_exponential(multiplier=0.5),
        before_sleep=log,
        sleep=sleep,
        reraise=True,
    )
