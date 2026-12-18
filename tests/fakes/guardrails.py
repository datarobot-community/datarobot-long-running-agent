"""Offline datarobot-dome pipelines and a scripted moderator for the guardrails plugin tests.

Nothing here reaches DataRobot or the network: ``offline_dome`` replaces the dome's token
counter (tiktoken would download ``cl100k_base``) with a word count, and makes the live
credential check (``_verify_datarobot_credentials``) and any tiktoken encoding lookup fail
loudly. ``moderator(cfg)`` builds ``ModerationPipeline(LLMPipeline.from_config(...))``
directly, which skips the credential check.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from plugins.guardrails.moderation import Moderator, Verdict

ENDPOINT = "https://example.invalid/api/v2"


def token_guard(
    stage: str, action: str = "block", limit: float = 3, name: str | None = None, message: str | None = None
) -> dict:
    intervention: dict[str, Any] = {"action": action, "conditions": [{"comparator": "greaterThan", "comparand": limit}]}
    if action != "report":
        intervention["message"] = message or f"{stage} blocked by guard"
    return {
        "name": name or f"{stage.title()} Token Limit",
        "type": "ootb",
        "ootb_type": "token_count",
        "stage": stage,
        "intervention": intervention,
    }


def config(*guards: dict, timeout_sec: int = 10, timeout_action: str = "block") -> dict:
    return {"timeout_sec": timeout_sec, "timeout_action": timeout_action, "guards": list(guards)}


def moderator(cfg: dict) -> Moderator:
    from datarobot_dome.api import ModerationPipeline
    from datarobot_dome.pipeline.llm_pipeline import LLMPipeline
    from datarobot_dome.schema import ModerationConfig

    parsed = ModerationConfig.model_validate(cfg)
    return Moderator(ModerationPipeline(LLMPipeline.from_config(parsed, endpoint=ENDPOINT, api_token="t")), parsed)


def word_count(text: Any, encoding: str = "cl100k_base") -> int:
    return 0 if text is None else len(str(text).split())


@pytest.fixture
def offline_dome(monkeypatch, tmp_path):
    """The dome, offline: word-count tokens, no retry delay, and a live credential check or
    tiktoken lookup raises."""
    import datarobot_dome.api
    import datarobot_dome.guard_executor
    import datarobot_dome.guard_helpers
    import tiktoken

    def live(*_args, **_kwargs):
        raise AssertionError("live DataRobot call")

    def download(*_args, **_kwargs):
        raise AssertionError("tiktoken encoding lookup (would download)")

    import plugins.guardrails.moderation

    monkeypatch.setattr(plugins.guardrails.moderation, "RETRY_DELAYS", (0.0, 0.0))  # retry, but don't wait
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / "tiktoken"))
    monkeypatch.delenv("MLOPS_DEPLOYMENT_ID", raising=False)
    monkeypatch.setattr(tiktoken, "get_encoding", download)
    monkeypatch.setattr(datarobot_dome.guard_executor, "get_token_count", word_count)
    monkeypatch.setattr(datarobot_dome.guard_helpers, "get_token_count", word_count)
    monkeypatch.setattr(datarobot_dome.api, "_verify_datarobot_credentials", live)
    return monkeypatch


@dataclass
class FakeModerator:
    """Scripted verdicts per stage (default pass); records every call."""

    prompts: list[Verdict] = field(default_factory=list)
    responses: list[Verdict] = field(default_factory=list)
    tools: list[Verdict] = field(default_factory=list)
    calls: list[tuple[str, str, str | None]] = field(default_factory=list)
    # Each report: (prompt actions, response action or None).
    reports: list[tuple[list[str], str | None]] = field(default_factory=list)
    held: dict[Any, list[Verdict]] = field(default_factory=dict)  # hold_metrics, per thread
    block_unavailable: bool = True  # timeout_action: block
    holds_response: bool = True
    stream_threshold: int | None = None

    async def prompt(self, text: str) -> Verdict:
        self.calls.append(("prompt", text, None))
        return self.prompts.pop(0) if self.prompts else Verdict("pass")

    async def response(self, text: str, prompt: str | None = None) -> Verdict:
        self.calls.append(("response", text, prompt))
        return self.responses.pop(0) if self.responses else Verdict("pass")

    async def tool(self, text: str, event_attributes: dict[str, str] | None = None) -> Verdict:
        self.calls.append(("tool", text, None))
        return self.tools.pop(0) if self.tools else Verdict("pass")

    def report_metrics(self, prompts=(), response: Verdict | None = None) -> None:
        if prompts or response is not None:
            self.reports.append(([v.action for v in prompts], response.action if response else None))

    def hold_metrics(self, key: Any, prompts) -> None:
        if (stale := self.held.pop(key, None)) is not None:
            self.report_metrics(stale)
        self.held[key] = list(prompts)

    def release_metrics(self, key: Any, response: Verdict | None = None) -> None:
        self.report_metrics(self.held.pop(key, []), response)

    def stage(self, name: str) -> list[str]:
        return [text for stage, text, _ in self.calls if stage == name]


class Counting:
    """Wraps a real Moderator and records the texts each stage evaluated."""

    def __init__(self, inner: Moderator) -> None:
        self.inner = inner
        self.block_unavailable = inner.block_unavailable
        self.holds_response = inner.holds_response
        self.stream_threshold = inner.stream_threshold
        self.prompts: list[str] = []
        self.responses: list[str] = []
        self.tools: list[str] = []

    async def prompt(self, text: str) -> Verdict:
        self.prompts.append(text)
        return await self.inner.prompt(text)

    async def response(self, text: str, prompt: str | None = None) -> Verdict:
        self.responses.append(text)
        return await self.inner.response(text, prompt)

    async def tool(self, text: str, event_attributes: dict[str, str] | None = None) -> Verdict:
        self.tools.append(text)
        return await self.inner.tool(text, event_attributes)

    def report_metrics(self, prompts=(), response: Verdict | None = None) -> None:
        self.inner.report_metrics(prompts, response)

    def hold_metrics(self, key: Any, prompts) -> None:
        self.inner.hold_metrics(key, prompts)

    def release_metrics(self, key: Any, response: Verdict | None = None) -> None:
        self.inner.release_metrics(key, response)
