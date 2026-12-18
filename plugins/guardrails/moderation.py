"""The datarobot-dome adapter and the message helpers the guardrails middleware uses.

Mechanics: imports datarobot-dome and langchain, never ``backend.*``.

``Moderator`` wraps one ``datarobot_dome.api.ModerationPipeline``, built once from a config
in the dome's ``moderation_config.yaml`` schema (``timeout_sec``, ``guards[]`` with
``stage: prompt|response``). ``prompt()`` and ``response()`` return a ``Verdict``: ``pass``,
``block`` (with the guard's intervention message), ``replace`` (with the replacement text) or
``unavailable`` (no verdict; ``text`` says why). Block wins over replace when several fire.
``tool()`` runs a tool result through the ``stage: prompt`` guards of a second config
(``guardrails.tool_moderation``), logged and traced as stage ``tool``.

Unavailable is its own outcome, never a block or a pass. A stage is unavailable when
its adapter deadline (``timeout_sec + 1`` s) fires, when the dome raises, or when a guard that
enforces (``block`` or ``replace``) left no score. The dome gets ``timeout_action`` unchanged:
under ``score`` a failed guard lets the input through with no score; under ``block`` the dome
blocks fail-closed, and a block from an unscored guard is unavailable too. A failing
report-only guard changes nothing. An unavailable stage is retried after each of
``RETRY_DELAYS``. The YAML's ``timeout_action`` then decides (``block_unavailable``): ``block``
withholds what wasn't checked, ``score`` lets it through (``middleware``).
Caveats: the dome's inner guard tasks are not cancelled when the adapter deadline fires, and
no deadline can interrupt synchronous work on the event loop (tiktoken, rouge) while it runs.

The dome logs and traces on its own: a ``DataRobot Guard: <name>`` span per guard (plus the
``datarobot.moderation.evaluate_*`` spans and guard violations on the current span), all
under whatever span is current.

Metrics: the dome's ``StageMetricsReporter`` (``self.metrics``) records OTel guard metrics,
one row per request from the prompt's and response's ``Verdict.frame``; the meter provider's
periodic reader exports them. ``hold_metrics``/``release_metrics`` pair a prompt with its
response; ``report_metrics`` reports at once; ``close`` reports what is still held (shutdown). A
fail-closed block turned into a pass carries a frame with the stage's blocked column cleared.

The dome logs one INFO line per stage in its ``datarobot.moderation.evaluate_*`` span. The
adapter adds one INFO line per evaluation (stage, action, latency and guard metrics), a
WARNING instead when the stage is unavailable, and sets
``guardrails.<stage>.outcome`` on the current span, plus a ``guardrails.outcome`` event per
evaluation (with the tool's name and call id for the tool stage).
"""

from __future__ import annotations

import asyncio
import logging
import math
import socket
import time
import urllib.error
import uuid
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypeGuard, TypeVar
from urllib.parse import urlsplit

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from opentelemetry import trace

from core.retries import retrying

if TYPE_CHECKING:
    from datarobot_dome.api import EvaluationResult, ModerationPipeline
    from datarobot_dome.schema import ModerationConfig

logger = logging.getLogger(__name__)

MARKER = "guardrails"  # response_metadata key on every message the plugin wrote
# What a blocked user message becomes in state, so its text never reaches a later model call.
BLOCKED_PROMPT = "[Message withheld by a guardrail.]"
# ... and an unchecked one, when moderation was unavailable and the run did not go ahead.
UNCHECKED_PROMPT = "[Message withheld: moderation was unavailable. Please send it again.]"
GRACE_SEC = 1.0
CLOSE_GRACE_SEC = 5.0  # how long shutdown waits for metric exports in flight
RETRY_DELAYS = (1.0, 2.0)  # seconds before each retry of an unavailable stage
ENFORCING = ("block", "replace")
# Guards that grade a whole answer against its goal: never checked mid-stream (as the dome streams).
WHOLE_ANSWER_TYPES = ("agent_goal_accuracy", "task_adherence")

Action = Literal["pass", "block", "replace", "unavailable"]


@dataclass(frozen=True)
class Verdict:
    action: Action
    text: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    # The dome's result DataFrame of the final try, for metrics; None on timeout or dome error.
    frame: Any = field(default=None, repr=False, compare=False)


def load_config(raw: dict[str, Any]) -> ModerationConfig:
    from datarobot_dome.schema import ModerationConfig

    return ModerationConfig.model_validate(raw)


def build_moderator(
    raw: dict[str, Any],
    *,
    endpoint: str,
    api_token: str,
    sleep: Callable[[float], None] = time.sleep,
) -> Moderator:
    """The moderator for ``raw`` (a parsed ``moderation_config.yaml``). ``ModerationPipeline.from_config``
    checks the credentials with a live, synchronous ``GET {endpoint}/account/info/`` (10 s
    timeout) when a guard needs DataRobot; a transient failure of that check is retried first. A bad
    config always fails here; local-only guards skip the credential check. NeMo guards' ``model_dir``
    is the working directory (the dome's default)."""
    from datarobot_dome.api import DataRobotEndpointError, ModerationPipeline

    config = load_config(raw)
    check = urlsplit(f"{endpoint.rstrip('/')}/account/info/")

    def reason(exc: Exception) -> str | None:  # urllib raises a dropped or reset connection as is
        return _transient(exc) if isinstance(exc, (DataRobotEndpointError, ConnectionError)) else None

    @retrying(f"GET {check.hostname}{check.path}", logger, reason, sleep)
    def build() -> ModerationPipeline:
        return ModerationPipeline.from_config(config, endpoint=endpoint, api_token=api_token)

    return Moderator(build(), config)


def _transient(exc: Exception) -> str | None:
    """Why the dome's startup check failed transiently, as RetryTransport would retry it (a failed DNS
    lookup, a refused, dropped or reset connection, a 429 or 502-504), or None: the dome raises its error
    from urllib's, except a connection dropped or reset before the response, which urllib raises as is."""
    if isinstance(exc, ConnectionError):
        return type(exc).__name__
    cause = exc.__cause__
    if isinstance(cause, urllib.error.HTTPError):
        return str(cause.code) if cause.code in (429, 502, 503, 504) else None
    if isinstance(cause, urllib.error.URLError) and isinstance(cause.reason, (ConnectionError, socket.gaierror)):
        return type(cause.reason).__name__
    return None


def _scalar(value: Any) -> Any:
    """numpy/pandas scalars as plain Python values (NaN as None) for logs."""
    value = value.item() if hasattr(value, "item") else value
    return None if isinstance(value, float) and math.isnan(value) else value


def _verdict(result: EvaluationResult, frame: Any = None) -> Verdict:
    metrics = {k: _scalar(v) for k, v in result.metrics.items()}
    if result.blocked:
        return Verdict("block", result.blocked_message or "This content was blocked by a guardrail.", metrics, frame)
    if result.replaced and result.replacement is not None:
        return Verdict("replace", result.replacement, metrics, frame)
    return Verdict("pass", None, metrics, frame)


def _frame(verdict: Verdict | None) -> Any:
    return verdict.frame if verdict is not None else None


class Moderator:
    """One dome pipeline plus the stage deadline from its config."""

    def __init__(self, pipeline: ModerationPipeline, config: ModerationConfig) -> None:
        self.pipeline = pipeline
        self.config = config
        from datarobot_dome.stage_metrics import StageMetricsReporter

        # None for a stand-in pipeline (tests).
        self.metrics = StageMetricsReporter(pipeline) if hasattr(pipeline, "_pipeline") else None
        self.timeout_sec = float(config.timeout_sec)
        self.block_unavailable = str(config.timeout_action) == "block"
        inner = getattr(pipeline, "_pipeline", None)  # the dome's LLMPipeline (private)
        # Per stage, the score columns of the guards that enforce: one missing = unavailable.
        self.enforcing: dict[str, list[tuple[str, str]]] = {"prompt": [], "response": []}
        # Per stage, each blocking guard's name and enforced column.
        self.blocking: dict[str, list[tuple[str, str]]] = {"prompt": [], "response": []}
        # Per stage, the score columns of all guards, report ones too.
        self.scoring: dict[str, list[tuple[str, str]]] = {"prompt": [], "response": []}
        thresholds: list[int | None] = []  # each enforcing response guard's streaming_character_threshold
        for stage, guards in (("prompt", "get_prescore_guards"), ("response", "get_postscore_guards")):
            for guard in getattr(inner, guards, lambda: [])():
                if column := getattr(guard, "metric_column_name", None):
                    self.scoring[stage].append((guard.name, column))
                if str(guard.get_intervention_action()) not in ENFORCING:
                    continue
                if stage == "response":
                    ootb = getattr(guard, "ootb_type", None)
                    agentic = getattr(ootb, "value", ootb) in WHOLE_ANSWER_TYPES
                    thresholds.append(None if agentic else getattr(guard, "streaming_character_threshold", None))
                if column := getattr(guard, "metric_column_name", None):
                    self.enforcing[stage].append((guard.name, column))
                if inner is not None and str(guard.get_intervention_action()) == "block":
                    self.blocking[stage].append((guard.name, inner.get_enforced_column_name(guard, guard.stage)))
        # Per stage, the dome's blocked column (``blocked_<input column>``), counted as blocked prompts/responses.
        self.blocked_column: dict[str, str] = (
            {stage: f"blocked_{inner.get_input_column(stage)}" for stage in ("prompt", "response")} if inner else {}
        )

        # Whether a response guard could swap the answer, so ``filters.HoldBack`` holds it back.
        self.holds_response = bool(self.guards("response")) and (
            self.block_unavailable or bool(self.enforcing["response"])
        )
        # Characters between mid-stream checks, as the dome streams: set only when every enforcing
        # response guard has a streaming_character_threshold (the smallest wins). Otherwise None:
        # the whole answer waits for its verdict.
        self.stream_threshold: int | None = (
            min(t for t in thresholds if t is not None) if thresholds and all(thresholds) else None
        )

    def guards(self, stage: str) -> list[str]:
        return [g.name for t in self.config.targets for g in t.guards if str(g.stage) == stage]

    def describe(self) -> str:
        return (
            f"prompt guards [{', '.join(self.guards('prompt')) or 'none'}], "
            f"response guards [{', '.join(self.guards('response')) or 'none'}], "
            f"timeout {self.timeout_sec:g}s, unavailable {'blocks' if self.block_unavailable else 'passes'}"
        )

    async def prompt(self, text: str) -> Verdict:
        return await self._evaluate("prompt", lambda: self.pipeline.evaluate_prompt_async(text))

    async def response(self, text: str, prompt: str | None = None) -> Verdict:
        # No pipeline_interactions: judge guards see the prompt and the final answer only.
        return await self._evaluate("response", lambda: self.pipeline.evaluate_response_async(text, prompt=prompt))

    async def tool(self, text: str, event_attributes: dict[str, str] | None = None) -> Verdict:
        """A tool result, through this config's ``stage: prompt`` guards (``guardrails.tool_moderation``).
        ``event_attributes`` (the tool's name and call id) go on the ``guardrails.outcome`` event."""
        return await self._evaluate(
            "prompt", lambda: self.pipeline.evaluate_prompt_async(text), label="tool", event_attributes=event_attributes
        )

    async def _evaluate(
        self, stage: str, call: Any, label: str | None = None, event_attributes: dict[str, str] | None = None
    ) -> Verdict:
        label = label or stage
        tries = 0
        for delay in (*RETRY_DELAYS, None):
            tries += 1
            verdict, latency = await self._once(stage, call)
            if verdict.action != "unavailable" or delay is None:
                break
            await asyncio.sleep(delay)
        if verdict.action == "unavailable":
            logger.warning("guardrails %s: unavailable (%s) after %d tries", label, verdict.text, tries)
        else:
            logger.info("guardrails %s: %s in %.3fs %s", label, verdict.action, latency, verdict.metrics)
        span = trace.get_current_span()
        span.set_attribute(f"guardrails.{label}.outcome", verdict.action)
        # Events add up: the attribute keeps only the last outcome of a stage that runs often (tool).
        span.add_event(
            "guardrails.outcome",
            {**(event_attributes or {}), "guardrails.stage": label, "guardrails.outcome": verdict.action},
        )
        return verdict

    async def _once(self, stage: str, call: Any) -> tuple[Verdict, float]:
        deadline = self.timeout_sec + GRACE_SEC
        try:
            # dome's guard call returns (result, latency in seconds, dataframe).
            outcome: tuple[Any, float, Any] = await asyncio.wait_for(call(), timeout=deadline)
            result, latency, frame = outcome
        except TimeoutError:
            return Verdict("unavailable", f"timed out after {deadline:g}s"), deadline
        except Exception as exc:  # noqa: BLE001 - any dome failure is "no verdict", not a crash
            return Verdict("unavailable", type(exc).__name__), 0.0  # logged: the message may echo content
        verdict = _verdict(result, frame)
        missing = self._unscored(self.enforcing[stage], verdict.metrics)
        if (
            verdict.action == "block"
            and not self._policy_blocked(stage, frame, missing)
            and self._unscored(self.scoring[stage], verdict.metrics)
        ):
            # The dome failed closed on a guard with no score: not a policy block. A block no
            # failed guard explains stays a block.
            verdict = Verdict("pass", None, verdict.metrics, self._unblocked(stage, frame))
        if verdict.action != "block" and missing:
            return Verdict("unavailable", f"no score from {', '.join(missing)}", verdict.metrics, frame), latency
        return verdict, latency

    def _policy_blocked(self, stage: str, frame: Any, unscored: list[str]) -> bool:
        """Whether a scored blocking guard made the block. Without a frame (a fake), assume yes."""
        if frame is None or not hasattr(frame, "columns"):
            return True
        return any(
            name not in unscored and column in frame.columns and bool(frame[column].fillna(False).any())
            for name, column in self.blocking[stage]
        )

    def _unblocked(self, stage: str, frame: Any) -> Any:
        """A copy of ``frame`` with the stage's blocked column cleared, so metrics don't count a pass as a block."""
        column = self.blocked_column.get(stage)
        if column is None or frame is None or column not in getattr(frame, "columns", ()):
            return frame
        frame = frame.copy()
        frame[column] = False
        return frame

    def report_metrics(self, prompts: Sequence[Verdict] = (), response: Verdict | None = None) -> None:
        """Report one request's guard metrics in the background."""
        if self.metrics is not None:
            self.metrics.report([v.frame for v in prompts], _frame(response))

    def hold_metrics(self, key: Hashable, prompts: Sequence[Verdict]) -> None:
        """Keep prompt verdicts under ``key`` until ``release_metrics``."""
        if self.metrics is not None:
            self.metrics.hold(key, [v.frame for v in prompts])

    def release_metrics(self, key: Hashable, response: Verdict | None = None) -> None:
        """Report the prompts ``key`` holds with the response as one request."""
        if self.metrics is not None:
            self.metrics.release(key, _frame(response))

    async def drain(self) -> None:
        """Wait for metric exports in flight."""
        if self.metrics is not None:
            await self.metrics.drain()

    async def close(self, grace: float = CLOSE_GRACE_SEC) -> None:
        """At shutdown: report the prompts still held, each alone, then wait up to ``grace`` seconds
        for exports in flight."""
        if self.metrics is None:
            return
        for key in list(self.metrics._pending):  # the reporter's held keys (private)
            self.metrics.flush(key)
        try:
            await asyncio.wait_for(self.metrics.drain(), grace)
        except TimeoutError:
            logger.warning("Guard metrics: exports still running after %gs at shutdown", grace)

    def _unscored(self, guards: list[tuple[str, str]], metrics: dict[str, Any]) -> list[str]:
        """The guards with no score (two guards of one type get ``_x``/``_y`` suffixes)."""

        def scored(column: str) -> bool:
            return any((k == column or k.startswith(f"{column}_")) and v is not None for k, v in metrics.items())

        return [name for name, column in guards if not scored(column)]


# ── messages ──


def is_moderated(message: BaseMessage) -> bool:
    return MARKER in (getattr(message, "response_metadata", None) or {})


# additional_kwargs keys on the HumanMessages deepagents writes itself (read_file's media, a
# pinned SKILL.md, a summary): not the user's prompt. AG-UI's inbound user messages carry neither.
INTERNAL_KWARGS = ("read_file_media_result", "lc_source")


def is_user_prompt(message: BaseMessage) -> TypeGuard[HumanMessage]:
    """A HumanMessage the user wrote, not one deepagents added (``INTERNAL_KWARGS``)."""
    if not isinstance(message, HumanMessage):
        return False
    kwargs = message.additional_kwargs or {}
    return not any(kwargs.get(key) for key in INTERNAL_KWARGS)


def is_model_reply(message: BaseMessage) -> bool:
    """An AIMessage a model call (or this plugin) wrote: it carries response or usage metadata.
    A client-supplied assistant message (AG-UI) carries neither."""
    return isinstance(message, AIMessage) and bool(message.response_metadata or message.usage_metadata)


def unguarded_users(messages: Sequence[BaseMessage]) -> list[HumanMessage]:
    """The user messages this request added that the prompt stage has not evaluated (no marker):
    every user prompt after the newest model reply.

    Not just ``messages[-1]``: the AG-UI merge appends every inbound message whose id is not in
    the checkpoint, so one request can add several user messages, or end in a client-supplied
    assistant message (which is not a model reply, so it can't hide the prompts before it). The
    prompt stage marks each message it evaluates (``pass`` included), and inbound AG-UI
    messages never carry ``response_metadata``, so a caller cannot pre-mark one. A resume after
    an approval adds no user message and so evaluates nothing. User messages a model already
    answered are history: on a thread that predates the plugin (or ran with it off), they are
    neither evaluated nor rewritten. Messages deepagents adds itself are skipped
    (``is_user_prompt``)."""
    start = next((i + 1 for i in range(len(messages) - 1, -1, -1) if is_model_reply(messages[i])), 0)
    return [m for m in messages[start:] if is_user_prompt(m) and not is_moderated(m)]


def last_user_text(messages: Sequence[BaseMessage]) -> str | None:
    """The newest user prompt (what a response guard grades the answer against)."""
    return next((m.text for m in reversed(messages) if is_user_prompt(m)), None)


def final_answer(messages: Sequence[BaseMessage]) -> AIMessage | None:
    """The run's final assistant message: the newest message, an AIMessage without tool calls
    that the plugin has not already written."""
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and not last.tool_calls and not is_moderated(last):
        return last
    return None


def blocked_reply(text: str, stage: str, action: str = "block") -> AIMessage:
    return AIMessage(
        id=f"guardrails-{uuid.uuid4().hex}",
        content=text,
        response_metadata={MARKER: {"stage": stage, "action": action}},
    )


M = TypeVar("M", bound=BaseMessage)


def marked(message: M, stage: str, action: str, text: str | None = None) -> M:
    """``message`` with the marker (and new content when ``text`` is given) and the same id, so
    ``add_messages`` replaces it in state."""
    metadata = {**(getattr(message, "response_metadata", None) or {}), MARKER: {"stage": stage, "action": action}}
    update: dict[str, Any] = {"response_metadata": metadata}
    if text is not None:
        update["content"] = text
    return message.model_copy(update=update)


def rewritten(message: M, text: str, stage: str, action: str) -> M:
    return marked(message, stage, action, text)
