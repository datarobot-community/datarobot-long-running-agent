"""Shared fixtures: an in-memory Memory Service and a MemoryContext wired to it, plus
in-memory OpenTelemetry span and metric capture."""

from __future__ import annotations

import dataclasses

import pytest
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import Counter, Histogram, MeterProvider, UpDownCounter
from opentelemetry.sdk.metrics.export import AggregationTemporality, InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from backend import graph
from backend.config import Settings
from backend.loader import load_profile
from backend.platform import telemetry
from backend.platform.memory import MemoryContext
from tests.fakes.memory import ENDPOINT, SPACE_ID, FakeMemoryService

# Shared fixtures that live outside conftest (offline_dome for the guardrails tests).
pytest_plugins = ["tests.fakes.guardrails"]

# The OTel global providers can be set once per process, so they are installed here, at
# import, before any test (or create_app) could install another. Only tests install the
# in-memory exporter; OTEL_TRACES_EXPORTER has no such value.
SPANS = InMemorySpanExporter()
trace.set_tracer_provider(_tracer_provider := TracerProvider())
_tracer_provider.add_span_processor(SimpleSpanProcessor(SPANS))
# DELTA like production, so each collect() returns only what was recorded since the last.
METRICS = InMemoryMetricReader(
    preferred_temporality={
        Counter: AggregationTemporality.DELTA,
        UpDownCounter: AggregationTemporality.CUMULATIVE,
        Histogram: AggregationTemporality.DELTA,
    }
)
metrics.set_meter_provider(MeterProvider(metric_readers=[METRICS], views=telemetry.metric_views()))

_OTEL_ENV = (
    "OTEL_METRICS_ENABLED",
    "OTEL_TRACES_ENABLED",
    "OTEL_TRACES_EXPORTER",
    "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT",
    "OTEL_LOGS_ENABLED",
    "WORKLOAD_ID",
    "DATAROBOT_USE_CASE_ID",
    "DATAROBOT_DEFAULT_USE_CASE",
    "DATAROBOT_OTEL_ENDPOINT",
)


@pytest.fixture(autouse=True, scope="session")
def _default_profile_without_graph_py():
    """Host and plugin tests build the default profile (agent/'s prompt, tools, skills and
    subagents) through the host's default deep agent (``graph.deep_agent``), not
    ``agent/graph.py``. That file is yours to replace with your own LangGraph graph, and doing
    so mustn't break tests of host behaviour. ``AGENT_PROFILE=template`` is agent/ as it is,
    graph.py included; the template tests in tests/backend/test_graph_factory.py use it."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(graph.PROFILES, "default", lambda: dataclasses.replace(load_profile("agent"), graph_factory=None))
        mp.setitem(graph.PROFILES, "template", lambda: load_profile("agent"))
        graph.get_profile.cache_clear()
        yield
    graph.get_profile.cache_clear()


@pytest.fixture(autouse=True)
def _no_otel_env(monkeypatch):
    """A developer shell or .env must not switch telemetry on inside tests."""
    for name in _OTEL_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def spans() -> InMemorySpanExporter:
    SPANS.clear()
    return SPANS


@pytest.fixture
def metric_reader() -> InMemoryMetricReader:
    METRICS.get_metrics_data()  # drain: the test sees only its own recordings
    return METRICS


def fake_settings(**overrides) -> Settings:
    values = {"datarobot_endpoint": ENDPOINT, "datarobot_api_token": "t", "memory_space_id": SPACE_ID}
    return Settings(**{**values, **overrides})


@pytest.fixture
def fake() -> FakeMemoryService:
    return FakeMemoryService()


@pytest.fixture
async def memory(fake: FakeMemoryService):
    """A MemoryContext over the fake, with the space already resolved and calls reset."""
    context = MemoryContext(fake_settings(), transport=fake.transport)
    await context.space()
    fake.reset_calls()
    yield context
    await context.aclose()


@pytest.fixture(autouse=True)
def _bare_profile(monkeypatch):
    """AGENT_PROFILE=bare: no app tools (deepagents' built-ins stay), for tests that need an
    agent with nothing of the profile's own."""
    from backend import graph

    monkeypatch.setitem(graph.PROFILES, "bare", lambda: graph.Profile("You are a concise, helpful assistant."))
