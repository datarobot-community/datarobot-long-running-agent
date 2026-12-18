"""Shared fixtures: an in-memory Memory Service and a MemoryContext wired to it, plus
in-memory OpenTelemetry span and metric capture."""

from __future__ import annotations

import dataclasses
import gc
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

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

# Shared fixtures that live outside conftest (offline_dome for the guardrails tests, proxy_env).
pytest_plugins = ["tests.fakes.guardrails", "tests.fakes.proxies"]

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
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "DATAROBOT_OTEL_SPAN_PROCESSOR",
)


@pytest.fixture(autouse=True, scope="session")
def default_profile_without_graph_py():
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


def _dotenv_names(path: Path = Path(".env")) -> list[str]:
    """The variable names ``.env`` sets."""
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    return re.findall(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=", text, re.MULTILINE)


_DOTENV = _dotenv_names()


@pytest.fixture(autouse=True)
def no_dotenv(request, monkeypatch):
    """Task loads .env for every command; unit tests run without its variables. tests/e2e keeps
    them: it talks to a real backend."""
    if "e2e" not in request.node.path.parts:
        for name in _DOTENV:
            monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def no_otel_env(request, monkeypatch):
    """A developer shell or .env must not switch telemetry on inside tests. E2E tests keep it: the
    backends they start (test_restart.py) and their span check read it."""
    if "e2e" not in request.node.path.parts:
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


@pytest.fixture
def no_gc():
    """No automatic garbage collection during the test. Heartbeat tests shrink the stale window
    to tens of milliseconds, and a full collection in a busy test run stops the event loop for
    hundreds, long enough to read a live record as stale."""
    gc.disable()
    yield
    gc.enable()


def fake_settings(plugins: Iterable[object] = (), **values: Any) -> Settings:
    """Settings as ``values`` (keys and plain dicts, as in workflow.yaml), with ``plugins``'
    sections; no file, no env."""
    from backend.config import settings_model
    from backend.extensions import config_sections

    base = {"datarobot_endpoint": ENDPOINT, "datarobot_api_token": "t", "memory_space_id": SPACE_ID}
    return settings_model(config_sections(plugins)).model_validate({**base, **values})


def env_settings(plugins: Iterable[object] = (), **values: Any) -> Settings:
    """Settings read from env as the app reads them (``load_settings``, no file), with the endpoint,
    token and space of ``fake_settings`` when env doesn't set them."""
    import os
    from pathlib import Path

    from backend.extensions import load_settings

    base = {"DATAROBOT_ENDPOINT": ENDPOINT, "DATAROBOT_API_TOKEN": "t", "MEMORY_SPACE_ID": SPACE_ID}
    return load_settings(plugins, Path("no-workflow.yaml"), {**base, **os.environ}, **values)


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
def bare_profile(monkeypatch):
    """AGENT_PROFILE=bare: no app tools (deepagents' built-ins stay), for tests that need an
    agent with nothing of the profile's own."""
    from backend import graph

    monkeypatch.setitem(graph.PROFILES, "bare", lambda: graph.Profile("You are a concise, helpful assistant."))


@pytest.fixture
def extras_installed(monkeypatch):
    """Every plugin's extra counts as installed, so tests of the loader's own rules (order, names,
    settings) run without the plugins' libraries: a ``plugin()`` factory imports none of them."""
    from backend import extensions

    monkeypatch.setattr(extensions, "_installed", lambda distribution: True)
