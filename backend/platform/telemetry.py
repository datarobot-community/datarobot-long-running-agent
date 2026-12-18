"""OpenTelemetry metrics, traces and logs exported to DataRobot, scoped to one entity.

Instruments are module globals on the OTel API's proxy meter, so callers can record into
them unconditionally; nothing is exported unless ``configure`` installs a provider.
DataRobot's OTLP intake requires DELTA temporality and identifies the owning entity by the
``X-DataRobot-Entity-Id`` header: ``workload-<WORKLOAD_ID>`` when deployed, else (a dev run)
``experiment_container-<DATAROBOT_USE_CASE_ID>``, the use case, else nothing is exported
over OTLP (see ``otel_entity``).

Metrics (``OTEL_METRICS_ENABLED``), traces (``OTEL_TRACES_ENABLED``) and logs
(``OTEL_LOGS_ENABLED``) are switched on separately. The GenAI spans themselves are emitted
by ``tracing``; this module only builds and installs the providers.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Protocol, override

from opentelemetry import metrics, trace

from ..config import Settings

if TYPE_CHECKING:
    from fastapi.telemetry import TelemetryConfig
    from opentelemetry.sdk.metrics.view import View

logger = logging.getLogger(__name__)

# Seconds-scale buckets; the SDK defaults (0, 5, 10, 25, ...) are too coarse for percentiles.
SECONDS_BUCKETS = (0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 15, 20, 30, 45, 60, 90, 120)
# Park time: a second to a week.
PARKED_BUCKETS = (1, 10, 60, 300, 900, 1800, 3600, 14400, 43200, 86400, 259200, 604800)
# The agent.* histograms on SECONDS_BUCKETS, listed: an "agent.*" wildcard would also match
# agent.run.parked.duration and give it a second stream.
SECONDS_HISTOGRAMS = ("agent.run.duration", "agent.run.ttft", "agent.persistence.duration")

_meter = metrics.get_meter("agent-app")

# Separate success / failure counters (rather than one counter with an outcome attribute)
# so each can be charted on its own in the workload's metric configs.
runs_started = _meter.create_counter("agent.runs.started", description="Agent runs started")
runs_succeeded = _meter.create_counter("agent.runs.succeeded", description="Runs that ended with RUN_FINISHED")
runs_failed = _meter.create_counter("agent.runs.failed", description="Runs that errored or were cancelled")
runs_active = _meter.create_up_down_counter("agent.runs.active", description="Runs in progress")
run_duration = _meter.create_histogram("agent.run.duration", unit="s", description="Run wall time")
run_ttft = _meter.create_histogram("agent.run.ttft", unit="s", description="Time to first text token")
persistence_duration = _meter.create_histogram(
    "agent.persistence.duration", unit="s", description="Memory Service time per operation"
)
# Pause and resume, by interrupt reason (the AG-UI ``reason``: tool_approval,
# credential_required, ...). One count per distinct reason in a pause.
runs_parked = _meter.create_counter("agent.runs.parked", description="Runs that ended paused, by interrupt reason")
runs_resumed = _meter.create_counter("agent.runs.resumed", description="Runs started on a paused thread, by reason")
run_parked_duration = _meter.create_histogram(
    "agent.run.parked.duration", unit="s", description="Time a run spent paused before it resumed, by reason"
)
# Runs a plugin ended early with a normal reply (reason, e.g. run_limit; limit). The base
# can't tell these from an answer, so the plugin records them.
runs_stopped = _meter.create_counter("agent.runs.stopped", description="Runs a plugin stopped early, by reason")
# Retries from backend.platform.resilience. component: memory | llm; reason: the status code, the error
# kind (connect, read_timeout, ...) or ttft. LLM SDK retries (max_retries) aren't seen here.
retries = _meter.create_counter("agent.retries", description="Retried calls, by component and reason")

# OTel GenAI semconv client metrics, recorded by tracing.GenAITracingCallbacks.
# Token buckets follow the semconv's advice (powers of 4, up to ~4M tokens).
TOKEN_BUCKETS = (1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304)
token_usage = _meter.create_histogram(
    "gen_ai.client.token.usage", unit="{token}", description="Input and output tokens per model call"
)
operation_duration = _meter.create_histogram(
    "gen_ai.client.operation.duration", unit="s", description="GenAI operation duration"
)


@contextmanager
def timed_persistence(op: str) -> Generator[None]:
    started = time.perf_counter()
    try:
        yield
    finally:
        persistence_duration.record(time.perf_counter() - started, {"op": op})


def retry_recorder(component: str) -> Callable[[str, int], None]:
    """An ``on_retry(reason, attempt)`` hook that counts into ``agent.retries``."""

    def record(reason: str, attempt: int) -> None:
        retries.add(1, {"component": component, "reason": reason})

    return record


def resource(settings: Settings):
    from opentelemetry.sdk.resources import Resource

    attributes = {"service.name": "agent-app", "datarobot.workload.id": settings.workload_id or "local"}
    if not settings.workload_id and settings.use_case_id:
        attributes["datarobot.use_case.id"] = settings.use_case_id
    return Resource.create(attributes)


def metric_views() -> list[View]:
    """Explicit buckets: the SDK defaults (0, 5, 10, 25, ...) are too coarse for percentiles."""
    from opentelemetry.sdk.metrics import Histogram
    from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View

    return [
        *(
            View(
                instrument_type=Histogram,
                instrument_name=name,
                aggregation=ExplicitBucketHistogramAggregation(SECONDS_BUCKETS),
            )
            for name in SECONDS_HISTOGRAMS
        ),
        View(
            instrument_type=Histogram,
            instrument_name="agent.run.parked.duration",
            aggregation=ExplicitBucketHistogramAggregation(PARKED_BUCKETS),
        ),
        View(
            instrument_type=Histogram,
            instrument_name="gen_ai.client.token.usage",
            aggregation=ExplicitBucketHistogramAggregation(TOKEN_BUCKETS),
        ),
        View(
            instrument_type=Histogram,
            instrument_name="gen_ai.client.operation.duration",
            aggregation=ExplicitBucketHistogramAggregation(SECONDS_BUCKETS),
        ),
    ]


def otel_entity(settings: Settings) -> str | None:
    """The DataRobot entity OTLP data is filed under: the workload when deployed, else the
    use case (a dev run; the Agentic Starter's ``experiment_container-<id>`` form), else None."""
    if settings.workload_id:
        return f"workload-{settings.workload_id}"
    if settings.use_case_id:
        return f"experiment_container-{settings.use_case_id}"
    return None


def _otlp_entity(settings: Settings, signal: str) -> str | None:
    """``otel_entity``, warning that ``signal`` won't export over OTLP when there is none."""
    entity = otel_entity(settings)
    if entity is None:
        logger.warning(
            "OTEL %s enabled but neither WORKLOAD_ID nor DATAROBOT_USE_CASE_ID is set; not exporting over OTLP", signal
        )
    return entity


def _entity_headers(entity: str, settings: Settings) -> dict[str, Any]:
    """The OTLP exporters' ``headers`` and ``session``: the session reads the app token on each
    export, since a workload identity token is refreshed (``Settings.app_token``)."""
    import requests

    def auth(request: requests.PreparedRequest) -> requests.PreparedRequest:
        request.headers["X-DataRobot-Api-Key"] = settings.app_token
        return request

    session = requests.Session()
    session.auth = auth
    return {"headers": {"X-DataRobot-Entity-Id": entity}, "session": session}


class _Stoppable(Protocol):
    def shutdown(self) -> object: ...


# The providers (and the log handler) configure() installed, so shutdown() stops only those
# (never, say, one a test harness installed).
_installed: list[_Stoppable] = []


def configure(settings: Settings) -> None:
    _configure_metrics(settings)
    _configure_traces(settings)
    _configure_logs(settings)


def _configure_metrics(settings: Settings) -> None:
    if not settings.otel_metrics_enabled:
        return
    if (entity := _otlp_entity(settings, "metrics")) is None:
        return
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.sdk.metrics import Counter, Histogram, MeterProvider, ObservableCounter, UpDownCounter
    from opentelemetry.sdk.metrics.export import AggregationTemporality, PeriodicExportingMetricReader

    endpoint = settings.otel_endpoint
    exporter = OTLPMetricExporter(
        endpoint=f"{endpoint}/v1/metrics",
        **_entity_headers(entity, settings),
        preferred_temporality={
            Counter: AggregationTemporality.DELTA,
            UpDownCounter: AggregationTemporality.CUMULATIVE,
            Histogram: AggregationTemporality.DELTA,
            ObservableCounter: AggregationTemporality.DELTA,
        },
    )
    reader = PeriodicExportingMetricReader(exporter, export_interval_millis=settings.otel_export_interval_ms)
    provider = MeterProvider(metric_readers=[reader], resource=resource(settings), views=metric_views())
    metrics.set_meter_provider(provider)
    _installed.append(provider)
    logger.info("Exporting OTEL metrics to %s as %s", endpoint, entity)


def exporter_kinds(settings: Settings) -> list[str]:
    """``OTEL_TRACES_EXPORTER`` as a comma list (``otlp``, ``console``, ``none``), as in the SDK."""
    kinds = [k.strip().lower() for k in settings.otel_traces_exporter.split(",") if k.strip()]
    return list(dict.fromkeys(k for k in kinds if k != "none"))


def span_exporter(settings: Settings, kind: str):
    """The span exporter for one ``OTEL_TRACES_EXPORTER`` value (otlp | console), or None."""
    if kind == "console":
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter

        return ConsoleSpanExporter()
    if kind == "otlp":
        if (entity := _otlp_entity(settings, "traces")) is None:
            return None
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        return OTLPSpanExporter(endpoint=f"{settings.otel_endpoint}/v1/traces", **_entity_headers(entity, settings))
    logger.warning("Unknown OTEL_TRACES_EXPORTER value %r; ignored", kind)
    return None


def build_tracer_provider(settings: Settings):
    """A TracerProvider for ``settings``, or None when tracing is off or nothing would
    export. Installs nothing."""
    if not settings.otel_traces_enabled:
        return None
    exporters = [(k, e) for k in exporter_kinds(settings) if (e := span_exporter(settings, k)) is not None]
    if not exporters:
        return None
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

    provider = TracerProvider(resource=resource(settings))
    for kind, exporter in exporters:
        # Console output is for local runs: print each span as it ends.
        simple = kind == "console" or settings.otel_span_processor == "simple"
        processor = SimpleSpanProcessor if simple else BatchSpanProcessor
        provider.add_span_processor(processor(exporter))
    return provider


def _configure_traces(settings: Settings) -> None:
    provider = build_tracer_provider(settings)
    if provider is None:
        return
    trace.set_tracer_provider(provider)
    _installed.append(provider)
    if "otlp" in exporter_kinds(settings) and (entity := otel_entity(settings)) is not None:
        logger.info("Exporting OTEL traces (%s) as %s", settings.otel_traces_exporter, entity)
    else:
        logger.info("Exporting OTEL traces (%s)", settings.otel_traces_exporter)


# Set while _SafeLoggingHandler is emitting, so a record logged from inside the OTel log
# pipeline (on this thread) is dropped rather than fed back into it.
_emitting_log: ContextVar[bool] = ContextVar("otel_log_emitting", default=False)
# The SDK's batch processors export on threads named OtelBatch<Span|LogRecord|...>RecordProcessor.
_OTEL_BATCH_THREAD = "OtelBatch"
# Set on a LogRecord once _SafeLoggingHandler has handled it.
_SENT_ATTR = "_otel_log_sent"


def _log_handler_class():
    # opentelemetry-instrumentation-logging's handler: the SDK's own LoggingHandler is
    # deprecated (opentelemetry-sdk 1.45) in its favour.
    from opentelemetry.instrumentation.logging.handler import LoggingHandler

    class _SafeLoggingHandler(LoggingHandler):
        """The OTel ``LoggingHandler``, minus feedback and minus raising. Dropped: records the
        OTel SDK logs about itself, records logged on its batch export threads (the exporter's
        HTTP stack), and records logged while emitting. Otherwise a failing export would log,
        export, fail and log again. A record that can't be translated (a bad format string,
        say) goes to ``handleError``, as with the stdlib handlers, instead of raising into the
        caller's ``logger.info``."""

        @override
        def emit(self, record: logging.LogRecord) -> None:
            if (
                _emitting_log.get()
                or record.name.startswith("opentelemetry")
                or threading.current_thread().name.startswith(_OTEL_BATCH_THREAD)
                # Already sent from another logger this handler is on (``uvicorn`` when it
                # propagates to the root, as it does outside uvicorn's own logging config).
                or getattr(record, _SENT_ATTR, False)
            ):
                return
            token = _emitting_log.set(True)
            try:
                super().emit(record)
            except Exception:
                self.handleError(record)
            finally:
                _emitting_log.reset(token)
                # After emitting: the handler sends the record's extra attributes as log
                # attributes, and this marker must not be one of them.
                setattr(record, _SENT_ATTR, True)

    return _SafeLoggingHandler


# Loggers the handler goes on: the root, plus uvicorn's, which doesn't propagate under its
# default LOGGING_CONFIG (``uvicorn.error``, with "Exception in ASGI application" tracebacks,
# propagates only as far as ``uvicorn``). The access log (``uvicorn.access``) stays out.
LOG_HANDLER_LOGGERS = ("", "uvicorn")


class _AttachedHandler:
    """Puts a handler on ``LOG_HANDLER_LOGGERS`` and takes it off on ``shutdown``, so
    ``_installed`` undoes it."""

    def __init__(self, handler: logging.Handler) -> None:
        self.handler = handler
        for name in LOG_HANDLER_LOGGERS:
            logging.getLogger(name).addHandler(handler)

    def shutdown(self) -> None:
        for name in LOG_HANDLER_LOGGERS:
            logging.getLogger(name).removeHandler(self.handler)


def build_logger_provider(settings: Settings):
    """A LoggerProvider exporting OTLP logs for ``settings``, or None when logs are off or
    there is no entity. Installs nothing."""
    if not settings.otel_logs_enabled:
        return None
    if (entity := _otlp_entity(settings, "logs")) is None:
        return None
    from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import BatchLogRecordProcessor

    provider = LoggerProvider(resource=resource(settings))
    exporter = OTLPLogExporter(endpoint=f"{settings.otel_endpoint}/v1/logs", **_entity_headers(entity, settings))
    provider.add_log_record_processor(BatchLogRecordProcessor(exporter))
    return provider


def _configure_logs(settings: Settings) -> None:
    """Send the root (and uvicorn) logger's records (INFO and up) out as OTLP logs too. The stdio handler
    ``backend.main`` sets up stays, so the terminal output doesn't change."""
    provider = build_logger_provider(settings)
    if provider is None:
        return
    from opentelemetry._logs import set_logger_provider

    set_logger_provider(provider)
    _installed.append(provider)
    # After the provider, so shutdown() (last in, first out) detaches the handler first.
    _installed.append(_AttachedHandler(_log_handler_class()(level=logging.INFO, logger_provider=provider)))
    logger.info("Exporting OTEL logs to %s as %s", settings.otel_endpoint, otel_entity(settings))


# FastAPI's native telemetry (fastapi>=0.143) traces every request through the global tracer
# provider once one is installed, even without the instrumentor. Keep the GenAI trace tree
# rooted at invoke_agent: no HTTP server or FastAPI operation spans. Its native metrics
# keep their defaults (they turn off when instrument_app is used).
FASTAPI_TELEMETRY: TelemetryConfig = {"tracing": False, "operation_spans": False}


def instrument_app(app) -> None:
    """HTTP server metrics (``http.server.request.duration`` by route and status code)."""
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    # Metrics only: with a tracer provider installed it would also emit an HTTP server span
    # per request plus an ASGI "http send" span per SSE event (thousands per run), and
    # invoke_agent would stop being the trace root.
    FastAPIInstrumentor.instrument_app(app, excluded_urls="/health$", tracer_provider=trace.NoOpTracerProvider())


def shutdown() -> None:
    """Flush and stop the providers ``configure`` installed (and only those)."""
    while _installed:
        try:
            _installed.pop().shutdown()
        except Exception:
            # One failing provider must not leave the ones before it unflushed.
            logger.exception("OTEL provider shutdown failed")
