"""telemetry.configure: nothing installed by default; providers built from settings (never installed here)."""

from __future__ import annotations

import logging
import threading

import pytest
import requests
from opentelemetry import metrics, trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter

from backend.platform import telemetry
from tests.conftest import env_settings, fake_settings


def test_flags_off_installs_nothing(monkeypatch):
    def refuse(_provider):
        raise AssertionError("a provider was installed")

    monkeypatch.setattr(trace, "set_tracer_provider", refuse)
    monkeypatch.setattr(metrics, "set_meter_provider", refuse)
    settings = fake_settings()
    assert not settings.otel_traces_enabled and not settings.otel_metrics_enabled
    assert not settings.otel_capture_message_content
    telemetry.configure(settings)
    assert telemetry.build_tracer_provider(settings) is None


def test_env_flags(monkeypatch):
    monkeypatch.setenv("OTEL_TRACES_ENABLED", "true")
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "console")
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "True")
    settings = env_settings()
    assert settings.otel_traces_enabled and settings.otel_traces_exporter == "console"
    assert settings.otel_capture_message_content


def test_otlp_without_an_entity_does_not_export(caplog):
    with caplog.at_level(logging.WARNING):
        assert telemetry.build_tracer_provider(fake_settings(otel_traces_enabled=True)) is None
    assert "neither WORKLOAD_ID nor DATAROBOT_USE_CASE_ID is set" in caplog.text


@pytest.mark.parametrize(
    ("workload_id", "use_case_id", "entity"),
    [
        ("w1", None, "workload-w1"),
        ("w1", "uc1", "workload-w1"),
        (None, "uc1", "experiment_container-uc1"),
        (None, None, None),
    ],
)
def test_entity_is_the_workload_then_the_use_case(workload_id, use_case_id, entity):
    assert telemetry.otel_entity(fake_settings(workload_id=workload_id, use_case_id=use_case_id)) == entity


def test_otel_endpoint_prefers_ours_then_workload_apis_then_the_derived_one(monkeypatch):
    settings = fake_settings(datarobot_endpoint="https://dr.example/api/v2")
    assert settings.otel_endpoint == "https://dr.example/otel"
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://relay:4315/")
    assert settings.otel_endpoint == "http://relay:4315"
    monkeypatch.setenv("DATAROBOT_OTEL_ENDPOINT", "http://local:4318/otel")
    assert settings.otel_endpoint == "http://local:4318/otel"


def test_use_case_settings(monkeypatch):
    # DATAROBOT_DEFAULT_USE_CASE is the infra/ stack's input, unchecked here: never the entity.
    monkeypatch.setenv("DATAROBOT_DEFAULT_USE_CASE", "picked")
    assert env_settings().use_case_id is None
    monkeypatch.setenv("DATAROBOT_USE_CASE_ID", "resolved")
    assert env_settings().use_case_id == "resolved"
    monkeypatch.delenv("DATAROBOT_USE_CASE_ID")
    assert env_settings().use_case_id is None
    assert not env_settings().otel_logs_enabled
    monkeypatch.setenv("OTEL_LOGS_ENABLED", "true")
    assert env_settings().otel_logs_enabled


def test_resource_names_the_use_case_only_when_it_is_the_entity():
    attributes = telemetry.resource(fake_settings(use_case_id="uc1")).attributes
    assert attributes["datarobot.use_case.id"] == "uc1" and attributes["datarobot.workload.id"] == "local"
    attributes = telemetry.resource(fake_settings(workload_id="w1", use_case_id="uc1")).attributes
    assert "datarobot.use_case.id" not in attributes and attributes["datarobot.workload.id"] == "w1"
    assert "datarobot.use_case.id" not in telemetry.resource(fake_settings()).attributes


def test_console_provider():
    provider = telemetry.build_tracer_provider(fake_settings(otel_traces_enabled=True, otel_traces_exporter="console"))
    assert isinstance(provider, TracerProvider)
    assert provider.resource.attributes["service.name"] == "agent-app"
    assert provider.resource.attributes["datarobot.workload.id"] == "local"
    provider.shutdown()


@pytest.mark.parametrize("kind", ["none", "bogus", "", " , none"])
def test_no_exporter(kind):
    assert telemetry.build_tracer_provider(fake_settings(otel_traces_enabled=True, otel_traces_exporter=kind)) is None


def sent(kwargs: dict) -> dict:
    """An exporter's kwargs as an export sends them: its headers and the token its session adds."""
    request = kwargs["session"].auth(requests.Request("POST", "http://fake").prepare())
    headers = {**kwargs["headers"], "X-DataRobot-Api-Key": request.headers["X-DataRobot-Api-Key"]}
    return {k: v for k, v in kwargs.items() if k != "session"} | {"headers": headers}


def test_otlp_exporter_reads_the_token_on_each_export(monkeypatch):
    import opentelemetry.exporter.otlp.proto.http.trace_exporter as otlp

    seen = {}
    monkeypatch.setattr(otlp, "OTLPSpanExporter", lambda **kwargs: seen.update(kwargs))
    settings = fake_settings(otel_traces_enabled=True, workload_id="w1")
    telemetry.span_exporter(settings, "otlp")
    monkeypatch.setattr(type(settings), "app_token", property(lambda _: "refreshed"))
    assert sent(seen)["headers"]["X-DataRobot-Api-Key"] == "refreshed"


def test_otlp_exporter_targets_the_workload(monkeypatch):
    import opentelemetry.exporter.otlp.proto.http.trace_exporter as otlp

    seen = {}
    monkeypatch.setattr(otlp, "OTLPSpanExporter", lambda **kwargs: seen.update(kwargs) or "exporter")
    assert telemetry.span_exporter(fake_settings(otel_traces_enabled=True, workload_id="w1"), "otlp") == "exporter"
    assert sent(seen) == {
        "endpoint": "http://fake/otel/v1/traces",
        "headers": {"X-DataRobot-Api-Key": "t", "X-DataRobot-Entity-Id": "workload-w1"},
    }
    assert isinstance(telemetry.span_exporter(fake_settings(), "console"), ConsoleSpanExporter)


def test_otlp_exporter_targets_the_use_case_without_a_workload(monkeypatch):
    import opentelemetry.exporter.otlp.proto.http.trace_exporter as otlp

    seen = {}
    monkeypatch.setattr(otlp, "OTLPSpanExporter", lambda **kwargs: seen.update(kwargs) or "exporter")
    assert telemetry.span_exporter(fake_settings(otel_traces_enabled=True, use_case_id="uc1"), "otlp") == "exporter"
    assert sent(seen) == {
        "endpoint": "http://fake/otel/v1/traces",
        "headers": {"X-DataRobot-Api-Key": "t", "X-DataRobot-Entity-Id": "experiment_container-uc1"},
    }


@pytest.mark.parametrize(
    ("workload_id", "use_case_id", "entity"),
    [("w1", "uc1", "workload-w1"), (None, "uc1", "experiment_container-uc1")],
)
def test_metrics_export_to_the_entity(monkeypatch, workload_id, use_case_id, entity):
    import opentelemetry.exporter.otlp.proto.http.metric_exporter as otlp
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    seen, installed = {}, []
    monkeypatch.setattr(otlp, "OTLPMetricExporter", lambda **kwargs: seen.update(kwargs))
    monkeypatch.setattr(
        "opentelemetry.sdk.metrics.export.PeriodicExportingMetricReader", lambda exporter, **_: InMemoryMetricReader()
    )
    monkeypatch.setattr(metrics, "set_meter_provider", installed.append)
    monkeypatch.setattr(telemetry, "_installed", [])
    telemetry._configure_metrics(
        fake_settings(otel_metrics_enabled=True, workload_id=workload_id, use_case_id=use_case_id)
    )
    assert seen["endpoint"] == "http://fake/otel/v1/metrics"
    assert sent(seen)["headers"] == {"X-DataRobot-Api-Key": "t", "X-DataRobot-Entity-Id": entity}
    (provider,) = installed
    assert isinstance(provider, MeterProvider) and telemetry._installed == [provider]
    provider.shutdown()


def test_metrics_without_an_entity_do_not_export(monkeypatch, caplog):
    monkeypatch.setattr(metrics, "set_meter_provider", lambda _p: pytest.fail("a meter provider was installed"))
    with caplog.at_level(logging.WARNING):
        telemetry._configure_metrics(fake_settings(otel_metrics_enabled=True))
    assert "OTEL metrics enabled but neither WORKLOAD_ID nor DATAROBOT_USE_CASE_ID is set" in caplog.text


@pytest.mark.parametrize(
    ("value", "kinds"),
    [
        ("otlp", ["otlp"]),
        ("otlp,console", ["otlp", "console"]),
        (" Console , otlp ,console", ["console", "otlp"]),
        ("none", []),
        ("none,console", ["console"]),
        ("", []),
    ],
)
def test_exporter_is_a_comma_list(value, kinds):
    assert telemetry.exporter_kinds(fake_settings(otel_traces_exporter=value)) == kinds


def test_otlp_and_console_together(monkeypatch):
    import opentelemetry.exporter.otlp.proto.http.trace_exporter as otlp
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

    monkeypatch.setattr(otlp, "OTLPSpanExporter", lambda **kwargs: ConsoleSpanExporter())
    settings = fake_settings(otel_traces_enabled=True, otel_traces_exporter="otlp,console", workload_id="w1")
    provider = telemetry.build_tracer_provider(settings)
    processors = provider._active_span_processor._span_processors  # private API
    assert [type(p) for p in processors] == [BatchSpanProcessor, SimpleSpanProcessor]
    provider.shutdown()

    settings = fake_settings(otel_traces_enabled=True, workload_id="w1", otel_span_processor="simple")
    provider = telemetry.build_tracer_provider(settings)
    assert [type(p) for p in provider._active_span_processor._span_processors] == [SimpleSpanProcessor]
    provider.shutdown()

    # A bad or unusable entry is skipped, not a reason to drop the others.
    settings = fake_settings(otel_traces_enabled=True, otel_traces_exporter="bogus,otlp,console")
    provider = telemetry.build_tracer_provider(settings)  # otlp without WORKLOAD_ID: skipped
    assert [type(p) for p in provider._active_span_processor._span_processors] == [SimpleSpanProcessor]
    provider.shutdown()


def test_shutdown_stops_only_what_configure_installed(monkeypatch):
    installed = []
    monkeypatch.setattr(trace, "set_tracer_provider", installed.append)
    monkeypatch.setattr(telemetry, "_installed", [])
    global_provider = trace.get_tracer_provider()  # the conftest in-memory provider
    monkeypatch.setattr(global_provider, "shutdown", lambda: pytest.fail("shut down a provider it didn't install"))

    telemetry.shutdown()  # nothing configured: a no-op
    telemetry.configure(fake_settings(otel_traces_enabled=True, otel_traces_exporter="console"))
    (provider,) = installed
    stopped = []
    monkeypatch.setattr(provider, "shutdown", lambda: stopped.append(provider))
    telemetry.shutdown()
    assert stopped == [provider] and telemetry._installed == []
    telemetry.shutdown()
    assert stopped == [provider]


def test_views_use_explicit_buckets():
    views = {v._instrument_name: v._aggregation._boundaries for v in telemetry.metric_views()}
    assert views == {
        "agent.run.duration": telemetry.SECONDS_BUCKETS,
        "agent.run.ttft": telemetry.SECONDS_BUCKETS,
        "agent.persistence.duration": telemetry.SECONDS_BUCKETS,
        "agent.run.parked.duration": telemetry.PARKED_BUCKETS,
        "gen_ai.client.token.usage": telemetry.TOKEN_BUCKETS,
        "gen_ai.client.operation.duration": telemetry.SECONDS_BUCKETS,
    }


def test_http_requests_emit_no_spans(spans, tmp_path):
    """With a tracer provider installed, FastAPI's native telemetry must not add HTTP spans."""
    from fastapi.testclient import TestClient

    from backend.server.factory import create_app

    client = TestClient(create_app(fake_settings(static_dir=str(tmp_path))))
    assert client.get("/health").status_code == 200
    assert spans.get_finished_spans() == ()


# --- logs ---


@pytest.fixture
def root_handlers():
    """The root logger's handlers before the test; any the test leaves behind fail it."""
    before = list(logging.getLogger().handlers)
    yield before
    after = logging.getLogger().handlers
    leaked = [h for h in after if h not in before]
    for handler in leaked:
        logging.getLogger().removeHandler(handler)
    assert not leaked, f"handlers left on the root logger: {leaked}"


@pytest.fixture
def log_provider_installs(monkeypatch):
    import opentelemetry._logs as logs_api

    installed = []
    monkeypatch.setattr(logs_api, "set_logger_provider", installed.append)
    monkeypatch.setattr(telemetry, "_installed", [])
    return installed


def test_logs_off_installs_nothing(log_provider_installs, root_handlers):
    telemetry.configure(fake_settings(workload_id="w1", use_case_id="uc1"))
    assert log_provider_installs == [] and telemetry._installed == []
    assert logging.getLogger().handlers == root_handlers


def test_logs_without_an_entity_do_not_export(log_provider_installs, root_handlers, caplog):
    with caplog.at_level(logging.WARNING):
        telemetry.configure(fake_settings(otel_logs_enabled=True))
    assert "OTEL logs enabled but neither WORKLOAD_ID nor DATAROBOT_USE_CASE_ID is set" in caplog.text
    assert log_provider_installs == [] and logging.getLogger().handlers == root_handlers


@pytest.mark.parametrize(
    ("workload_id", "use_case_id", "entity"),
    [("w1", None, "workload-w1"), (None, "uc1", "experiment_container-uc1")],
)
def test_logs_export_to_the_entity(
    monkeypatch, caplog, log_provider_installs, root_handlers, workload_id, use_case_id, entity
):
    import opentelemetry.exporter.otlp.proto.http._log_exporter as otlp
    from opentelemetry.instrumentation.logging.handler import LoggingHandler
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter

    seen = {}
    memory = InMemoryLogRecordExporter()
    monkeypatch.setattr(otlp, "OTLPLogExporter", lambda **kwargs: seen.update(kwargs) or memory)
    telemetry.configure(fake_settings(otel_logs_enabled=True, workload_id=workload_id, use_case_id=use_case_id))

    assert sent(seen) == {
        "endpoint": "http://fake/otel/v1/logs",
        "headers": {"X-DataRobot-Api-Key": "t", "X-DataRobot-Entity-Id": entity},
    }
    (provider,) = log_provider_installs
    assert isinstance(provider, LoggerProvider)
    (handler,) = [h for h in logging.getLogger().handlers if h not in root_handlers]
    assert isinstance(handler, LoggingHandler) and handler.level == logging.INFO
    assert handler in logging.getLogger("uvicorn").handlers

    caplog.set_level(logging.DEBUG, "backend.test")  # so the handler's INFO level is what drops it
    logging.getLogger("backend.test").warning("hello %s", "otel")
    logging.getLogger("backend.test").debug("below INFO: not exported")
    provider.force_flush()
    (record,) = memory.get_finished_logs()
    assert record.log_record.body == "hello otel"
    assert record.resource.attributes["service.name"] == "agent-app"

    stopped = []
    monkeypatch.setattr(provider, "shutdown", lambda: stopped.append(provider))
    telemetry.shutdown()
    assert stopped == [provider] and telemetry._installed == []
    assert logging.getLogger().handlers == root_handlers
    assert handler not in logging.getLogger("uvicorn").handlers


def test_log_handler_drops_its_own_feedback(monkeypatch):
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor

    memory = InMemoryLogRecordExporter()
    provider = LoggerProvider()
    provider.add_log_record_processor(SimpleLogRecordProcessor(memory))
    handler = telemetry._log_handler_class()(level=logging.INFO, logger_provider=provider)
    nested = logging.getLogger("backend.nested")
    nested.addHandler(handler)
    nested.propagate = False

    # A record logged while the handler is emitting (here: from inside the export) is dropped,
    # not recursed into.
    original = memory.export

    def export_and_log(batch):
        nested.warning("logged during export")
        return original(batch)

    monkeypatch.setattr(memory, "export", export_and_log)
    try:
        nested.warning("outer")
        handler.emit(
            logging.LogRecord("opentelemetry.exporter", logging.WARNING, __file__, 1, "export failed", None, None)
        )
        # The batch processor's export thread (urllib3 and friends logging a failed export).
        worker = threading.Thread(
            target=nested.warning, args=("from the export thread",), name="OtelBatchLogRecordProcessor"
        )
        worker.start()
        worker.join()
        assert [r.log_record.body for r in memory.get_finished_logs()] == ["outer"]
    finally:
        nested.removeHandler(handler)
        nested.propagate = True
        provider.shutdown()


def _memory_log_handler():
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor

    memory = InMemoryLogRecordExporter()
    provider = LoggerProvider()
    provider.add_log_record_processor(SimpleLogRecordProcessor(memory))
    return telemetry._log_handler_class()(level=logging.INFO, logger_provider=provider), memory, provider


def test_a_malformed_log_call_does_not_raise(monkeypatch):
    handler, memory, provider = _memory_log_handler()
    failed = []
    monkeypatch.setattr(handler, "handleError", failed.append)
    bad = logging.getLogger("backend.bad")
    bad.addHandler(handler)
    bad.propagate = False
    try:
        bad.warning("two args %s %s", "only-one")  # raised TypeError into the caller before
        bad.warning("fine")
        assert [r.msg for r in failed] == ["two args %s %s"]
        assert [r.log_record.body for r in memory.get_finished_logs()] == ["fine"]
    finally:
        bad.removeHandler(handler)
        bad.propagate = True
        provider.shutdown()


@pytest.mark.parametrize("propagate", [False, True])
def test_uvicorn_errors_are_exported_once(monkeypatch, caplog, root_handlers, propagate):
    """uvicorn's default LOGGING_CONFIG stops ``uvicorn`` propagating, so the handler is on it
    too; when it does propagate (outside that config) the record still goes out once."""
    handler, memory, provider = _memory_log_handler()
    monkeypatch.setattr(logging.getLogger("uvicorn"), "propagate", propagate)
    # As uvicorn's LOGGING_CONFIG sets it: INFO, and not propagating to ``uvicorn``. Without the
    # level, pytest's WARNING root would drop the access line before any handler saw it.
    caplog.set_level(logging.INFO, "uvicorn.access")
    monkeypatch.setattr(logging.getLogger("uvicorn.access"), "propagate", False)
    attached = telemetry._AttachedHandler(handler)
    try:
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            logging.getLogger("uvicorn.error").exception("Exception in ASGI application")
        logging.getLogger("uvicorn.access").info("access lines stay out")
        (record,) = memory.get_finished_logs()
        assert record.log_record.body == "Exception in ASGI application"
        assert telemetry._SENT_ATTR not in record.log_record.attributes
        assert record.log_record.attributes["exception.type"] == "RuntimeError"
    finally:
        attached.shutdown()
        provider.shutdown()
    assert handler not in logging.getLogger("uvicorn").handlers


def test_shutdown_carries_on_past_a_failing_provider(monkeypatch, caplog):
    stopped = []

    class Provider:
        def __init__(self, name, fail=False):
            self.name, self.fail = name, fail

        def shutdown(self):
            stopped.append(self.name)
            if self.fail:
                raise RuntimeError("flush failed")

    monkeypatch.setattr(telemetry, "_installed", [Provider("metrics"), Provider("traces", fail=True), Provider("logs")])
    with caplog.at_level(logging.ERROR):
        telemetry.shutdown()
    assert stopped == ["logs", "traces", "metrics"] and telemetry._installed == []
    assert "OTEL provider shutdown failed" in caplog.text


def test_console_and_otlp_traces_without_an_entity_do_not_claim_an_entity(monkeypatch, caplog):
    installed = []
    monkeypatch.setattr(telemetry.trace, "set_tracer_provider", installed.append)
    monkeypatch.setattr(telemetry, "_installed", [])
    with caplog.at_level(logging.INFO):
        telemetry._configure_traces(fake_settings(otel_traces_enabled=True, otel_traces_exporter="otlp,console"))
    (provider,) = installed
    provider.shutdown()
    assert "Exporting OTEL traces (otlp,console)" in caplog.text and "as None" not in caplog.text
