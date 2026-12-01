"""capture.install: tensile capture only with tensile installed and content capture on."""

from __future__ import annotations

import sys

import pytest
import tensile.otel

from backend.platform import capture
from tests.conftest import fake_settings

ON = {
    "otel_capture_message_content": True,
    "otel_traces_enabled": True,
    "otel_logs_enabled": True,
    "otel_traces_exporter": "otlp",
    "use_case_id": "uc1",
    "workload_id": None,
}


@pytest.fixture(autouse=True)
def _uninstall():
    tensile.otel.uninstall()
    yield
    tensile.otel.uninstall()


def test_without_tensile_does_nothing(monkeypatch):
    # A deployed image: `uv sync --no-dev` leaves tensile out.
    monkeypatch.setitem(sys.modules, "tensile", None)
    monkeypatch.setitem(sys.modules, "tensile.otel", None)
    assert capture.install(fake_settings(**ON)) is False


def test_off_without_content_capture(monkeypatch):
    calls = []
    monkeypatch.setattr(tensile.otel, "install", lambda **kw: calls.append(kw) or True)
    assert capture.install(fake_settings(**{**ON, "otel_capture_message_content": False})) is False
    assert calls == []


@pytest.mark.parametrize(
    "settings",
    [
        {**ON, "otel_traces_enabled": False},  # envelopes would link to nothing
        {**ON, "otel_logs_enabled": False},  # tensile would build its own logger provider
        {**ON, "otel_traces_exporter": "console"},  # traces stay local, content would not
        {**ON, "use_case_id": None},  # no entity: nothing exports
        {**ON, "workload_id": "w1"},  # deployed
    ],
)
def test_off_unless_traces_and_logs_export_to_the_use_case(monkeypatch, settings):
    calls = []
    monkeypatch.setattr(tensile.otel, "install", lambda **kw: calls.append(kw) or True)
    assert capture.install(fake_settings(**settings)) is False
    assert calls == []


def test_a_broken_tensile_does_not_stop_the_app(monkeypatch):
    def boom(**_kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(tensile.otel, "install", boom)
    assert capture.install(fake_settings(**ON)) is False


def test_on_with_content_capture_leaves_the_tracer_alone(monkeypatch):
    calls = []
    monkeypatch.setattr(tensile.otel, "install", lambda **kw: calls.append(kw) or True)
    assert capture.install(fake_settings(**ON)) is True
    assert calls == [{"tracer": False}]


def test_tensile_disabled_switch(monkeypatch):
    monkeypatch.setenv("TENSILE_OTEL_DISABLED", "1")
    assert capture.install(fake_settings(**ON)) is False
    assert not tensile.otel.is_installed()


def test_patches_the_openai_sdk(monkeypatch, tmp_path):
    # Fails if an openai bump leaves tensile's supported range: capture would silently stop.
    # Offline: no .env, pulumi_config.json or .tensile/ for tensile to find, and no credentials.
    monkeypatch.chdir(tmp_path)
    for name in ("TENSILE_OTEL_DISABLED", "DATAROBOT_API_TOKEN", "DATAROBOT_ENDPOINT", "DATAROBOT_USE_CASE_ID"):
        monkeypatch.delenv(name, raising=False)
    assert capture.install(fake_settings(**ON)) is True
    assert "openai" in tensile.otel.active_adapters()
