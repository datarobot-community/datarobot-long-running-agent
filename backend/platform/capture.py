"""LLM call capture for Build Studio's "Analyze trace", in dev.

`tensile <https://github.com/datarobot-oss/tensile>`_ patches the OpenAI SDK and records each
model call's request and response as a ``tensile.envelope`` OTEL log record, linked to the
current trace. Build Studio shows an "Analyze trace" button on traces that have them.

Only in dev, and only with content capture on:

- tensile is in the ``dev`` dependency group, so a deployed image (``uv sync --no-dev``) has
  none; and a run with ``WORKLOAD_ID`` (deployed) never starts it;
- an envelope holds a call's full prompt and completion, so it follows the same switch as the
  content on spans (``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT``): one setting decides
  whether message content leaves the process;
- the app must export both traces and logs over OTLP to the dev use case
  (``OTEL_TRACES_ENABLED``, ``OTEL_LOGS_ENABLED``, ``otlp`` in ``OTEL_TRACES_EXPORTER`` and
  ``DATAROBOT_USE_CASE_ID``): envelopes hang off an exported trace, and they go out through the
  app's own logger provider to the same entity. Without one installed, tensile would build its
  own from env, ``.env`` or Pulumi values, which can pick another entity (a default use case) or
  ship content while traces only print to the console;
- ``TENSILE_OTEL_DISABLED=1`` is tensile's own off switch, and still works.

Call it after ``telemetry.configure``, so tensile finds the logger provider that installs.
``tracer=False`` because ``telemetry`` owns the tracer provider: by default tensile installs its
own when none is set. Envelopes link to the ``chat`` span of their call: the model makes that
span current around the SDK request (``tracing.current_chat_span``). Once a tensile project exists (Build Studio's
first Analyze click makes ``.tensile/``), tensile also appends envelopes to
``.tensile/trajectories/`` on this machine, as the Agentic Starter's does.
"""

from __future__ import annotations

import logging

from ..config import Settings
from . import telemetry

logger = logging.getLogger(__name__)


def install(settings: Settings) -> bool:
    """Start tensile capture if it's installed, this is a dev run, content capture is on, and
    traces and logs export over OTLP to the use case.

    Never raises: capture is a dev aid, so a broken tensile must not stop the app.
    """
    try:
        import tensile.otel
    except ImportError:
        return False
    except Exception:
        logger.warning("tensile capture off: importing tensile failed", exc_info=True)
        return False
    if settings.workload_id:
        return False
    if not (
        settings.otel_capture_message_content
        and settings.otel_traces_enabled
        and settings.otel_logs_enabled
        and "otlp" in telemetry.exporter_kinds(settings)
        and telemetry.otel_entity(settings) is not None
    ):
        logger.info(
            "tensile capture off: it needs OTEL_TRACES_ENABLED=true, OTEL_LOGS_ENABLED=true, "
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true, otlp in "
            "OTEL_TRACES_EXPORTER and DATAROBOT_USE_CASE_ID"
        )
        return False
    try:
        active = tensile.otel.install(tracer=False)
        if active:
            logger.info("tensile capture active (%s)", ", ".join(tensile.otel.active_adapters()))
        return active
    except Exception:
        logger.warning("tensile capture off: tensile.otel.install failed", exc_info=True)
        return False
