"""An OTLP/HTTP collector in the test process, and the span attributes every run must carry.

The backend runs in its own process, so the tests can't patch its exporter: they listen where
``DATAROBOT_OTEL_ENDPOINT`` points instead. Only a backend on this machine can reach it, so the
check runs in the local E2E stage only, which also sends spans one by one (``otel_span_processor``
in ``backend/config.py``).
"""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

TRACES_PATH = "/v1/traces"


class Collector:
    """Records the spans POSTed to ``<path>/v1/traces`` as dicts: name, trace_id and attributes."""

    def __init__(self, port: int) -> None:
        self.spans: list[dict] = []
        lock = self.lock = threading.Lock()
        spans = self.spans

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.path.endswith(TRACES_PATH):
                    request = ExportTraceServiceRequest.FromString(body)
                    with lock:
                        spans.extend(
                            [
                                {
                                    "name": span.name,
                                    "trace_id": span.trace_id,
                                    "attributes": {
                                        a.key: getattr(a.value, a.value.WhichOneof("value")) for a in span.attributes
                                    },
                                }
                                for resource in request.resource_spans
                                for scope in resource.scope_spans
                                for span in scope.spans
                            ]
                        )
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def reset(self) -> None:
        with self.lock:
            self.spans.clear()

    def runs(self) -> list[dict]:
        with self.lock:
            return [s for s in self.spans if s["attributes"].get("gen_ai.operation.name") == "invoke_agent"]

    def tools(self) -> list[dict]:
        with self.lock:
            return [s for s in self.spans if s["attributes"].get("gen_ai.operation.name") == "execute_tool"]


def check_runs(collector: Collector, runs: list[dict], capture: bool, timeout: float = 30) -> None:
    """Every run the test streamed left an ``invoke_agent`` span with the attributes DataRobot's
    trace view reads, and every tool span names its run's agent.

    ``runs`` holds what ``agui.stream_run`` recorded: thread, prompt (None on a resume) and
    whether the run streamed text. Prompt and completion are checked only with ``capture`` on.
    """
    threads = [r["thread"] for r in runs]
    deadline = time.monotonic() + timeout
    while True:
        spans = collector.runs()
        if all(
            sum(s["attributes"].get("datarobot.session_id") == t for s in spans) >= threads.count(t) for t in threads
        ):
            break
        assert time.monotonic() < deadline, (
            f"no invoke_agent span for some of {threads}: {[s['attributes'] for s in spans]}"
        )
        time.sleep(0.2)

    agents = {}
    for span in spans:
        attributes = span["attributes"]
        assert attributes.get("datarobot.session_id") == attributes.get("gen_ai.conversation.id"), attributes
        assert attributes.get("gen_ai.agent.name"), attributes
        agents[span["trace_id"]] = attributes["gen_ai.agent.name"]
    for span in collector.tools():
        if span["trace_id"] not in agents:  # a run this test didn't stream
            continue
        attributes = span["attributes"]
        assert attributes.get("gen_ai.tool.name"), attributes
        assert attributes.get("gen_ai.agent.name") == agents[span["trace_id"]], attributes

    if not capture:
        return
    for run in runs:
        mine = [s["attributes"] for s in spans if s["attributes"]["datarobot.session_id"] == run["thread"]]
        if run["prompt"]:
            assert any(a.get("gen_ai.prompt") == run["prompt"] for a in mine), (run, mine)
        if run["text"]:
            assert any(a.get("gen_ai.completion") for a in mine), (run, mine)
