"""Tracing.span with the real Langfuse SDK, exporting to a local collector.

The collector decodes what the SDK sends, so the test sees what Langfuse would: which
observation is whose child, the trace's tags, levels and scores.
"""

import gzip
import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from agent_core.llm.models import ChatResult, TokenUsage
from agent_core.llm.recording import LangfuseRecorder
from agent_core.observability.tracing import Span, Tracing

langfuse = pytest.importorskip("langfuse")
trace_service = pytest.importorskip("opentelemetry.proto.collector.trace.v1.trace_service_pb2")


class Collector:
    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []


@pytest.fixture
def collector() -> Iterator[tuple[Collector, str]]:
    seen = Collector()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("content-length", 0)))
            if self.headers.get("content-encoding") == "gzip":
                body = gzip.decompress(body)
            if "otel" in self.path:
                request = trace_service.ExportTraceServiceRequest()
                request.ParseFromString(body)
                for resource in request.resource_spans:
                    for scope in resource.scope_spans:
                        for span in scope.spans:
                            attributes = {a.key: a.value for a in span.attributes}
                            seen.spans.append(
                                {
                                    "name": span.name,
                                    "id": span.span_id.hex(),
                                    "parent": span.parent_span_id.hex(),
                                    "trace": span.trace_id.hex(),
                                    "type": attributes["langfuse.observation.type"].string_value,
                                    "level": attributes.get("langfuse.observation.level"),
                                    "tags": [
                                        v.string_value
                                        for v in attributes["langfuse.trace.tags"].array_value.values
                                    ]
                                    if "langfuse.trace.tags" in attributes
                                    else [],
                                }
                            )
            elif "/scores" in self.path:  # Langfuse 5 sends scores on their own
                seen.events += [{"type": "score-create", "body": item} for item in json.loads(body)]
            else:  # Langfuse 4: one ingestion batch
                seen.events += json.loads(body).get("batch", [])
            self._answer({})

        def do_GET(self) -> None:
            self._answer(
                {
                    "data": [
                        {"id": "proj", "name": "p", "metadata": {}, "organization": {"id": "o", "name": "o"}}
                    ]
                }
            )

        def _answer(self, body: object) -> None:
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *_: object) -> None:
            pass

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    server = HTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield seen, f"http://127.0.0.1:{port}"
    server.shutdown()


def test_a_span_groups_calls_tags_the_trace_and_takes_scores(collector: tuple[Collector, str]) -> None:
    seen, url = collector
    client = langfuse.Langfuse(public_key="pk-test", secret_key="sk-test", base_url=url)  # noqa: S106
    tracing = Tracing(enabled=True, client=client)
    usage = TokenUsage(
        prompt_tokens=1_000, completion_tokens=50, total_tokens=1_050, cached_prompt_tokens=900
    )
    result = ChatResult(text="x", provider="groq", model="m", usage=usage, latency_ms=1, attempts=1)

    with tracing.span(
        "eval q01", as_type="agent", input="Who won?", tags=["eval", "results"], session_id="run-1"
    ) as span:
        LangfuseRecorder(tracing).record({"messages": []}, result, name="strategist.plan")
        with tracing.span("get_results", as_type="tool", input={"session_key": 1}) as tool:
            tool.update(output={"ok": True})
        span.update(output="Norris")
        span.score("correctness", 1.0, comment="every fact right")
        trace_id, link = span.trace_id, span.url
    with pytest.raises(ValueError, match="bad"), tracing.span("boom"):
        raise ValueError("bad")
    client.flush()
    client.shutdown()

    by_name = {s["name"]: s for s in seen.spans}
    question = by_name["eval q01"]
    assert question["trace"] == trace_id
    assert question["type"] == "agent"
    assert question["tags"] == ["eval", "results"]
    assert by_name["strategist.plan"]["parent"] == question["id"], "the LLM call is the question's child"
    assert by_name["get_results"]["parent"] == question["id"]
    assert by_name["get_results"]["type"] == "tool"
    assert by_name["boom"]["level"].string_value == "ERROR"
    assert link == f"{url}/project/proj/traces/{trace_id}"
    scores = [e["body"] for e in seen.events if e["type"] == "score-create"]
    assert [(s["name"], s["value"], s["comment"], s["traceId"]) for s in scores] == [
        ("correctness", 1.0, "every fact right", trace_id)
    ]


def test_a_disabled_span_does_nothing() -> None:
    with Tracing(enabled=False).span("anything", tags=["x"]) as span:
        span.update(output="ignored")
        span.score("correctness", 0.0)
    assert (span.trace_id, span.url) == (None, None)
    assert Span().url is None
