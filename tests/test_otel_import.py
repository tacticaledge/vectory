import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from components.otel_traces import convert_otel_spans, summarize_import
from vectory_cli.cli import main

SPANS = Path(__file__).resolve().parents[1] / "data/trace_analytics/otel-genai-spans.json"
TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"


def exported_spans():
    return json.loads(SPANS.read_text(encoding="utf-8"))


def span(span_id, parent=None, start=0, name="span", status=None, **attributes):
    """One OTLP span whose attributes are already flattened, as some exporters emit them."""
    return {
        "traceId": TRACE_ID,
        "spanId": span_id,
        "parentSpanId": parent or "",
        "name": name,
        "startTimeUnixNano": str(start),
        "attributes": attributes,
        **({"status": status} if status else {}),
    }


def messages(role, text):
    return json.dumps([{"role": role, "parts": [{"type": "text", "content": text}]}])


def test_nested_gen_ai_spans_convert_to_ordered_events():
    record = convert_otel_spans(exported_spans())[0]

    assert record["trace_id"] == TRACE_ID
    assert record["model"] == "demo-v1"
    assert record["input"] == "Can I still refund order R17?"
    assert record["output"].startswith("Order R17 shipped on 3 May")
    assert record["metadata"] == {
        "source": "opentelemetry",
        "span_count": 4,
        "service": "support-agent",
        "provider": "demo-provider",
        "conversation_id": "conversation-4821",
    }
    assert [(event["type"], event.get("role"), event["depth"]) for event in record["events"]] == [
        ("message", "agent", 0),
        ("message", "user", 1),
        ("message", "assistant", 1),
        ("tool_call", None, 1),
        ("tool_result", None, 1),
        ("message", "assistant", 1),
    ]
    assert record["events"][0]["name"] == "refund-assistant"
    assert record["events"][3]["timestamp"] == "2024-06-03T16:00:00.500000Z"
    assert record["events"][4]["timestamp"] == "2024-06-03T16:00:00.900000Z"
    # The uninstrumented HTTP span is dropped, and its gen_ai child keeps the agent as parent.
    assert record["events"][-1]["parent_span_id"] == record["events"][0]["span_id"]
    assert "complete" not in record


def test_tool_spans_keep_name_call_id_arguments_and_result():
    call = span("b1", name="execute_tool issue_refund", **{
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "issue_refund",
        "gen_ai.tool.call.id": "call_19",
        "gen_ai.tool.call.arguments": {"kvlistValue": {"values": [
            {"key": "order", "value": {"stringValue": "R17"}},
            {"key": "usd", "value": {"intValue": "48"}},
        ]}},
        "gen_ai.tool.call.result": "{\"status\": \"posted\"}",
    })
    nested = span("b2", parent="b1", start=5, **{"gen_ai.operation.name": "chat",
                                                 "gen_ai.output.messages": messages("assistant", "Refund posted.")})
    events = convert_otel_spans([call, nested])[0]["events"]

    assert [event["type"] for event in events] == ["tool_call", "message", "tool_result"]
    assert events[0]["name"] == "issue_refund"
    assert events[0]["id"] == "call_19"
    assert events[0]["input"] == {"order": "R17", "usd": 48}
    assert events[1]["depth"] == 1
    assert events[2]["id"] == "call_19"
    assert events[2]["output"] == {"status": "posted"}
    assert events[2]["success"] is True


def test_failed_tool_span_records_the_reported_error():
    failed = span("c1", status={"code": 2, "message": "refund gateway timeout"}, **{
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "issue_refund",
        "gen_ai.tool.call.id": "call_20",
    })
    result = convert_otel_spans([failed])[0]["events"][-1]

    assert result["success"] is False
    assert result["error"] == "refund gateway timeout"
    assert result["output"] is None


def test_missing_token_usage_stays_unknown():
    partial = span("d1", **{"gen_ai.operation.name": "chat", "gen_ai.request.model": "demo-v1",
                            "gen_ai.usage.input_tokens": 120,
                            "gen_ai.output.messages": messages("assistant", "Partly instrumented.")})
    record = convert_otel_spans([partial])[0]

    # One reported side is not a total: the call stays unknown rather than counting 120 in and 0 out.
    assert record["events"][-1]["usage"] is None
    assert record["usage"] is None
    assert summarize_import([record]) == {"traces": 1, "events": 1, "model_calls": 1, "tool_calls": 0,
                                          "calls_without_usage": 1}

    counted = convert_otel_spans(exported_spans())[0]
    assert [event["usage"] for event in counted["events"] if "usage" in event] == [
        {"input_tokens": 412, "output_tokens": 36},
        None,
    ]
    assert counted["usage"] == {"input_tokens": 412, "output_tokens": 36,
                                "calls_with_usage": 1, "calls_without_usage": 1}


def test_replayed_history_is_recorded_once_per_turn():
    first = span("e1", start=1, **{"gen_ai.operation.name": "chat",
                                   "gen_ai.input.messages": messages("user", "Where is order R17?"),
                                   "gen_ai.output.messages": messages("assistant", "Checking now.")})
    second = span("e2", start=2, **{
        "gen_ai.operation.name": "chat",
        "gen_ai.input.messages": json.dumps([
            {"role": "user", "parts": [{"type": "text", "content": "Where is order R17?"}]},
            {"role": "assistant", "parts": [{"type": "text", "content": "Checking now."}]},
        ]),
        "gen_ai.output.messages": messages("assistant", "It ships today."),
    })
    events = convert_otel_spans([second, first])[0]["events"]

    assert [event["content"] for event in events] == [
        "Where is order R17?", "Checking now.", "It ships today.",
    ]


def test_every_span_is_reported_once_despite_a_parent_cycle():
    first = span("g1", parent="g2", start=1, **{"gen_ai.operation.name": "chat",
                                                "gen_ai.output.messages": messages("assistant", "First.")})
    second = span("g2", parent="g1", start=2, **{"gen_ai.operation.name": "chat",
                                                 "gen_ai.output.messages": messages("assistant", "Second.")})
    events = convert_otel_spans({"resourceSpans": [{"scopeSpans": [{"spans": [first, second]}]}]})[0]["events"]

    assert [event["content"] for event in events] == ["First.", "Second."]
    assert [event["span_id"] for event in events] == ["g1", "g2"]


def test_spans_without_gen_ai_attributes_are_not_imported(tmp_path):
    export = tmp_path / "http.json"
    export.write_text(json.dumps([span("f1", name="GET /orders", **{"http.request.method": "GET"})]), encoding="utf-8")

    assert convert_otel_spans({"resourceSpans": []}) == []
    with pytest.raises(SystemExit) as error:
        main(["trace-import", str(export)])
    assert error.value.code == 2


def test_cli_converts_an_export_discover_accepts(tmp_path, capsys):
    export = tmp_path / "spans.jsonl"
    payloads = []
    for index in range(6):
        text = json.dumps(exported_spans()).replace(TRACE_ID, f"{index:032x}")
        payloads.append(text.replace("17 May", f"{17 + index} May"))
    export.write_text("\n".join(payloads) + "\n", encoding="utf-8")
    traces = tmp_path / "traces.jsonl"

    assert main(["trace-import", str(export), "--out", str(traces)]) == 0
    report = capsys.readouterr().out
    assert "Converted 6 trace(s) into 36 event(s)" in report
    assert "6 model call(s) reported no token usage" in report
    records = [json.loads(line) for line in traces.read_text(encoding="utf-8").splitlines()]
    assert [record["trace_id"] for record in records] == [f"{index:032x}" for index in range(6)]

    assert main(["trace-import", str(export)]) == 0
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == records

    assert main(["discover", str(traces), "--workspace", str(tmp_path / "review"), "--sample-size", "3"]) == 0
    samples = json.loads((tmp_path / "review" / "samples.json").read_text(encoding="utf-8"))
    assert len(samples) == 3
    reviewed = json.loads((tmp_path / "review" / "records.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert reviewed["events"][3]["name"] == "lookup_order"


def test_uploading_an_otlp_export_loads_one_row_per_trace():
    from components.document_loader import load_json

    frame = load_json(SPANS.read_bytes())

    assert list(frame["trace_id"]) == [TRACE_ID]
    assert frame["events"][0][3]["id"] == "call_8f21"
    with pytest.raises(ValueError, match="gen_ai attributes"):
        load_json(json.dumps({"resourceSpans": []}).encode("utf-8"))


def test_cli_refuses_to_overwrite_the_export(tmp_path):
    export = tmp_path / "spans.json"
    export.write_text(json.dumps(exported_spans()), encoding="utf-8")

    with pytest.raises(SystemExit):
        main(["trace-import", str(export), "--out", str(export)])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
