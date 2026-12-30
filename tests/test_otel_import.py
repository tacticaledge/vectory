import json
import os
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


def span(span_id, parent=None, start=0, name="span", status=None, end=None, **attributes):
    """One OTLP span whose attributes are already flattened, as some exporters emit them."""
    return {
        "traceId": TRACE_ID,
        "spanId": span_id,
        "parentSpanId": parent or "",
        "name": name,
        "startTimeUnixNano": str(start),
        "attributes": attributes,
        **({"endTimeUnixNano": str(end)} if end is not None else {}),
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
    # Captured input opens a span and the reply closes it, so the agent answers after
    # the calls it drove rather than before them.
    assert [(event["type"], event.get("role"), event["depth"]) for event in record["events"]] == [
        ("message", "user", 1),
        ("message", "assistant", 1),
        ("tool_call", None, 1),
        ("tool_result", None, 1),
        ("message", "assistant", 1),
        ("message", "agent", 0),
    ]
    assert record["events"][-1]["name"] == "refund-assistant"
    assert record["events"][2]["timestamp"] == "2024-06-03T16:00:00.500000Z"
    assert record["events"][3]["timestamp"] == "2024-06-03T16:00:00.900000Z"
    # The uninstrumented HTTP span is dropped, and its gen_ai child keeps the agent as parent.
    assert record["events"][4]["parent_span_id"] == record["events"][-1]["span_id"]
    assert "complete" not in record


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("extension", ["json", "jsonl"])
@pytest.mark.parametrize("operation", ["execute_tool", "chat"])
def test_native_span_events_survive_once_in_review_evidence(tmp_path, capsys, wrapped, extension, operation):
    from components.eval_workflow.trace_review import normalize_trace_segments

    item = span("exception", end=5, **{
        "gen_ai.operation.name": operation,
        "gen_ai.output.messages": [{"role": "assistant", "content": "A"},
                                   {"role": "assistant", "content": "B"}],
    })
    item["events"] = [{"name": "exception", "timeUnixNano": "3", "attributes": [
        {"key": "exception.type", "value": {"stringValue": "LookupError"}},
    ]}]
    payload = {"resourceSpans": [{"scopeSpans": [{"spans": [item]}]}]} if wrapped else item
    path = tmp_path / ("events." + extension)
    path.write_text(json.dumps(payload))
    assert main(["trace-import", str(path)]) == 0
    record = json.loads(capsys.readouterr().out)
    details = [part["details"] or {} for part in normalize_trace_segments(record)]
    assert [part["span_events"] for part in details if "span_events" in part] == [item["events"]]
    assert record["input"] is None
    assert record["output"] is None


def test_ambiguous_container_and_malformed_events_are_rejected():
    item = span("s", **{"gen_ai.operation.name": "chat"})
    for payload in [
        {"scopeSpans": [], "instrumentationLibrarySpans": [{"spans": [item]}]},
        {"scope_spans": [{"spans": [item]}], "spans": []},
    ]:
        with pytest.raises(ValueError, match="Ambiguous OTLP"):
            convert_otel_spans({"resourceSpans": [payload]})
    with pytest.raises(ValueError, match="OTLP events"):
        convert_otel_spans(dict(item, events=["bad"]))


def test_nested_evaluation_fields_stop_import_before_writing(tmp_path):
    item = span("single", **{"gen_ai.operation.name": "chat"})
    path, out = tmp_path / "mixed.json", tmp_path / "converted.jsonl"
    for entry in ({"input": "keep", "scopeSpans": [{"spans": [item]}]},
                  {"scopeSpans": [{"output": "keep", "spans": [item]}]}):
        path.write_text(json.dumps({"resourceSpans": [entry]}))
        with pytest.raises(SystemExit) as error:
            main(["trace-import", str(path), "--out", str(out)])
        assert error.value.code == 2
        assert not out.exists()


def test_one_chat_with_competing_choices_keeps_the_latest_user_turn():
    item = span("single", end=5, **{
        "gen_ai.operation.name": "chat",
        "gen_ai.input.messages": [{"role": "user", "content": "Earlier"}, {"role": "user", "content": "Latest"}],
        "gen_ai.output.messages": [{"role": "assistant", "content": "A"}, {"role": "assistant", "content": "B"}],
    })
    record, = convert_otel_spans(item)
    assert record["input"] == "Latest"
    assert record["output"] is None


def test_submicrosecond_times_and_different_tool_ids_are_preserved():
    chat = {"gen_ai.operation.name": "chat", "gen_ai.conversation.id": "same"}
    prior = {"role": "tool", "content": "ok", "tool_call_id": "first"}
    answer = {"role": "assistant", "content": "done"}
    first = span("a", start=1, end=2, **chat, **{
        "gen_ai.input.messages": [prior], "gen_ai.output.messages": [answer]})
    later = span("b", start=3, end=4, **chat, **{
        "gen_ai.input.messages": [dict(prior, tool_call_id="second"), answer]})
    events = convert_otel_spans([first, later])[0]["events"]
    assert events[0]["timestamp"].endswith(".000000001Z")
    assert events[1]["timestamp"].endswith(".000000002Z")
    assert not any("possible_replay_of_span" in event for event in events)


def test_jsonl_protects_partial_exports_and_escapes_surrogates(tmp_path):
    from components.eval_workflow.workspace import save_jsonl_records

    target = tmp_path / "output.jsonl"
    text = chr(0xD800)
    save_jsonl_records(target, [{"value": text}])
    assert json.loads(target.read_text())["value"] == text

    def broken():
        yield {"content": "private"}
        raise ValueError("failure")

    with pytest.raises(ValueError, match="failure"):
        save_jsonl_records(target, broken())
    assert list(tmp_path.iterdir()) == [target]
    assert json.loads(target.read_text())["value"] == text


def test_tool_spans_keep_name_call_id_arguments_and_result():
    call = span("b1", status={"code": 1}, name="execute_tool issue_refund", **{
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


@pytest.mark.parametrize("capture_middle", [False, True])
def test_imported_tool_result_gaps_reach_stall_diagnostics(capture_middle):
    from components.vectory_benchmark import detect_trajectory_pathologies

    spans = []
    for index in range(3):
        attrs = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup_order",
                 "gen_ai.tool.call.id": f"call_{index}"}
        if index != 1 or capture_middle:
            attrs["gen_ai.tool.call.result"] = "Order pending"
        spans.append(span(f"b{index}", start=10 * index, end=10 * index + 5, **attrs))

    events = convert_otel_spans(spans)[0]["events"]
    report = detect_trajectory_pathologies(events)
    assert report.total_calls == report.observations == 3
    assert report.stall_unknown_pairs == (0 if capture_middle else 2)
    assert report.stall_score == (1.0 if capture_middle else None)
    assert report.stalled is (True if capture_middle else None)
    assert ("no_progress_stall" in report.codes) == capture_middle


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


@pytest.mark.parametrize("operation", ["execute_tool", "chat"])
@pytest.mark.parametrize("code, expected", [(None, False), (0, False), (1, True), (2, False)])
def test_error_type_is_preserved_and_explicit_status_takes_precedence(operation, code, expected):
    status = {"code": code} if code is not None else None
    item = span("failure", end=10, status=status, **{
        "gen_ai.operation.name": operation, "error.type": "TimeoutError",
        "gen_ai.output.messages": messages("assistant", "Done"),
    })
    record = convert_otel_spans([item])[0]
    result = record["events"][-1]
    assert result["error_type"] == "TimeoutError"
    assert result["success"] is expected
    assert result.get("error") == (None if expected else "TimeoutError")
    if operation == "chat":
        assert record["output"] == ("Done" if expected else None)


@pytest.mark.parametrize("start, replay", [(10, None), (16, "past")])
def test_replay_uses_reported_times_even_when_parent_shifts_child_order(start, replay):
    shared = {"gen_ai.operation.name": "chat", "gen_ai.conversation.id": "same"}
    turn = messages("assistant", "Order pending")
    past = span("past", start=1, end=15, **shared, **{"gen_ai.output.messages": turn})
    parent = span("agent", start=20, end=40, **{"gen_ai.operation.name": "invoke_agent"})
    child = span("child", parent="agent", start=start, end=30, **shared,
                 **{"gen_ai.input.messages": turn})
    for spans in ([past, parent, child], [child, parent, past]):
        events = convert_otel_spans(spans)[0]["events"]
        captured, = [e for e in events if e["span_id"] == "child" and "output_index" not in e]
        assert captured["content"] == "Order pending"
        assert captured.get("possible_replay_of_span") == replay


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


def test_possible_replay_retains_the_captured_inputs():
    first = span("e1", start=1, end=2, **{"gen_ai.conversation.id": "thread",
                                   "gen_ai.operation.name": "chat",
                                   "gen_ai.input.messages": messages("user", "Where is order R17?"),
                                   "gen_ai.output.messages": messages("assistant", "Checking now.")})
    second = span("e2", start=3, **{"gen_ai.conversation.id": "thread",
        "gen_ai.operation.name": "chat",
        "gen_ai.input.messages": json.dumps([
            {"role": "user", "parts": [{"type": "text", "content": "Where is order R17?"}]},
            {"role": "assistant", "parts": [{"type": "text", "content": "Checking now."}]},
        ]),
        "gen_ai.output.messages": messages("assistant", "It ships today."),
    })
    events = convert_otel_spans([second, first])[0]["events"]

    assert [event["content"] for event in events] == [
        "Where is order R17?", "Checking now.", "Where is order R17?", "Checking now.", "It ships today.",
    ]


def test_a_turn_repeating_earlier_text_is_kept():
    first = span("h1", start=1, end=2, **{"gen_ai.conversation.id": "thread",
                                   "gen_ai.operation.name": "chat",
                                   "gen_ai.input.messages": messages("user", "yes"),
                                   "gen_ai.output.messages": messages("assistant", "Anything else?")})
    second = span("h2", start=3, **{"gen_ai.conversation.id": "thread",
        "gen_ai.operation.name": "chat",
        "gen_ai.input.messages": json.dumps([
            {"role": "user", "parts": [{"type": "text", "content": "yes"}]},
            {"role": "assistant", "parts": [{"type": "text", "content": "Anything else?"}]},
            {"role": "user", "parts": [{"type": "text", "content": "yes"}]},
        ]),
        "gen_ai.output.messages": messages("assistant", "Done."),
    })
    events = convert_otel_spans([first, second])[0]["events"]

    # Only the replayed prefix is history; the second "yes" is a separate turn.
    assert [(event["role"], event["content"]) for event in events] == [
        ("user", "yes"), ("assistant", "Anything else?"),
        ("user", "yes"), ("assistant", "Anything else?"), ("user", "yes"), ("assistant", "Done."),
    ]


def test_independent_spans_keep_turns_that_only_repeat_earlier_text():
    # Neither call captured a reply, so nothing establishes that the second call
    # replayed the first turn rather than capturing a separate one.
    first = span("n1", start=1, end=2, **{"gen_ai.operation.name": "chat",
                                          "gen_ai.input.messages": messages("user", "yes")})
    second = span("n2", start=3, end=4, **{"gen_ai.operation.name": "chat",
                                           "gen_ai.input.messages": messages("user", "yes")})
    events = convert_otel_spans([first, second])[0]["events"]

    assert [(event["role"], event["content"], event["span_id"]) for event in events
            if event["content"]] == [("user", "yes", "n1"), ("user", "yes", "n2")]


def test_sibling_calls_sharing_a_prompt_keep_their_own_turns():
    agent = span("o1", start=1, end=9, **{"gen_ai.operation.name": "invoke_agent",
                                          "gen_ai.agent.name": "planner"})
    drafts = [span(f"o{index}", parent="o1", start=index, end=index + 1, **{
        "gen_ai.operation.name": "chat",
        "gen_ai.input.messages": json.dumps([
            {"role": "system", "parts": [{"type": "text", "content": "Draft a reply."}]},
            {"role": "user", "parts": [{"type": "text", "content": "Refund order R17?"}]},
        ]),
    }) for index in (2, 4)]
    events = convert_otel_spans([agent, *drafts])[0]["events"]

    # Two sampled drafts received the same prompt; both spans keep the turns they captured.
    assert [(event["role"], event["content"], event["span_id"]) for event in events
            if event["content"]] == [
        ("system", "Draft a reply.", "o2"), ("user", "Refund order R17?", "o2"),
        ("system", "Draft a reply.", "o4"), ("user", "Refund order R17?", "o4"),
    ]


def test_overlapping_sibling_calls_keep_input_a_later_reply_only_seems_to_replay():
    agent = span("p1", start=1, end=20, **{"gen_ai.operation.name": "invoke_agent",
                                           "gen_ai.agent.name": "planner"})
    # The first call starts earlier but finishes after the second one started, so its
    # reply cannot be the history the second call replayed.
    slow = span("p2", parent="p1", start=2, end=15, **{
        "gen_ai.operation.name": "chat",
        "gen_ai.input.messages": messages("user", "Refund order R17?"),
        "gen_ai.output.messages": messages("assistant", "Checking the order."),
    })
    quick = span("p3", parent="p1", start=5, end=9, **{
        "gen_ai.operation.name": "chat",
        "gen_ai.input.messages": json.dumps([
            {"role": "user", "parts": [{"type": "text", "content": "Refund order R17?"}]},
            {"role": "assistant", "parts": [{"type": "text", "content": "Checking the order."}]},
        ]),
        "gen_ai.output.messages": messages("assistant", "Refund issued."),
    })
    events = convert_otel_spans([agent, slow, quick])[0]["events"]

    # Both turns the overlapping call captured are kept rather than discarded as a replay.
    assert [(event["span_id"], event.get("role"), event["content"]) for event in events
            if event.get("content")] == [
        ("p2", "user", "Refund order R17?"),
        ("p3", "user", "Refund order R17?"),
        ("p3", "assistant", "Checking the order."),
        ("p3", "assistant", "Refund issued."),
        ("p2", "assistant", "Checking the order."),
    ]


def test_turns_of_another_conversation_are_not_a_replay():
    first = span("s1", start=1, end=2, **{
        "gen_ai.operation.name": "chat",
        "gen_ai.conversation.id": "conversation-1",
        "gen_ai.input.messages": messages("user", "hi"),
        "gen_ai.output.messages": messages("assistant", "hello"),
    })
    second = span("s2", start=3, end=4, **{
        "gen_ai.operation.name": "chat",
        "gen_ai.conversation.id": "conversation-2",
        "gen_ai.input.messages": json.dumps([
            {"role": "user", "parts": [{"type": "text", "content": "hi"}]},
            {"role": "assistant", "parts": [{"type": "text", "content": "hello"}]},
            {"role": "user", "parts": [{"type": "text", "content": "thanks"}]},
        ]),
        "gen_ai.output.messages": messages("assistant", "bye"),
    })
    events = convert_otel_spans([first, second])[0]["events"]

    # The second conversation repeats the text of the first one, so its captured turns
    # are kept instead of being discarded as history the first call already recorded.
    assert [(event["span_id"], event["content"]) for event in events] == [
        ("s1", "hi"), ("s1", "hello"),
        ("s2", "hi"), ("s2", "hello"), ("s2", "thanks"), ("s2", "bye"),
    ]


def test_an_uncaptured_agent_answer_leaves_the_output_unknown():
    agent = span("t1", start=1, end=9, name="agent", **{
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": "refund-assistant",
        "gen_ai.input.messages": messages("user", "Refund order R17?"),
    })
    nested = span("t2", parent="t1", start=2, end=5, **{
        "gen_ai.operation.name": "chat", "gen_ai.request.model": "demo-v1",
        "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 4,
        "gen_ai.output.messages": messages("assistant", "Let me check the order first."),
    })
    record = convert_otel_spans([agent, nested])[0]

    # The agent span captured no answer, and the nested reply is intermediate work,
    # so the answer under review stays unknown rather than borrowing that reply.
    assert record["output"] is None
    assert [event["content"] for event in record["events"]] == [
        "Refund order R17?", "Let me check the order first.", "",
    ]


def test_the_agent_reply_is_the_record_output():
    agent = span("i1", start=1, name="agent", **{
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": "refund-assistant",
        "gen_ai.input.messages": messages("user", "Refund order R17?"),
        "gen_ai.output.messages": messages("assistant", "Refund issued for order R17."),
    })
    nested = span("i2", parent="i1", start=2, **{
        "gen_ai.operation.name": "chat", "gen_ai.request.model": "demo-v1",
        "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 4,
        "gen_ai.input.messages": messages("user", "Refund order R17?"),
        "gen_ai.output.messages": messages("assistant", "Let me check the order first."),
    })

    assert convert_otel_spans([agent])[0]["output"] == "Refund issued for order R17."
    record = convert_otel_spans([agent, nested])[0]
    assert record["input"] == "Refund order R17?"
    # The nested model reply is intermediate work, not the answer under review.
    assert record["output"] == "Refund issued for order R17."
    # The agent answers after the call it drove; the nested call replays the user turn
    # the enclosing agent span already recorded.
    assert [event["content"] for event in record["events"]] == [
        "Refund order R17?", "Refund order R17?", "Let me check the order first.", "Refund issued for order R17.",
    ]


def test_an_agent_answer_follows_the_nested_tool_result():
    agent = span("m1", start=1000, end=9000, name="agent", **{
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": "refund-assistant",
        "gen_ai.input.messages": messages("user", "Refund order R17?"),
        "gen_ai.output.messages": messages("assistant", "Refund issued for order R17."),
    })
    tool = span("m2", parent="m1", start=2000, end=6000, **{
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "issue_refund",
        "gen_ai.tool.call.id": "call_31",
        "gen_ai.tool.call.result": "posted",
    })
    events = convert_otel_spans([agent, tool])[0]["events"]

    # The answer is the work the agent span finished, so it is timed at the span end,
    # after the tool call and result that produced it.
    assert [(event["type"], event.get("role")) for event in events] == [
        ("message", "user"), ("tool_call", None), ("tool_result", None), ("message", "agent"),
    ]
    assert events[0]["timestamp"] == "1970-01-01T00:00:00.000001Z"
    assert events[2]["timestamp"] == "1970-01-01T00:00:00.000006Z"
    assert events[3]["timestamp"] == "1970-01-01T00:00:00.000009Z"
    # The nesting is still readable from the spans the events name.
    assert events[1]["parent_span_id"] == "m1" and events[3]["span_id"] == "m1"


def test_overlapping_tool_spans_keep_application_order():
    agent = span("j1", start=1, end=8, **{"gen_ai.operation.name": "invoke_agent",
                                          "gen_ai.agent.name": "planner",
                                          "gen_ai.output.messages": messages("assistant", "Checking both orders.")})
    slow = span("j2", parent="j1", start=2, end=7, **{"gen_ai.operation.name": "execute_tool",
                                                      "gen_ai.tool.name": "lookup_order",
                                                      "gen_ai.tool.call.id": "call_a"})
    quick = span("j3", parent="j1", start=4, end=5, **{"gen_ai.operation.name": "execute_tool",
                                                       "gen_ai.tool.name": "lookup_refund",
                                                       "gen_ai.tool.call.id": "call_b"})
    events = convert_otel_spans([agent, slow, quick])[0]["events"]

    # The tool that finishes first reports first, and the agent reply closes the trace.
    assert [(event["type"], event.get("id")) for event in events] == [
        ("tool_call", "call_a"), ("tool_call", "call_b"), ("tool_result", "call_b"),
        ("tool_result", "call_a"), ("message", None),
    ]


def test_trace_labels_come_from_the_earliest_span():
    spans = [span(f"k{index}", start=index, **{"gen_ai.operation.name": "chat",
                                               "gen_ai.request.model": f"model-{index}",
                                               "gen_ai.provider.name": f"provider-{index}",
                                               "gen_ai.output.messages": messages("assistant", f"Reply {index}.")})
             for index in range(1, 8)]
    record = convert_otel_spans(list(reversed(spans)))[0]

    # Labels must not depend on set iteration order, which varies between runs.
    assert record["model"] == "model-1"
    assert record["metadata"]["provider"] == "provider-1"


def test_malformed_resource_metadata_does_not_crash_the_import(tmp_path):
    export = tmp_path / "broken.json"
    broken = {"resourceSpans": [{"resource": "support-agent", "scopeSpans": [{"spans": [
        span("l1", **{"gen_ai.operation.name": "chat",
                      "gen_ai.output.messages": messages("assistant", "Imported anyway.")}),
    ]}]}]}
    export.write_text(json.dumps(broken), encoding="utf-8")

    record = convert_otel_spans(broken)[0]
    assert record["output"] == "Imported anyway."
    assert "service" not in record["metadata"]
    assert main(["trace-import", str(export)]) == 0


def test_every_span_is_reported_once_despite_a_parent_cycle():
    first = span("g1", parent="g2", start=1, end=3, **{"gen_ai.operation.name": "chat",
                                                       "gen_ai.output.messages": messages("assistant", "First.")})
    second = span("g2", parent="g1", start=2, end=4, **{"gen_ai.operation.name": "chat",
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

    if os.name == "posix":
        # Captured prompts and tool content stay readable by their owner only.
        assert traces.stat().st_mode & 0o077 == 0

    assert main(["discover", str(traces), "--workspace", str(tmp_path / "review"), "--sample-size", "3"]) == 0
    samples = json.loads((tmp_path / "review" / "samples.json").read_text(encoding="utf-8"))
    assert len(samples) == 3
    reviewed = json.loads((tmp_path / "review" / "records.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert reviewed["events"][2]["name"] == "lookup_order"


def test_cli_refuses_a_mixed_file_instead_of_dropping_records(tmp_path, capsys):
    export = tmp_path / "mixed.jsonl"
    record = {"input": "Where is order R17?", "output": "It ships today."}
    export.write_text("\n".join([json.dumps(exported_spans()), json.dumps(record)]) + "\n", encoding="utf-8")
    traces = tmp_path / "traces.jsonl"

    # Only the spans would be converted, so the file is refused before anything is written.
    with pytest.raises(SystemExit) as error:
        main(["trace-import", str(export), "--out", str(traces)])
    assert error.value.code == 2
    assert "mixes OTLP span payloads" in capsys.readouterr().err
    assert not traces.exists()

    # A bare list of spans is still a valid export.
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps([span("q1", end=2, **{
        "gen_ai.operation.name": "chat",
        "gen_ai.output.messages": messages("assistant", "Imported."),
    })]), encoding="utf-8")
    assert main(["trace-import", str(bare)]) == 0
    assert json.loads(capsys.readouterr().out)["output"] == "Imported."


def test_a_span_without_an_end_time_leaves_the_reply_time_unknown():
    unfinished = span("r1", start=1000, **{"gen_ai.operation.name": "chat",
                                           "gen_ai.input.messages": messages("user", "Refund order R17?"),
                                           "gen_ai.output.messages": messages("assistant", "Refunded.")})
    events = convert_otel_spans([unfinished])[0]["events"]

    # The start time is not an estimate of when the reply was returned.
    assert events[0]["timestamp"] == "1970-01-01T00:00:00.000001Z"
    assert events[1]["timestamp"] is None


def test_cli_refuses_to_overwrite_the_export(tmp_path):
    export = tmp_path / "spans.json"
    export.write_text(json.dumps(exported_spans()), encoding="utf-8")

    with pytest.raises(SystemExit):
        main(["trace-import", str(export), "--out", str(export)])

    link = tmp_path / "hard-link.json"
    os.link(export, link)
    with pytest.raises(SystemExit):
        main(["trace-import", str(export), "--out", str(link)])
    assert json.loads(export.read_text(encoding="utf-8")) == exported_spans()


def test_cli_rejects_span_without_own_fields(tmp_path):
    path = tmp_path / "invalid.json"
    row = {"traceId": TRACE_ID, "spanId": "a", "attributes": {"gen_ai.operation.name": "chat"}}
    path.write_text(json.dumps(row))
    with pytest.raises(SystemExit) as caught:
        main(["trace-import", str(path)])
    assert caught.value.code == 2
    with pytest.raises(ValueError, match="span"):
        convert_otel_spans({"spans": [span("valid"), row]})


@pytest.mark.parametrize("identified", [True, False])
def test_only_explicit_conversation_replays_completed_sibling(identified):
    shared = {"gen_ai.operation.name": "chat"}
    if identified:
        shared["gen_ai.conversation.id"] = "thread"
    slow = span("slow", start=1, end=100, **shared,
                **{"gen_ai.output.messages": messages("assistant", "later")})
    fast = span("fast", start=2, end=3, **shared,
                **{"gen_ai.input.messages": messages("user", "ping"),
                   "gen_ai.output.messages": messages("assistant", "pong")})
    follow_up = span("next", start=4, end=5, **shared,
                     **{"gen_ai.input.messages": json.dumps([
                         {"role": "user", "content": "ping"},
                         {"role": "assistant", "content": "pong"},
                     ]), "gen_ai.output.messages": messages("assistant", "next")})
    events = convert_otel_spans([slow, fast, follow_up])[0]["events"]
    assert [e["content"] for e in events] == ["ping", "pong"] * 2 + ["next", "later"]
    assert [e.get("possible_replay_of_span") for e in events[2:4]] == ["fast" if identified else None] * 2


def test_untimed_close_follows_longest_descendant():
    parent = span("agent", start=1, **{"gen_ai.operation.name": "invoke_agent",
                                       "gen_ai.output.messages": messages("assistant", "done")})
    tools = [span(name, parent="agent", start=start, end=end,
                  **{"gen_ai.operation.name": "execute_tool"})
             for name, start, end in [("slow", 10, 100), ("fast", 20, 30)]]
    events = convert_otel_spans([parent, *tools])[0]["events"]
    assert [event["span_id"] for event in events] == ["slow", "fast", "fast", "slow", "agent"]
    assert events[-1]["timestamp"] is None


def test_unset_status_and_skewed_parent_times_preserve_captured_evidence():
    tool = span("tool", start=2, end=10, **{"gen_ai.operation.name": "execute_tool"})
    child = span("child", parent="tool", start=1, end=12, **{
        "gen_ai.operation.name": "chat", "gen_ai.input.messages": messages("user", "Hello"),
        "gen_ai.output.messages": messages("assistant", "Hi"),
    })
    events = convert_otel_spans([tool, child])[0]["events"]
    assert [e["span_id"] for e in events] == ["tool", "child", "child", "tool"]
    assert events[-1]["success"] is None


@pytest.mark.parametrize("operation", ["invoke_agent", "chat"])
def test_uncaptured_last_answer_does_not_reuse_an_earlier_one(operation):
    first = span("one", start=1, end=2, **{"gen_ai.operation.name": operation,
                                           "gen_ai.output.messages": messages("assistant", "Earlier")})
    last = span("two", start=3, end=4, **{"gen_ai.operation.name": operation})
    assert convert_otel_spans([first, last])[0]["output"] is None


def test_embeddings_preserve_answer_and_jsonl_unicode(tmp_path, capsys):
    text = "line\u2028paragraph\u2029end"
    answer = span("a", end=3, **{"gen_ai.operation.name": "chat",
                                  "gen_ai.output.messages": [{"role": "assistant", "content": text}]})
    embed = span("b", start=4, end=5, **{"gen_ai.operation.name": "embeddings"})
    path = tmp_path / "unicode.jsonl"
    path.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in [answer, embed]), encoding="utf-8")
    assert main(["trace-import", str(path)]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["output"] == text
    assert record["events"][-1]["span_id"] == "b"


def test_system_instructions_and_each_returned_choice_survive_once():
    model = span("many", start=1, end=4, **{
        "gen_ai.operation.name": "chat",
        "gen_ai.system_instructions": json.dumps([{"type": "text", "content": "Ask first"}]),
        "gen_ai.input.messages": messages("user", "Refund?"),
        "gen_ai.output.messages": [
            {"role": "assistant", "content": "Draft", "index": 0},
            {"role": "tool", "content": "Pending", "index": 1, "finish_reason": "stop"},
        ],
        "gen_ai.usage.input_tokens": 12, "gen_ai.usage.output_tokens": 3,
    })
    record = convert_otel_spans([model])[0]
    events = record["events"]
    assert [(e["role"], e["content"]) for e in events] == [
        ("system", "Ask first"), ("user", "Refund?"), ("assistant", "Draft"), ("tool", "Pending")]
    assert record["output"] is None
    assert events[-1]["message_metadata"] == {"index": 1, "finish_reason": "stop"}
    assert record["usage"]["calls_with_usage"] == 1
    assert summarize_import([record])["model_calls"] == 1


def test_alternatives_whitespace_and_non_model_operations():
    answers = ["    return value\n", "   "]
    model = span("answer", end=1, **{
        "gen_ai.operation.name": "chat",
        "gen_ai.output.messages": [{"role": "assistant", "content": s} for s in answers],
    })
    other = span("lookup", start=2, end=3, **{"gen_ai.operation.name": "retrieval"})
    record = convert_otel_spans([model, other])[0]
    assert [e["content"] for e in record["events"][:2]] == answers
    assert record["output"] is None
    assert summarize_import([record])["model_calls"] == 1
    model["attributes"]["gen_ai.output.messages"].pop()
    assert convert_otel_spans([model, other])[0]["output"] == answers[0]


def test_concurrent_drafts_are_unselected_and_missing_usage_cannot_reduce_totals():
    first = span("first", start=1, end=7, **{
        "gen_ai.operation.name": "chat", "gen_ai.output.messages": messages("assistant", "Draft one"),
        "gen_ai.input.messages": [{"role": "tool", "content": "ok", "name": "check", "tool_call_id": "abc"}],
        "gen_ai.usage.input_tokens": 9, "gen_ai.usage.output_tokens": 3,
    })
    second = span("second", start=2, end=4, **{
        "gen_ai.operation.name": "chat", "gen_ai.output.messages": messages("assistant", "Draft two"),
        "gen_ai.usage.input_tokens": -5, "gen_ai.usage.output_tokens": 1,
    })
    record = convert_otel_spans([first, second])[0]
    assert record["output"] is None
    assert record["events"][0]["message_metadata"] == {"name": "check", "tool_call_id": "abc"}
    assert record["usage"] == {"input_tokens": 9, "output_tokens": 3,
                               "calls_with_usage": 1, "calls_without_usage": 1}


def test_only_top_level_answer_is_eligible_and_tool_preambles_are_not():
    reply = {"role": "assistant", "content": "Top level"}
    parent = span("top", start=1, end=5, **{"gen_ai.operation.name": "chat",
                                             "gen_ai.output.messages": [reply]})
    nested = span("inner", parent="top", start=2, end=3, **{
        "gen_ai.operation.name": "invoke_agent", "gen_ai.output.messages": messages("assistant", "Inner"),
    })
    assert convert_otel_spans([parent, nested])[0]["output"] == "Top level"
    assert convert_otel_spans([parent, dict(nested, parentSpanId="")])[0]["output"] is None
    reply["finish_reason"] = "tool_calls"
    assert convert_otel_spans([parent])[0]["output"] is None
    del reply["finish_reason"]
    parent["attributes"]["gen_ai.response.finish_reasons"] = ["tool_calls"]
    assert convert_otel_spans([parent])[0]["output"] is None


def test_opaque_tool_payloads_keep_their_encoding():
    tool = span("a", end=1, **{"gen_ai.operation.name": "execute_tool",
                               "gen_ai.tool.call.arguments": {"bytesValue": "AP8="},
                               "gen_ai.tool.call.result": {"bytes_value": "AQI="}})
    call, result = convert_otel_spans([tool])[0]["events"]
    assert call["input"] == {"bytesValue": "AP8="}
    assert result["output"] == {"bytesValue": "AQI="}


def test_plain_prompt_is_preserved_but_competing_root_inputs_are_ambiguous():
    old = span("a", end=1, **{"gen_ai.operation.name": "chat", "gen_ai.prompt": "Legacy prompt"})
    record = convert_otel_spans([old])[0]
    assert record["input"] == "Legacy prompt"
    assert record["events"][0]["role"] == "unknown"
    current = span("b", start=2, end=3, **{"gen_ai.operation.name": "chat",
                                           "gen_ai.input.messages": messages("user", "Real turn")})
    assert convert_otel_spans([current])[0]["input"] == "Real turn"
    for order in ([old, current], [current, old]):
        combined = convert_otel_spans(order)[0]
        assert combined["input"] is None and combined["output"] is None
        assert {e.get("content") for e in combined["events"]} >= {"Legacy prompt", "Real turn"}


def test_single_chat_answers_its_last_user_turn():
    chat = span("a", end=1, **{"gen_ai.operation.name": "chat",
        "gen_ai.input.messages": [{"role": "user", "content": "First"},
                                  {"role": "assistant", "content": "Earlier"},
                                  {"role": "user", "content": "Second"}],
        "gen_ai.output.messages": messages("assistant", "Last")})
    record = convert_otel_spans([chat])[0]
    assert (record["input"], record["output"]) == ("Second", "Last")
    assert record["events"][0]["content"] == "First"


def test_agent_tool_chat_preserves_nested_model_and_prefers_outer_request():
    agent = span("a", end=8, **{"gen_ai.operation.name": "invoke_agent",
                                "gen_ai.output.messages": messages("assistant", "Final")})
    tool = span("b", parent="a", start=1, end=7, **{"gen_ai.operation.name": "execute_tool",
                                                    "gen_ai.request.model": "tool-metadata"})
    chat = span("c", parent="b", start=2, end=4, **{"gen_ai.operation.name": "chat",
                                                    "gen_ai.request.model": "nested-model",
                                                    "gen_ai.input.messages": messages("user", "Nested"),
                                                    "gen_ai.output.messages": messages("assistant", "Draft")})
    record = convert_otel_spans([agent, tool, chat])[0]
    assert (record["input"], record["output"], record["model"]) == (None, "Final", "nested-model")
    assert any(e.get("content") == "Nested" and e["depth"] == 2 for e in record["events"])
    agent["attributes"]["gen_ai.input.messages"] = messages("user", "Outer")
    assert convert_otel_spans([agent, tool, chat])[0]["input"] == "Outer"


def test_sibling_embedding_does_not_supply_the_chat_input():
    embedding = span("a", end=1, **{"gen_ai.operation.name": "embeddings",
                                     "gen_ai.input.messages": messages("user", "Unrelated")})
    chat = span("b", start=2, end=3, **{"gen_ai.operation.name": "chat",
                                         "gen_ai.input.messages": messages("user", "Request"),
                                         "gen_ai.output.messages": messages("assistant", "Reply")})
    embedding["attributes"].update({"gen_ai.request.model": "embed", "gen_ai.provider.name": "index"})
    chat["attributes"].update({"gen_ai.request.model": "dialogue", "gen_ai.provider.name": "assistant"})
    record = convert_otel_spans([embedding, chat])[0]
    assert record["model"] == "dialogue"
    assert record["metadata"]["provider"] == "assistant"
    assert (record["input"], record["output"]) == ("Request", "Reply")
    del chat["attributes"]["gen_ai.input.messages"]
    assert convert_otel_spans([embedding, chat])[0]["input"] is None


def test_uploading_an_otlp_export_loads_one_row_per_trace():
    from components.document_loader import load_json

    frame = load_json(SPANS.read_bytes())

    assert list(frame["trace_id"]) == [TRACE_ID]
    assert frame["events"][0][2]["id"] == "call_8f21"
    assert list(load_json(b'{"resourceSpans": []}')["resourceSpans"]) == [[]]


def test_uploading_otlp_jsonl_loads_one_row_per_trace():
    from components.document_loader import load_json

    payloads = [json.dumps(exported_spans()).replace(TRACE_ID, f"{index:032x}") for index in range(3)]
    frame = load_json(("\n".join(payloads) + "\n").encode("utf-8"))

    # A multi-line export is converted like the CLI does, not read as one row per payload.
    assert list(frame["trace_id"]) == [f"{index:032x}" for index in range(3)]
    assert frame["events"][0][2]["id"] == "call_8f21"


def test_uploading_a_mixed_file_is_rejected_instead_of_dropping_records():
    from components.document_loader import load_json

    records = [{"input": "Where is order R17?", "output": "It ships today."},
               {"input": "Refund order R17?", "output": "Refunded."}]
    lines = [json.dumps(exported_spans()), *(json.dumps(record) for record in records)]

    # Converting the file would silently drop the ordinary rows, so it is refused.
    with pytest.raises(ValueError, match="mixes OTLP span payloads"):
        load_json(("\n".join(lines) + "\n").encode("utf-8"))

    # A file of ordinary records still loads one row per record.
    frame = load_json(("\n".join(lines[1:]) + "\n").encode("utf-8"))
    assert list(frame["input"]) == [record["input"] for record in records]


def test_ordinary_records_that_mention_spans_still_load_as_records():
    from components.document_loader import load_json

    # An evaluation row may carry its own span columns; only an OTLP export is converted.
    rows = [{"input": "Where is order R17?", "output": "It ships today.",
             "trace_id": "trace-1", "span_id": "span-1"},
            {"input": "Refund order R17?", "output": "Refunded.",
             "trace_id": "trace-2", "span_id": "span-2", "spans": ["lookup_order"]}]

    frame = load_json(json.dumps(rows).encode("utf-8"))
    assert list(frame["span_id"]) == ["span-1", "span-2"]

    lines = load_json(("\n".join(json.dumps(row) for row in rows) + "\n").encode("utf-8"))
    assert list(lines["input"]) == [row["input"] for row in rows]
    assert list(load_json(json.dumps(rows[0]).encode("utf-8"))["span_id"]) == ["span-1"]

    # A bare nesting level of real spans is still converted.
    level = {"spans": [span("u1", end=2, **{
        "gen_ai.operation.name": "chat",
        "gen_ai.output.messages": messages("assistant", "Imported."),
    })]}
    assert list(load_json(json.dumps(level).encode("utf-8"))["output"]) == ["Imported."]


@pytest.mark.parametrize("key", ["scopeSpans", "resourceSpans", "scope_spans"])
def test_empty_reserved_column_and_invalid_container(key):
    from components.document_loader import load_json

    row = {"input": "hello", "output": "hi", key: []}
    assert list(load_json(json.dumps([row]).encode())["input"]) == ["hello"]
    row[key] = [{"spans": ["not an OTLP span"]}]
    assert list(load_json(json.dumps([row]).encode())["output"]) == ["hi"]
    with pytest.raises(ValueError, match=key):
        convert_otel_spans({key: 5})
    assert list(load_json(json.dumps({key: 5}).encode())[key]) == [5]


def test_nested_mixed_rows_are_rejected_and_dataset_kind_is_not_span_evidence():
    from components.document_loader import load_json

    row = {"span_id": "s", "trace_id": TRACE_ID, "kind": "evaluation", "input": "hello"}
    assert list(load_json(json.dumps([row]).encode())["input"]) == ["hello"]
    with pytest.raises(ValueError, match="mixes OTLP"):
        load_json(json.dumps([[span("s"), row]]).encode())
    with pytest.raises(ValueError, match="Duplicate OTLP"):
        convert_otel_spans([span("a"), span("a")])


def test_embedded_spans_stay_with_dataset_fields():
    from components.document_loader import load_json

    embedded = span("s", **{"gen_ai.operation.name": "chat"})
    row = {"input": "original", "expected": "target", "spans": [embedded]}
    assert load_json(json.dumps([row]).encode()).to_dict("records") == [row]


def test_empty_envelope_is_neutral_in_a_span_batch(tmp_path, capsys):
    from components.document_loader import load_json

    path = tmp_path / "batch.jsonl"
    path.write_text('{"resourceSpans": []}\n' + json.dumps(exported_spans()))
    assert list(load_json(path.read_bytes())["trace_id"]) == [TRACE_ID]
    assert main(["trace-import", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["trace_id"] == TRACE_ID


@pytest.mark.parametrize("alternatives", [
    [{"role": "assistant", "content": "draft"}, {"role": "assistant", "content": ""}],
    [{"role": "assistant", "parts": [{"type": "tool_call", "name": "refund", "arguments": {}}]}],
])
def test_empty_alternatives_and_tool_requests_are_not_final_answers(alternatives):
    from components.document_loader import load_json

    item = span("answer", end=1, **{"gen_ai.operation.name": "chat",
                                    "gen_ai.output.messages": alternatives})
    raw = json.dumps(item).encode("utf-8-sig")
    row = load_json(raw).iloc[0]
    assert row["output"] is None
    assert len(row["events"]) == len(alternatives)
    if "parts" in alternatives[0]:
        assert row["events"][0]["message_metadata"]["parts"] == alternatives[0]["parts"]


def test_legacy_snake_case_export_in_cli_and_dataset(tmp_path, capsys):
    from components.document_loader import load_json

    item = span("a", end=1, **{"gen_ai.operation.name": "chat",
                               "gen_ai.output.messages": messages("assistant", "Done")})
    payload = {"resource_spans": [{"instrumentation_library_spans": [{"spans": [item]}]}]}
    empty = {"instrumentation_library": {"name": "legacy"}, "spans": []}
    assert list(load_json(json.dumps([empty, payload]).encode())["output"]) == ["Done"]
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(payload))
    assert list(load_json(path.read_bytes())["output"]) == ["Done"]
    assert main(["trace-import", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["output"] == "Done"


def test_child_prompt_ambiguity_preserves_metadata_without_guessing_a_request():
    agent = span("a", end=10, **{"gen_ai.operation.name": "invoke_agent",
                                "gen_ai.output.messages": messages("assistant", "Final")})
    chats = [span(str(i), parent="a", start=i, end=i+1, **{
        "gen_ai.operation.name": "chat",
        "gen_ai.input.messages": [{"role": "user", "content": text, "custom": i}],
    }) for i, text in enumerate(["First", "Second"], 1)]
    record = convert_otel_spans([agent, *chats])[0]
    assert record["input"] is None and record["output"] == "Final"
    assert [e["message_metadata"]["custom"] for e in record["events"] if e.get("role") == "user"] == [1, 2]
    agent["attributes"]["gen_ai.prompt"] = [{"content": "legacy preamble"},
                                                 {"role": "user", "content": "Explicit request"}]
    assert convert_otel_spans([agent, *chats])[0]["input"] == "Explicit request"
    agent["attributes"]["gen_ai.prompt"] = "Outer request"
    for nested in [chats[:1], chats]:
        assert convert_otel_spans([agent, *nested])[0]["input"] == "Outer request"


def test_invalid_unicode_inside_serialized_messages_prevents_partial_import(tmp_path):
    path = tmp_path / "payload.json"
    output = tmp_path / "traces.jsonl"
    bad = span("invalid", end=4, **{"gen_ai.operation.name": "chat",
                                    "gen_ai.input.messages": messages("user", chr(0xD800))})
    good = span("valid", end=1, **{"gen_ai.operation.name": "chat",
                                  "gen_ai.output.messages": messages("assistant", "Earlier")})
    good["traceId"] = "a" * 32
    path.write_text(json.dumps([good, bad]))
    with pytest.raises(SystemExit) as exc:
        main(["trace-import", str(path), "--out", str(output)])
    assert exc.value.code == 2 and not output.exists()


def test_failed_tool_reaches_a_promoted_judge_without_unselected_fields():
    from types import SimpleNamespace
    from components.eval_workflow.promotion import build_evaluator_definition, promoted_input
    from components.evaluators.llm_judge import LLMJudgeEvaluator
    from components.document_loader import load_json

    empty = {"resourceSpans": [{"scopeSpans": [{"spans": []}]}]}
    outer = span("AB", start=1, end=5, **{"gen_ai.operation.name": "invoke_agent"})
    tool = span("CD", parent="ab", start=2, end=4, status={"code": 2, "message": "refund timeout"},
                **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "issue_refund"})
    row = load_json(json.dumps([empty, outer, tool]).encode()).to_dict("records")[0]
    assert row["events"][0]["depth"] == 1
    row["unselected"] = "secret"
    definition = build_evaluator_definition("Tool error", {"description": "Tool failure ignored"})
    selected = promoted_input(row, definition["input_fields"], {}, binding=definition["input_binding"])
    judge = SimpleNamespace(custom_prompt=definition["prompt"], decision_mode="binary")
    prompt = LLMJudgeEvaluator._build_prompt(judge, "", None, selected)
    assert "refund timeout" in prompt and "issue_refund" in prompt and "secret" not in prompt


def test_mapped_fields_win_and_embedded_traces_require_consent():
    from components.eval_workflow.promotion import promoted_consent_key, promoted_input

    mapping = {"input": "query", "output": "response", "expected": "gold"}
    row = {"input": "wrong", "output": "wrong", "reference": "wrong",
           "query": "Q", "response": "A", "gold": "B", "extra": "C"}
    for missing in (row, dict(row, events=None), dict(row, events=[]), dict(row, events=" ")):
        with pytest.raises(ValueError, match="Missing selected evaluator field: events"):
            promoted_input(missing, ["output", "events"], mapping)
    fields = ["input", "output", "reference", "extra"]
    assert json.loads(promoted_input(row, fields, mapping)) == {key: row[key] for key in fields}
    assert json.loads(promoted_input(row, fields, mapping, binding="roles")) == {
        "input": "Q", "output": "A", "reference": "B", "extra": "C"}
    assert "reference" not in json.loads(promoted_input(row, fields, mapping, False, binding="roles"))
    literal = json.loads(promoted_input(row, fields + ["gold"], mapping, False))
    assert literal["reference"] == row["reference"] and "gold" not in literal
    definition = {"input_fields": ["custom_history"], "expert_examples": [{"input": {"logs": "private"}}]}
    args = ["provider", "model", definition, mapping, True, '[{"custom_history":"one"}]']
    original = promoted_consent_key(*args)
    for index, change in enumerate(["other", "different", {"input_fields": ["custom_history"]},
                                    {}, False, '[{"custom_history":"two"}]']):
        assert promoted_consent_key(*args[:index], change, *args[index + 1:]) != original


def test_legacy_default_artifact_and_event_only_projection():
    import pandas as pd
    from components.eval_workflow.promotion import complete_fields, evaluator_binding, promoted_input
    legacy = {"input_fields": ["input", "output", "reference", "trace"]}
    payload = promoted_input({"query": "Q", "response": "A"}, legacy["input_fields"],
                             {"input": "query", "output": "response"}, binding=evaluator_binding(legacy))
    assert json.loads(payload) == {"input": "Q", "output": "A"}
    frame = pd.DataFrame([{"output": None, "events": [{"type": "tool_call"}]},
                          {"output": "Done", "events": [{"type": "tool_result"}]}])
    assert complete_fields(frame, ["output", "events", "reference"]) == ["events"]
    assert complete_fields(frame, []) == []


def test_event_only_results_export_exact_evidence_without_mapped_output():
    import pandas as pd
    from components.eval_workflow.promotion import promoted_input, result_evidence
    frame = pd.DataFrame([{"events": [{"type": "tool_call", "name": "lookup"}], "query": "private"}])
    mapping = {"input": "query", "output": None}
    inputs = [promoted_input(frame.iloc[0].to_dict(), ["events"], mapping)]
    display = result_evidence(frame, mapping, inputs)
    assert display.to_dict("records") == [{"Judge evidence": inputs[0]}]
    assert "private" not in display.to_csv(index=False)
    assert json.loads(display.to_json(orient="records"))[0]["Judge evidence"] == inputs[0]


def test_portable_binding_survives_export_and_changes_provider_approval():
    from components.eval_workflow.promotion import (
        build_evaluator_definition, promoted_consent_key, validate_evaluator_definition,
    )
    mode = {"description": "Missing evidence"}
    explicit = build_evaluator_definition("Evidence", mode, input_fields=["input", "output"])
    assert validate_evaluator_definition(json.loads(json.dumps(explicit)))["input_binding"] == "columns"
    assert build_evaluator_definition("Evidence", mode)["input_binding"] == "roles"
    def key(value):
        return promoted_consent_key("provider", "model", value, {"input": "query"}, True, "[]")
    assert key(explicit) != key(dict(explicit, input_binding="roles"))
    with pytest.raises(ValueError):
        validate_evaluator_definition(dict(explicit, input_binding="unknown"))


def test_expanding_the_review_batch_requires_fresh_consent():
    import pandas as pd
    from components.eval_workflow.promotion import approved_batch, project_batch, promoted_consent_key

    frame = pd.DataFrame({"events": [["one"], ["two"]]})

    def key(size):
        definition = {"input_fields": ["events"], "input_binding": "columns"}
        rows = project_batch(approved_batch(frame, size), definition, {}, False)
        return promoted_consent_key("provider", "model", definition, {}, False, rows)

    first, both = key(1), key(2)
    assert first != both
    frame.at[1, "events"] = ["replacement"]
    assert first == key(1) and both != key(2)


def test_provider_preview_preserves_numeric_evidence_and_rejects_missing_cells():
    import pandas as pd
    from components.eval_workflow.promotion import project_batch

    value = 0.12345678901234566
    definition = {"input_fields": ["score"], "input_binding": "columns"}
    frame = pd.DataFrame({"score": [value], "private": ["other"]})
    assert json.loads(project_batch(frame, definition, {}, False)[0]) == {"score": value}
    frame.loc[0, "score"] = float("nan")
    with pytest.raises(ValueError, match="Missing selected"):
        project_batch(frame, definition, {}, False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
