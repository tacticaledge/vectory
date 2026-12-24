"""Convert OpenTelemetry GenAI spans into reviewable Vectory trace records.

Spans are evidence, never instructions. Nothing in an export can declare a trace
complete, and a call that reported no token usage stays unknown instead of zero.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, NamedTuple

# Semantic conventions: https://opentelemetry.io/docs/specs/semconv/gen-ai/
GENAI_PREFIX = "gen_ai."
TOOL_OPERATION = "execute_tool"
AGENT_OPERATIONS = ("invoke_agent", "create_agent")
# The keys that hold spans at each OTLP nesting level. A bare ``spans`` list is
# checked separately, since an ordinary record may use that name for its own data.
SPAN_KEYS = ("resourceSpans", "resource_spans", "scopeSpans", "scope_spans",
             "instrumentationLibrarySpans")
# Fields an OTLP span carries beside its ids, which an evaluation record does not.
SPAN_FIELDS = ("startTimeUnixNano", "start_time_unix_nano", "endTimeUnixNano",
               "end_time_unix_nano", "parentSpanId", "parent_span_id", "kind")


class Turn(NamedTuple):
    """One turn of the conversation the import has already recorded.

    ``reply`` marks a turn a call returned, which only that call could have produced,
    ``conversation`` is the conversation the span reported it under, or None when it
    reported none, and ``moment`` is when the span reported it, or None when it
    reported no time.
    """

    role: str
    content: str
    reply: bool
    span_id: str
    moment: int | None
    conversation: str | None


def _integer(value: Any) -> int | None:
    """Read an OTLP integer, which proto JSON encodes as a decimal string."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _mapping(value: Any) -> dict[str, Any]:
    """Read a nested OTLP object, tolerating an export that put something else there."""
    return value if isinstance(value, dict) else {}


def _any_value(value: Any) -> Any:
    """Decode one OTLP AnyValue. Opaque bytes decode as None rather than as text."""
    if not isinstance(value, dict):
        return value
    for key in ("stringValue", "string_value", "doubleValue", "double_value", "boolValue", "bool_value"):
        if key in value:
            return value[key]
    for key in ("intValue", "int_value"):
        if key in value:
            return _integer(value[key])
    for key in ("arrayValue", "array_value"):
        if key in value:
            items = _mapping(value[key]).get("values")
            return [_any_value(item) for item in items] if isinstance(items, list) else []
    for key in ("kvlistValue", "kvlist_value"):
        if key in value:
            return _attributes(_mapping(value[key]).get("values"))
    if "bytesValue" in value or "bytes_value" in value:
        return None
    return value


def _attributes(raw: Any) -> dict[str, Any]:
    """Decode an attribute list, also accepting an already flattened mapping."""
    if isinstance(raw, dict):
        return {str(key): _any_value(item) for key, item in raw.items()}
    attributes: dict[str, Any] = {}
    for item in raw or []:
        if isinstance(item, dict) and isinstance(item.get("key"), str):
            attributes[item["key"]] = _any_value(item.get("value"))
    return attributes


def _field(source: dict, *names: str) -> Any:
    for name in names:
        value = source.get(name)
        if value not in (None, ""):
            return value
    return None


def _first(attributes: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = attributes.get(key)
        if value not in (None, "", [], {}):
            return value
    return None


def _label(source: dict[str, Any], *keys: str) -> str | None:
    value = _first(source, *keys)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _decode(value: Any) -> Any:
    """Parse a JSON-encoded attribute, keeping the raw string when it is not JSON."""
    if isinstance(value, str) and value.strip()[:1] in ("[", "{"):
        try:
            return json.loads(value.strip())
        except json.JSONDecodeError:
            return value
    return value


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return str(value)


def _message_text(message: dict[str, Any]) -> str:
    """Join the parts of one captured message, keeping non-text parts as JSON."""
    parts = message.get("parts")
    if parts is None:
        return _as_text(_field(message, "content", "text", "message"))
    if not isinstance(parts, list):
        parts = [parts]
    chunks = []
    for part in parts:
        if isinstance(part, dict) and str(part.get("type") or "").strip().casefold() == "text":
            chunks.append(_as_text(part.get("content")))
        else:
            chunks.append(_as_text(part))
    return "\n".join(chunk for chunk in chunks if chunk)


def _messages(value: Any) -> list[dict[str, str]]:
    """Normalize captured GenAI messages into ordered role and text pairs."""
    value = _decode(value)
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        text = _as_text(value)
        return [{"role": "unknown", "content": text}] if text else []
    messages = []
    for item in value:
        role = item.get("role") if isinstance(item, dict) else None
        content = _message_text(item) if isinstance(item, dict) else _as_text(item)
        if content:
            messages.append({
                "role": role.strip().casefold() if isinstance(role, str) and role.strip() else "unknown",
                "content": content,
            })
    return messages


def _usage(attributes: dict[str, Any]) -> dict[str, int] | None:
    """Billed tokens for one call, or None when the span did not report them.

    A span that reported one side only counts as unreported, because half a call
    would otherwise read as a complete total.
    """
    input_tokens = _integer(_first(attributes, "gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens"))
    output_tokens = _integer(_first(attributes, "gen_ai.usage.output_tokens", "gen_ai.usage.completion_tokens"))
    if input_tokens is None or output_tokens is None:
        return None
    return {"input_tokens": input_tokens, "output_tokens": output_tokens}


def _timestamp(value: Any) -> str | None:
    nanos = _integer(value)
    if nanos is None or nanos < 0:
        return None
    seconds, remainder = divmod(nanos, 1_000_000_000)
    try:
        moment = datetime.fromtimestamp(seconds, timezone.utc)
    except (OSError, OverflowError, ValueError):
        return None
    return moment.replace(microsecond=remainder // 1000).isoformat().replace("+00:00", "Z")


def _operation(attributes: dict[str, Any]) -> str | None:
    """Resolve the GenAI operation, inferring it from the attributes that are present."""
    operation = attributes.get("gen_ai.operation.name")
    if isinstance(operation, str) and operation.strip():
        return operation.strip().casefold()
    if not any(key.startswith(GENAI_PREFIX) for key in attributes):
        return None
    if _first(attributes, "gen_ai.tool.name", "gen_ai.tool.call.id"):
        return TOOL_OPERATION
    if _first(attributes, "gen_ai.agent.name", "gen_ai.agent.id"):
        return "invoke_agent"
    return "chat"


def _failure(node: dict[str, Any]) -> str | None:
    """Describe a failed span, as an empty string when it carried no error message."""
    status = node["span"].get("status")
    status = status if isinstance(status, dict) else {}
    if _field(status, "code") not in (2, "2", "ERROR", "STATUS_CODE_ERROR"):
        return None
    return _as_text(_field(status, "message") or node["attributes"].get("error.type"))


def _iter_spans(payload: Any, resource: dict[str, Any] | None = None):
    """Yield (span, resource attributes) pairs from OTLP JSON at any nesting depth."""
    if isinstance(payload, list):
        for item in payload:
            yield from _iter_spans(item, resource)
        return
    if not isinstance(payload, dict):
        return
    for key in ("resourceSpans", "resource_spans"):
        if key in payload:
            for entry in payload[key] or []:
                attributes = _attributes(_mapping(_mapping(entry).get("resource")).get("attributes"))
                yield from _iter_spans(entry, attributes)
            return
    for key in ("scopeSpans", "scope_spans", "instrumentationLibrarySpans"):
        if key in payload:
            for entry in payload[key] or []:
                yield from _iter_spans(entry, resource)
            return
    if "spans" in payload:
        for span in payload["spans"] or []:
            if isinstance(span, dict):
                yield span, resource or {}
        return
    if _field(payload, "spanId", "span_id"):
        yield payload, resource or {}


def _is_span(payload: Any) -> bool:
    """True for one OTLP span: a span id and a trace id beside a span's own fields.

    An evaluation record that happens to carry a ``span_id`` or ``trace_id`` column is
    not an export, so the span shape has to be present before the importer claims it.
    """
    return (isinstance(payload, dict)
            and bool(_field(payload, "spanId", "span_id"))
            and bool(_field(payload, "traceId", "trace_id"))
            and any(key in payload for key in SPAN_FIELDS))


def is_span_payload(payload: Any) -> bool:
    """True when a payload holds OTLP spans: an export, a nesting level, or one span."""
    if isinstance(payload, list):
        return bool(payload) and all(is_span_payload(item) for item in payload)
    if not isinstance(payload, dict):
        return False
    if any(key in payload for key in SPAN_KEYS):
        return True
    spans = payload.get("spans")
    if isinstance(spans, list) and spans and all(_is_span(span) for span in spans):
        return True
    return _is_span(payload)


def check_span_payloads(payloads: list[Any]) -> bool:
    """Whether every payload holds spans, refusing input that mixes them with records.

    Converting a mixed file would silently drop the ordinary records, since only the
    spans are read, so the mix is reported instead of partly converted.
    """
    holds_spans = [is_span_payload(payload) for payload in payloads]
    if any(holds_spans) and not all(holds_spans):
        raise ValueError(
            "Input mixes OTLP span payloads with other records; load the span export on its own"
        )
    return bool(holds_spans) and all(holds_spans)


def _nodes(entries: list[tuple[dict, dict]]) -> dict[str, dict[str, Any]]:
    nodes = {}
    for index, (span, resource) in enumerate(entries):
        attributes = _attributes(_field(span, "attributes"))
        span_id = str(_field(span, "spanId", "span_id") or f"span-{index}")
        nodes[span_id] = {
            "span_id": span_id,
            "parent": str(_field(span, "parentSpanId", "parent_span_id") or ""),
            "span": span,
            "resource": resource,
            "attributes": attributes,
            "operation": _operation(attributes),
            "start": _integer(_field(span, "startTimeUnixNano", "start_time_unix_nano")) or 0,
            "index": index,
        }
    return nodes


def _genai_parent(nodes: dict[str, dict[str, Any]], retained: set[str], span_id: str) -> str | None:
    """Find the nearest ancestor that carries GenAI attributes.

    An uninstrumented HTTP or database span between two GenAI spans must not hide
    the nesting the agent actually produced.
    """
    seen = {span_id}
    parent = nodes[span_id]["parent"]
    while parent in nodes and parent not in seen:
        if parent in retained:
            return parent
        seen.add(parent)
        parent = nodes[parent]["parent"]
    return None


def _tree(nodes: dict[str, dict[str, Any]], retained: set[str]) -> dict[str | None, list[str]]:
    """Group the retained spans under their nearest GenAI ancestor, earliest start first."""
    children: dict[str | None, list[str]] = {None: []}
    children.update({span_id: [] for span_id in retained})
    for span_id in retained:
        nodes[span_id]["genai_parent"] = _genai_parent(nodes, retained, span_id)
        children[nodes[span_id]["genai_parent"]].append(span_id)
    for siblings in children.values():
        siblings.sort(key=lambda span_id: (nodes[span_id]["start"], nodes[span_id]["index"]))
    return children


def _moment(node: dict[str, Any], closing: bool = False) -> int | None:
    """When an event happened: the span end for a closing event, the start otherwise.

    A span that did not report the time an event needs reports None, so the event
    keeps the place the walk gave it instead of claiming an earlier moment.
    """
    span = node["span"]
    if closing:
        return _integer(_field(span, "endTimeUnixNano", "end_time_unix_nano"))
    return _integer(_field(span, "startTimeUnixNano", "start_time_unix_nano"))


def _base(node: dict[str, Any], depth: int, closing: bool = False) -> dict[str, Any]:
    """Span placement shared by every event, timed at the span start or at its end."""
    moment = _moment(node, closing)
    return {
        "span_id": node["span_id"],
        "parent_span_id": node["genai_parent"],
        "depth": depth,
        # A span that reported no end time leaves the time of its reply or result
        # unknown rather than presenting its start time as the moment it finished.
        # Only the event ordering falls back, and it does so in ``_events``.
        "timestamp": _timestamp(moment),
    }


def _ancestors(nodes: dict[str, dict[str, Any]], span_id: str) -> set[str]:
    """The enclosing GenAI spans of one span, guarding against a parent cycle."""
    enclosing: set[str] = set()
    parent = nodes[span_id].get("genai_parent")
    while parent and parent not in enclosing:
        enclosing.add(parent)
        parent = nodes[parent].get("genai_parent")
    return enclosing


def _prior(history: list[Turn], start: int | None) -> list[Turn]:
    """The recorded turns that are known to precede a call that started at ``start``.

    Replay is a causal claim, and the walk visits a span tree depth first, so a
    sibling that overlaps this call can already have appended the reply it returned
    later. Scanning stops at the first turn reported after this call began, which
    keeps that reply from making captured input look like a replay.
    """
    if start is None:
        return history
    prior: list[Turn] = []
    for turn in history:
        if turn.moment is not None and turn.moment > start:
            break
        prior.append(turn)
    return prior


def _same_conversation(turn: Turn, conversation: str | None) -> bool:
    """Whether a recorded turn can be history for a call in ``conversation``.

    Replay happens inside one conversation, so two conversations that repeat the same
    text are not each other's history. A span that reported no conversation id places
    no turn outside the call's conversation, so only two reported ids that differ rule
    a replay out.
    """
    return turn.conversation is None or conversation is None or turn.conversation == conversation


def _replayed(history: list[Turn], turns: list[tuple[str, str]], ancestors: set[str]) -> int:
    """How many leading turns of a call the history already records as a replay.

    Matching text alone is not evidence that a turn was replayed, so an overlap only
    counts when something establishes the replay: a captured reply inside it, which
    only an earlier call in the same conversation could have produced, or an
    enclosing span that recorded those turns before handing them down. Repeated text
    on independent spans is kept as the separate turns the spans captured, and the
    caller passes only the history of the conversation this call reported.
    """
    for count in range(min(len(history), len(turns)), 0, -1):
        overlap = history[-count:]
        if [(turn.role, turn.content) for turn in overlap] != turns[:count]:
            continue
        if any(turn.reply for turn in overlap) or overlap[-1].span_id in ancestors:
            return count
    return 0


def _opening_events(node: dict[str, Any], depth: int, history: list[Turn],
                    ancestors: set[str]) -> list[dict[str, Any]]:
    """Events recorded when a span opens: a tool call, or the input turns of one call."""
    attributes = node["attributes"]
    span_name = _label(node["span"], "name")
    if node["operation"] == TOOL_OPERATION:
        call = {
            "type": "tool_call",
            "name": _label(attributes, "gen_ai.tool.name") or span_name,
            "id": _label(attributes, "gen_ai.tool.call.id"),
            "input": _decode(attributes.get("gen_ai.tool.call.arguments")),
        }
        return [{**call, **_base(node, depth)}]
    events = []
    start = _moment(node)
    conversation = _label(attributes, "gen_ai.conversation.id")
    turns = [(message["role"], message["content"])
             for message in _messages(_first(attributes, "gen_ai.input.messages", "gen_ai.prompt"))]
    # A later call replays the history of an earlier one in the same conversation;
    # record that prefix once.
    recorded = _prior([turn for turn in history if _same_conversation(turn, conversation)], start)
    for role, content in turns[_replayed(recorded, turns, ancestors):]:
        history.append(Turn(role, content, False, node["span_id"], start, conversation))
        events.append({"type": "message", "role": role, "content": content, **_base(node, depth)})
    return events


def _closing_events(node: dict[str, Any], depth: int, history: list[Turn]) -> list[dict[str, Any]]:
    """Events recorded when a span ends: the tool result, or the reply the call returned.

    A reply is the work the span finished, so it is recorded at the span end, after
    the nested spans that produced it. The nesting still reads from ``span_id`` and
    ``parent_span_id``, which every event of the span carries.
    """
    attributes = node["attributes"]
    operation = node["operation"]
    failure = _failure(node)
    if operation == TOOL_OPERATION:
        result = {
            "type": "tool_result",
            "id": _label(attributes, "gen_ai.tool.call.id"),
            "output": _decode(attributes.get("gen_ai.tool.call.result")),
            "success": failure is None,
        }
        if failure is not None:
            result["error"] = failure or TOOL_OPERATION
        return [{**result, **_base(node, depth, closing=True)}]
    span_name = _label(node["span"], "name")
    outputs = _messages(_first(attributes, "gen_ai.output.messages", "gen_ai.completion"))
    content = "\n".join(message["content"] for message in outputs)
    if operation in AGENT_OPERATIONS:
        role, name, call = "agent", _label(attributes, "gen_ai.agent.name") or span_name, {}
    else:
        role = outputs[0]["role"] if outputs and outputs[0]["role"] != "unknown" else "assistant"
        name = span_name
        # Keep usage even when it is None: an unreported call stays unknown, never zero.
        call = {"model": _label(attributes, "gen_ai.response.model", "gen_ai.request.model"),
                "usage": _usage(attributes)}
        if content:
            # The model's own reply is part of the history the next call replays. An
            # agent reply is not: the calls it drove replay the turns, not its answer.
            history.append(Turn(role, content, True, node["span_id"], _moment(node, closing=True),
                                _label(attributes, "gen_ai.conversation.id")))
    return [{"type": "message", "role": role, "name": name, "content": content, **call,
             **({"success": False, "error": failure or operation} if failure is not None else {}),
             **_base(node, depth, closing=True)}]


def _events(nodes: dict[str, dict[str, Any]], children: dict[str | None, list[str]],
            order: list[str]) -> list[dict[str, Any]]:
    """Walk the span tree depth first, then order the events by when they happened.

    Walking depth first keeps the work a span produced between what it received and
    what it returned, and the final ordering by span time keeps concurrent siblings
    in application order: a tool that is still running does not report its result
    before a tool that started later reports its call. A span that reported no
    time stays where the walk placed it.

    ``order`` lists the roots first and then every retained span, so a malformed
    export whose parent references form a cycle still reports each of its spans once.
    """
    timed: list[tuple[int, int, dict[str, Any]]] = []
    history: list[Turn] = []
    visited: set[str] = set()
    clock = 0
    for root in order:
        stack = [(root, 0, False)]
        while stack:
            span_id, depth, closing = stack.pop()
            node = nodes[span_id]
            if closing:
                produced = _closing_events(node, depth, history)
            else:
                if span_id in visited:
                    continue
                visited.add(span_id)
                produced = _opening_events(node, depth, history, _ancestors(nodes, span_id))
                stack.append((span_id, depth, True))
                stack.extend((child, depth + 1, False) for child in reversed(children[span_id])
                             if child not in visited)
            moment = _moment(node, closing)
            clock = clock if moment is None else moment
            for event in produced:
                timed.append((clock, len(timed), event))
    timed.sort(key=lambda item: item[:2])
    return [event for _, _, event in timed]


def _totals(events: list[dict[str, Any]]) -> dict[str, int] | None:
    """Sum reported token usage, or None when no model call reported any.

    A positive ``calls_without_usage`` makes the totals a lower bound, so a partly
    instrumented trace is never read as a complete cost.
    """
    calls = [event for event in events if "usage" in event]
    reported = [event["usage"] for event in calls if event["usage"]]
    if not reported:
        return None
    return {
        "input_tokens": sum(usage["input_tokens"] for usage in reported),
        "output_tokens": sum(usage["output_tokens"] for usage in reported),
        "calls_with_usage": len(reported),
        "calls_without_usage": len(calls) - len(reported),
    }


def _shared(attributes: list[dict[str, Any]], *keys: str) -> str | None:
    """The first value any span in the trace reported for a trace-level label."""
    return next((label for item in attributes if (label := _label(item, *keys))), None)


def _record(trace_id: str, entries: list[tuple[dict, dict]]) -> dict[str, Any] | None:
    nodes = _nodes(entries)
    retained = {span_id for span_id, node in nodes.items() if node["operation"]}
    if not retained:
        return None
    children = _tree(nodes, retained)
    ranked = sorted(retained, key=lambda span_id: (nodes[span_id]["start"], nodes[span_id]["index"]))
    events = _events(nodes, children, children[None] + ranked)
    # Read trace-level labels in span order, never in set order, so two imports of
    # one export agree on the labels they report.
    attributes = [nodes[span_id]["attributes"] for span_id in ranked]
    resource = next((nodes[span_id]["resource"] for span_id in ranked if nodes[span_id]["resource"]), {})
    asked = [event for event in events if event.get("role") == "user" and event.get("content")]
    # The answer under review is the outermost agent's reply when an agent was
    # instrumented, since a nested model reply is intermediate work. An agent whose
    # reply was not captured leaves the answer unknown rather than borrowing one.
    agents = [event for event in events if event.get("role") == "agent"]
    if agents:
        outermost = min(event["depth"] for event in agents)
        answered = [event for event in agents if event["depth"] == outermost and event.get("content")]
    else:
        answered = [event for event in events if "usage" in event and event.get("content")]
    metadata = {
        "source": "opentelemetry",
        "span_count": len(retained),
        "service": _label(resource, "service.name"),
        "provider": _shared(attributes, "gen_ai.provider.name", "gen_ai.system"),
        "conversation_id": _shared(attributes, "gen_ai.conversation.id"),
    }
    return {
        "trace_id": trace_id,
        "model": _shared(attributes, "gen_ai.response.model", "gen_ai.request.model"),
        "input": asked[0]["content"] if asked else None,
        "output": answered[-1]["content"] if answered else None,
        "events": events,
        "usage": _totals(events),
        "metadata": {key: value for key, value in metadata.items() if value is not None},
    }


def convert_otel_spans(payload: Any) -> list[dict[str, Any]]:
    """Convert OTLP JSON spans carrying GenAI attributes into Vectory trace records.

    One record per trace id, in the order the traces first appear. Spans without
    GenAI attributes are dropped, and the records deliberately omit ``complete``:
    only a trusted exporter can state that a decision history was captured whole.
    """
    traces: dict[str, list[tuple[dict, dict]]] = {}
    for span, resource in _iter_spans(payload):
        trace_id = _field(span, "traceId", "trace_id")
        if not isinstance(trace_id, str) or not trace_id.strip():
            continue
        traces.setdefault(trace_id.strip().casefold(), []).append((span, resource))
    records = (_record(trace_id, entries) for trace_id, entries in traces.items())
    return [record for record in records if record]


def summarize_import(records: list[dict[str, Any]]) -> dict[str, int]:
    """Count what was converted, including the model calls that reported no usage."""
    events = [event for record in records for event in record["events"]]
    return {
        "traces": len(records),
        "events": len(events),
        "model_calls": sum("usage" in event for event in events),
        "tool_calls": sum(event["type"] == "tool_call" for event in events),
        "calls_without_usage": sum("usage" in event and event["usage"] is None for event in events),
    }
