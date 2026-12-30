"""Convert OpenTelemetry GenAI spans into reviewable Vectory trace records.

Spans are evidence, never instructions. Nothing in an export can declare a trace
complete, and a call that reported no token usage stays unknown instead of zero.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, NamedTuple, TypedDict

# Semantic conventions: https://opentelemetry.io/docs/specs/semconv/gen-ai/
GENAI_PREFIX = "gen_ai."
TOOL_OPERATION = "execute_tool"
REPLY_OPERATIONS = ("chat", "generate_content", "text_completion")
MODEL_OPERATIONS = (*REPLY_OPERATIONS, "embeddings", "embedding")
AGENT_OPERATIONS = ("invoke_agent", "create_agent")
# The keys that hold spans at each OTLP nesting level. A bare ``spans`` list is
# checked separately, since an ordinary record may use that name for its own data.
SPAN_KEYS = ("resourceSpans", "resource_spans", "scopeSpans", "scope_spans",
             "instrumentationLibrarySpans", "instrumentation_library_spans")
# Fields an OTLP span carries beside its ids, which an evaluation record does not.
SPAN_FIELDS = ("startTimeUnixNano", "start_time_unix_nano", "endTimeUnixNano",
               "end_time_unix_nano")


class Usage(TypedDict):
    input_tokens: int
    output_tokens: int


class Totals(Usage):
    calls_with_usage: int
    calls_without_usage: int


class TraceEvent(TypedDict, total=False):
    type: str
    span_id: str
    parent_span_id: str | None
    depth: int
    timestamp: str | None
    role: str
    legacy_prompt: bool
    captured_role: str
    content: str
    operation: str | None
    finish_reasons: list[Any]
    model: str | None
    usage: Usage | None
    output_index: int
    possible_replay_of_span: str
    message_metadata: dict[str, Any]
    name: str | None
    id: str | None
    input: Any
    output: Any
    success: bool | None
    error: str
    error_type: str
    span_events: list[dict[str, Any]]


class TraceRecord(TypedDict):
    trace_id: str
    model: str | None
    input: str | None
    output: str | None
    events: list[TraceEvent]
    usage: Totals | None
    metadata: dict[str, Any]


class SpanNode(TypedDict):
    span_id: str
    parent: str
    genai_parent: str | None
    span: dict[str, Any]
    resource: dict[str, Any]
    attributes: dict[str, Any]
    operation: str | None
    start: int
    index: int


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
    identity: str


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
    """Decode one OTLP AnyValue. Keep opaque OTLP bytes tagged and base64-encoded."""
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
    for key in ("bytesValue", "bytes_value"):
        if key in value:
            return {"bytesValue": value[key]}
    return value


def _attributes(raw: Any) -> dict[str, Any]:
    """Decode an attribute list, also accepting an already flattened mapping."""
    if isinstance(raw, dict):
        return {str(key): _any_value(item) for key, item in raw.items()}
    attributes: dict[str, Any] = {}
    for item in raw if isinstance(raw, list) else []:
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
        return value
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


def _messages(value: Any) -> list[dict[str, Any]]:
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
        if content or isinstance(item, dict):
            messages.append({
                "role": role.strip().casefold() if isinstance(role, str) and role.strip() else "unknown",
                "content": content,
                **({k: v for k, v in item.items() if k not in ("role", "content")}
                   if isinstance(item, dict) else {}),
            })
    return messages


def _usage(attributes: dict[str, Any]) -> Usage | None:
    """Billed tokens for one call, or None when the span did not report them.

    A span that reported one side only counts as unreported, because half a call
    would otherwise read as a complete total.
    """
    input_tokens = _integer(_first(attributes, "gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens"))
    output_tokens = _integer(_first(attributes, "gen_ai.usage.output_tokens", "gen_ai.usage.completion_tokens"))
    if input_tokens is None or output_tokens is None or min(input_tokens, output_tokens) < 0:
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
    if remainder % 1000:
        return f"{moment.strftime('%Y-%m-%dT%H:%M:%S')}.{remainder:09d}Z"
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
    if _first(attributes, "gen_ai.request.model", "gen_ai.response.model", "gen_ai.input.messages",
              "gen_ai.output.messages", "gen_ai.completion", "gen_ai.prompt"):
        return "chat"
    return "unknown"


def _outcome(node: SpanNode) -> TraceEvent:
    """Preserve the reported error type even when status is missing or contradictory."""
    status = _mapping(node["span"].get("status"))
    code = _field(status, "code")
    error_type = _label(node["attributes"], "error.type")
    outcome: TraceEvent = {}
    if error_type:
        outcome["error_type"] = error_type
    if not isinstance(code, bool) and code in (1, "1", "OK", "STATUS_CODE_OK"):
        outcome["success"] = True
    elif code in (2, "2", "ERROR", "STATUS_CODE_ERROR") or error_type:
        outcome["success"] = False
        outcome["error"] = _as_text(_field(status, "message") or error_type or node["operation"])
    return outcome


def _entries(payload: dict, key: str) -> list:
    entries = payload[key]
    if not isinstance(entries, list) or not all(isinstance(item, dict) for item in entries):
        raise ValueError(f"OTLP {key} must be an array of objects")
    return entries


def _container_key(payload: dict) -> str | None:
    """Aliases are alternative formats. Never guess between sibling containers."""
    keys = [key for key in (*SPAN_KEYS, "spans") if key in payload]
    if len(keys) > 1 or (keys and _is_span(payload)):
        raise ValueError("Ambiguous OTLP envelope: use one container per level")
    return keys[0] if keys else None


def _iter_spans(payload: Any, resource: dict[str, Any] | None = None):
    """Yield spans and resource attributes without dropping malformed siblings."""
    if isinstance(payload, list):
        for item in payload:
            yield from _iter_spans(item, resource)
        return
    if isinstance(payload, dict):
        if any(k in payload for k in RECORD_FIELDS) or ("events" in payload and not _is_span(payload)):
            raise ValueError("Input mixes OTLP span payloads with evaluation records")
        key = _container_key(payload)
        if key in SPAN_KEYS:
            for entry in _entries(payload, key):
                attributes = resource
                if key in ("resourceSpans", "resource_spans"):
                    attributes = _attributes(_mapping(entry.get("resource")).get("attributes"))
                yield from _iter_spans(entry, attributes)
            return
        if key == "spans":
            for span in _entries(payload, "spans"):
                if not _is_span(span):
                    raise ValueError("Invalid OTLP span in spans array")
                yield span, resource or {}
            return
        if _is_span(payload):
            yield payload, resource or {}
            return
    raise ValueError("Expected an OTLP container or a span with trace and span IDs and span fields")


RECORD_FIELDS = ("input", "output", "expected", "prompt", "response",
                 "question", "answer", "reference", "messages")


def _is_span(payload: Any) -> bool:
    """True for one OTLP span: a span id and a trace id beside a span's own fields.

    An evaluation record that happens to carry a ``span_id`` or ``trace_id`` column is
    not an export, so the span shape has to be present before the importer claims it.
    """
    return (isinstance(payload, dict)
            and not any(k in payload for k in RECORD_FIELDS)
            and all(isinstance(value, str) and value.strip() for value in (
                _field(payload, "spanId", "span_id"), _field(payload, "traceId", "trace_id")))
            and any(_integer(payload.get(key)) is not None for key in SPAN_FIELDS))


def _contains_span(value: Any) -> bool:
    """Look through OTLP levels only, never arbitrary fields of an evaluation row."""
    if isinstance(value, list):
        return any(_contains_span(entry) for entry in value)
    return isinstance(value, dict) and (
        _is_span(value) or any(_contains_span(value[key]) for key in (*SPAN_KEYS, "spans")
                               if key in value)
    )


def is_span_payload(payload: Any) -> bool:
    """True when a payload holds OTLP spans: an export, a nesting level, or one span."""
    if isinstance(payload, list):
        return check_span_payloads(payload)
    if not isinstance(payload, dict):
        return False
    # Embedded spans are evidence belonging to that evaluation row. Only
    # auto-convert actual OTLP envelopes and standalone spans.
    if any(k in payload for k in RECORD_FIELDS):
        return False
    if "events" in payload and not _is_span(payload):
        return False
    envelope_keys = {*SPAN_KEYS, "spans", "resource", "scope", "schemaUrl", "schema_url",
                     "instrumentationLibrary", "instrumentation_library"}
    if set(payload).difference(envelope_keys):
        return _is_span(payload)
    if not _contains_span(payload):
        return False
    key = _container_key(payload)
    if key in SPAN_KEYS:
        return True
    spans = payload.get("spans")
    if isinstance(spans, list) and any(_is_span(span) for span in spans):
        if not all(_is_span(span) for span in spans):
            raise ValueError("Invalid OTLP span in spans array")
        return True
    return _is_span(payload)


def _empty_export(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    levels = set(value).intersection((*SPAN_KEYS, "spans"))
    if len(levels) != 1 or set(value) - levels - {"scope", "resource", "schemaUrl", "schema_url",
                                                   "instrumentationLibrary", "instrumentation_library"}:
        return False
    key = levels.pop()
    entries = value[key]
    return isinstance(entries, list) and (not entries or (key != "spans" and all(map(_empty_export, entries))))


def check_span_payloads(payloads: list[Any]) -> bool:
    """Whether every payload holds spans, refusing input that mixes them with records.

    Converting a mixed file would silently drop the ordinary records, since only the
    spans are read, so the mix is reported instead of partly converted.
    """
    holds_spans = [is_span_payload(payload) for payload in payloads]
    # An unambiguous empty export can be part of a batch. On its own it
    # has too little evidence to take over a user's Dataset column.
    if any(holds_spans) and not all(
        holds or _empty_export(item)
        for holds, item in zip(holds_spans, payloads)
    ):
        raise ValueError(
            "Input mixes OTLP span payloads with other records; load the span export on its own"
        )
    return any(holds_spans)


def _nodes(entries: list[tuple[dict, dict]]) -> dict[str, SpanNode]:
    nodes: dict[str, SpanNode] = {}
    for index, (span, resource) in enumerate(entries):
        attributes = _attributes(_field(span, "attributes"))
        span_id = _field(span, "spanId", "span_id").strip().casefold()
        if span_id in nodes:
            raise ValueError("Duplicate OTLP span ID in one trace")
        nodes[span_id] = {
            "span_id": span_id,
            "genai_parent": None,
            "parent": str(_field(span, "parentSpanId", "parent_span_id") or "").strip().casefold(),
            "span": span,
            "resource": resource,
            "attributes": attributes,
            "operation": _operation(attributes),
            "start": _integer(_field(span, "startTimeUnixNano", "start_time_unix_nano")) or 0,
            "index": index,
        }
    return nodes


def _genai_parent(nodes: dict[str, SpanNode], retained: set[str], span_id: str) -> str | None:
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


def _tree(nodes: dict[str, SpanNode], retained: set[str]) -> dict[str | None, list[str]]:
    """Group the retained spans under their nearest GenAI ancestor, earliest start first."""
    children: dict[str | None, list[str]] = {None: []}
    children.update({span_id: [] for span_id in retained})
    for span_id in retained:
        nodes[span_id]["genai_parent"] = _genai_parent(nodes, retained, span_id)
    # A cycle cannot establish containment. Keep its members as independent
    # roots so their captured times still order them deterministically.
    done = set()
    for span_id in retained:
        chain = {}
        parent = span_id
        while parent and parent not in done and parent not in chain:
            chain[parent] = len(chain)
            parent = nodes[parent]["genai_parent"]
        if parent in chain:
            for member in list(chain)[chain[parent]:]:
                nodes[member]["genai_parent"] = None
        done.update(chain)
    for span_id in retained:
        children[nodes[span_id]["genai_parent"]].append(span_id)
    for siblings in children.values():
        siblings.sort(key=lambda span_id: (nodes[span_id]["start"], nodes[span_id]["index"]))
    return children


def _moment(node: SpanNode, closing: bool = False) -> int | None:
    """When an event happened: the span end for a closing event, the start otherwise.

    A span that did not report the time an event needs reports None, so the event
    keeps the place the walk gave it instead of claiming an earlier moment.
    """
    span = node["span"]
    if closing:
        return _integer(_field(span, "endTimeUnixNano", "end_time_unix_nano"))
    return _integer(_field(span, "startTimeUnixNano", "start_time_unix_nano"))


def _base(node: SpanNode, depth: int, closing: bool = False) -> dict[str, Any]:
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


def _identity(message: dict[str, Any]) -> str:
    """Include captured identifiers, even within a structured tool result part."""
    fields = {key: message[key] for key in ("id", "message_id", "messageId", "tool_call_id",
              "toolCallId", "name", "tool_calls", "function_call", "choice_index", "index") if key in message}
    parts = message.get("parts")
    if isinstance(parts, list) and any(
        not isinstance(part, dict) or part.get("type") != "text" or set(part) - {"type", "content"}
        for part in parts
    ):
        fields["parts"] = parts
    return json.dumps(fields, sort_keys=True)


def _possible_replay(history: list[Turn], turns: list[tuple[str, str, str]], start: int) -> int:
    """Compare only the bounded suffix of a single explicit conversation."""
    for count in range(min(len(history), len(turns)), 0, -1):
        overlap = history[-count:]
        # Tree ordering can move a child after a reply that had not yet
        # finished at the child's reported start. Check raw nanoseconds.
        if any(t.moment is None or t.moment > start for t in overlap):
            continue
        if any(t.reply for t in overlap) and [(t.role, t.content, t.identity) for t in overlap] == turns[:count]:
            return count
    return 0


def _opening_events(node: SpanNode, depth: int, history: dict[str, list[Turn]]) -> list[TraceEvent]:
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
    instructions = _decode(attributes.get("gen_ai.system_instructions"))
    if instructions:
        parts = instructions if isinstance(instructions, list) else [instructions]
        content = _message_text({"parts": parts})
        if content:
            events.append({"type": "message", "role": "system", "content": content, **_base(node, depth)})
    start = _moment(node)
    conversation = _label(attributes, "gen_ai.conversation.id")
    raw_input = _first(attributes, "gen_ai.input.messages")
    legacy = raw_input is None
    inputs = _messages(attributes.get("gen_ai.prompt") if legacy else raw_input)
    turns = [(message["role"], message["content"], _identity(message)) for message in inputs]
    # Preserve every input. A match is only a hint for reviewers.
    recorded = history.setdefault(conversation, []) if turns and conversation and start is not None else []
    overlap = _possible_replay(recorded, turns, start) if recorded and start is not None else 0
    for index, (role, content, identity) in enumerate(turns):
        event = {"type": "message", "role": role, "content": content, **_base(node, depth)}
        if legacy and role == "unknown":
            event["legacy_prompt"] = True
        metadata = {k: v for k, v in inputs[index].items() if k not in ("role", "content")}
        if metadata:
            event["message_metadata"] = metadata
        if index < overlap:
            event["possible_replay_of_span"] = recorded[index - overlap].span_id
        else:
            recorded.append(Turn(role, content, False, node["span_id"], start, conversation, identity))
        events.append(event)
    return events


def _closing_events(node: SpanNode, depth: int, history: dict[str, list[Turn]]) -> list[TraceEvent]:
    """Events recorded when a span ends: the tool result, or the reply the call returned.

    A reply is the work the span finished, so it is recorded at the span end, after
    the nested spans that produced it. The nesting still reads from ``span_id`` and
    ``parent_span_id``, which every event of the span carries.
    """
    attributes = node["attributes"]
    operation = node["operation"]
    outcome = _outcome(node)
    # Keep native evidence on exactly one closing event. Never interpret an
    # exception or an arbitrary native event as a user turn or a tool dispatch.
    native = _entries(node["span"], "events") if "events" in node["span"] else []
    if operation == TOOL_OPERATION:
        if native:
            outcome["span_events"] = native
        result = {
            "type": "tool_result",
            "id": _label(attributes, "gen_ai.tool.call.id"),
            "output": _decode(attributes.get("gen_ai.tool.call.result")),
            "success": None,
            **outcome,
        }
        return [{**result, **_base(node, depth, closing=True)}]
    span_name = _label(node["span"], "name")
    outputs = _messages(_first(attributes, "gen_ai.output.messages", "gen_ai.completion"))
    agent = operation in AGENT_OPERATIONS
    name = (_label(attributes, "gen_ai.agent.name") or span_name) if agent else span_name
    events = []
    # A span with no captured reply still carries its status and usage.
    for index, message in enumerate(outputs or [{"role": "unknown", "content": ""}]):
        role, content = message["role"], message["content"]
        event = {"type": "message", "role": "agent" if agent else ("assistant" if role == "unknown" else role),
                 "name": name, "content": content, "output_index": index, **_base(node, depth, closing=True)}
        if agent and role != "unknown":
            event["captured_role"] = role
        metadata = {k: v for k, v in message.items() if k not in ("role", "content")}
        if metadata:
            event["message_metadata"] = metadata
        event.update(outcome)
        if index == 0 and native:
            event["span_events"] = native
        event["operation"] = operation
        reasons = _decode(attributes.get("gen_ai.response.finish_reasons"))
        if reasons:
            event["finish_reasons"] = reasons if isinstance(reasons, list) else [reasons]
        if operation in MODEL_OPERATIONS:
            event["model"] = _label(attributes, "gen_ai.response.model", "gen_ai.request.model")
            if index == 0:
                event["usage"] = _usage(attributes)
            conversation = _label(attributes, "gen_ai.conversation.id")
            end = _moment(node, closing=True)
            if (conversation and end is not None and operation in REPLY_OPERATIONS
                    and len(outputs) == 1 and _answer_text(event)):
                history.setdefault(conversation, []).append(
                    Turn(event["role"], content, True, node["span_id"], end, conversation, _identity(message)))
        events.append(event)
    return events


def _events(nodes: dict[str, SpanNode], children: dict[str | None, list[str]],
            order: list[str]) -> list[TraceEvent]:
    """Order boundaries before replay detection so concurrent branches share a timeline.

    An untimed end inherits the latest descendant boundary for ordering only.
    Ties preserve tree order. Cycles are bounded by the visited set.
    """
    boundaries: list[tuple[int, str, int, bool]] = []
    ends: list[int] = []
    starts: list[int] = []
    visited: set[str] = set()
    clock = 0
    for root in order:
        stack = [(root, 0, False)]
        while stack:
            span_id, depth, closing = stack.pop()
            node = nodes[span_id]
            moment = _moment(node, closing)
            if closing:
                starts.pop()
                latest = ends.pop()
                clock = latest if moment is None else max(latest, moment)
                if ends:
                    ends[-1] = max(ends[-1], latest, clock)
            else:
                if span_id in visited:
                    continue
                visited.add(span_id)
                clock = clock if moment is None else moment
                if starts:
                    clock = max(clock, starts[-1])
                starts.append(clock)
                ends.append(clock)
                stack.append((span_id, depth, True))
                stack.extend((child, depth + 1, False) for child in reversed(children[span_id])
                             if child not in visited)
            boundaries.append((clock, span_id, depth, closing))

    history: dict[str, list[Turn]] = {}
    events = []
    for _, span_id, depth, closing in sorted(boundaries, key=lambda item: item[0]):
        node = nodes[span_id]
        if closing:
            events.extend(_closing_events(node, depth, history))
        else:
            events.extend(_opening_events(node, depth, history))
    return events


def _totals(events: list[TraceEvent]) -> Totals | None:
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


def _answer_text(event: TraceEvent) -> str | None:
    """Return text only. A tool request or non-text part is never a final answer."""
    if event.get("success") is False or event.get("captured_role", event["role"]) not in ("assistant", "agent", "model"):
        return None
    metadata = event.get("message_metadata", {})
    reason = metadata.get("finish_reason", metadata.get("finishReason"))
    if reason is not None and str(reason).strip().lower() not in ("stop", "end_turn", "eos"):
        return None
    if any(str(v).strip().lower() not in ("stop", "end_turn", "eos") for v in event.get("finish_reasons", [])):
        return None
    if metadata.get("tool_calls") or metadata.get("function_call"):
        return None
    parts = metadata.get("parts")
    if parts is None:
        return event["content"] or None
    if not isinstance(parts, list):
        parts = [parts]
    if any(not isinstance(part, dict) or part.get("type") != "text"
           or not isinstance(part.get("content"), str) for part in parts):
        return None
    return event["content"] or None


def _record(trace_id: str, entries: list[tuple[dict, dict]]) -> TraceRecord | None:
    nodes = _nodes(entries)
    retained = {span_id for span_id, node in nodes.items() if node["operation"]}
    if not retained:
        return None
    children = _tree(nodes, retained)
    ranked = sorted(retained, key=lambda span_id: (nodes[span_id]["start"], nodes[span_id]["index"]))
    events = _events(nodes, children, children[None] + ranked)
    # Neither completion order nor candidate index establishes which draft
    # the application selected. Require one authoritative span and one reply.
    roots = [e for e in events if e["depth"] == 0]
    answered = [e for e in roots if e.get("operation") in (*AGENT_OPERATIONS, *REPLY_OPERATIONS)]
    answer = _answer_text(answered[0]) if len(answered) == 1 else None
    # Only pair a reply with a request from the same branch. The agent
    # may have captured the user turn on a nested chat call.
    answer_roots = {e["span_id"] for e in answered}
    branch = set(answer_roots)
    user_spans = set(branch)
    pending = list(branch)
    visited = set(branch)
    while pending:
        parent = pending.pop()
        for child in children.get(parent, []):
            if child in visited:
                continue
            visited.add(child)
            pending.append(child)
            # A tool can call a model. Traverse the tool without treating
            # its arguments, provider or result as a user turn or reply.
            if nodes[child]["operation"] in (*AGENT_OPERATIONS, *REPLY_OPERATIONS):
                branch.add(child)
                # Descendants of tools can supply model metadata but cannot
                # establish what the external user asked.
                if parent in user_spans:
                    user_spans.add(child)
    # Keep unrelated embedding providers out of the reply labels. When the
    # export has no answering branch, keep the trace's own span order.
    scope = [span_id for span_id in ranked if span_id in branch] or ranked
    attributes = [nodes[span_id]["attributes"] for span_id in scope]
    resource = next((nodes[span_id]["resource"] for span_id in scope if nodes[span_id]["resource"]), {})
    candidates = [e for e in events if e["span_id"] in user_spans and "output_index" not in e and e.get("content")]
    # Prefer a captured outer turn over a tool's internal request, even
    # when the child timestamp precedes its parent's due to clock skew.
    candidates.sort(key=lambda event: event["depth"])
    asked = [e for e in candidates if e.get("role") == "user"]
    if not asked:
        asked = [e for e in candidates if e.get("legacy_prompt")]
    prompt = asked[0]["content"] if asked else None
    if len(answer_roots) == 1 and answered[0]["operation"] in REPLY_OPERATIONS:
        # A chat completion answers its latest user turn. Never borrow a
        # prompt from a subcall. Agent records retain their initiating turn.
        direct = [e for e in candidates if e["span_id"] == answered[0]["span_id"]]
        turns = [e for e in direct if e.get("role") == "user"] or [e for e in direct if e.get("legacy_prompt")]
        prompt = turns[-1]["content"] if turns else None
    elif len(answer_roots) == 1 and asked and asked[0]["span_id"] not in answer_roots:
        # With no outer request, distinct child prompts cannot establish
        # which request the agent answered. Keep them all in the timeline.
        if len({event["content"] for event in asked}) > 1:
            prompt = None
    elif len(answer_roots) > 1:
        prompt = None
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
        "input": prompt,
        "output": answer,
        "events": events,
        "usage": _totals(events),
        "metadata": {key: value for key, value in metadata.items() if value is not None},
    }


def convert_otel_spans(payload: Any) -> list[TraceRecord]:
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
    records = []
    for trace_id, entries in traces.items():
        record = _record(trace_id, entries)
        if record:
            # Nested JSON attributes may decode to invalid Unicode even when
            # the outer file was valid UTF-8. Reject before exporting any rows.
            try:
                json.dumps(record, ensure_ascii=False).encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError("Invalid Unicode in captured trace evidence") from exc
            records.append(record)
    return records


def summarize_import(records: list[TraceRecord]) -> dict[str, int]:
    """Count what was converted, including the model calls that reported no usage."""
    events = [event for record in records for event in record["events"]]
    return {
        "traces": len(records),
        "events": len(events),
        "model_calls": sum("usage" in event for event in events),
        "tool_calls": sum(event["type"] == "tool_call" for event in events),
        "calls_without_usage": sum("usage" in event and event["usage"] is None for event in events),
    }
