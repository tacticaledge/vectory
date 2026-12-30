"""Reference-based tool-call trajectory metrics for agent traces.

Pathology detection asks whether a trajectory looked healthy on its own. These
metrics ask a different question: how close did the observed tool-call sequence come
to a reference sequence the task author considers correct?

Every metric is deterministic and offline. Calls are compared as a canonical
`(tool, arguments)` pair: the tool name is case-folded and the arguments are
serialized as key-sorted JSON, so key order and whitespace never change a result. A
per-tool ignore list drops volatile argument fields such as timestamps before the
comparison.

Empty-denominator convention, so empty trajectories return values instead of raising:

- No reference calls: both recall metrics are `1.0`, because nothing was required and
  nothing is missing. `exact_match` is true only when no calls were observed either.
- No observed calls: `precision` is `1.0`, because no unrequested call was made.
- `redundant_call_rate` is `0.0` for a run with no tool calls, since no call can
  repeat an earlier one.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from components.vectory_benchmark.schemas import (
    AgentRun,
    EventType,
    ReferenceToolCall,
    TraceEvent,
)
from components.vectory_benchmark.trace_parser import normalize_event


# Ignore-list key that applies to every tool instead of one named tool.
ANY_TOOL = "*"

# A canonical call: case-folded tool name plus key-sorted JSON arguments.
ToolCall = tuple[str, str]

TrajectorySource = AgentRun | Iterable[TraceEvent | ReferenceToolCall | dict[str, Any]]
IgnoredArgs = Mapping[str, Sequence[str]] | None


class TrajectoryMetrics(BaseModel):
    """Deterministic comparison of an observed tool-call sequence to a reference."""

    model_config = ConfigDict(extra="forbid")

    observed_calls: int = Field(ge=0)
    reference_calls: int = Field(ge=0)
    in_order_matches: int = Field(ge=0)
    any_order_matches: int = Field(ge=0)
    exact_match: bool
    in_order_recall: float = Field(ge=0.0, le=1.0)
    any_order_recall: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    redundant_calls: int = Field(ge=0)
    redundant_call_rate: float = Field(ge=0.0, le=1.0)


def _ignored_fields(tool: str, ignored_args: IgnoredArgs) -> frozenset[str]:
    if not ignored_args:
        return frozenset()
    fields: set[str] = set()
    for key, values in ignored_args.items():
        if key == ANY_TOOL or str(key).strip().casefold() == tool:
            fields.update(str(value) for value in values)
    return frozenset(fields)


def _parsed_arguments(value: Any) -> Any:
    """Decode string-encoded arguments so key order and whitespace stop mattering."""
    if value is None:
        return {}
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except ValueError:
        return text


def _without_ignored(value: Any, ignored: frozenset[str]) -> Any:
    # Volatile fields such as timestamps show up at any nesting depth, so drop the
    # configured field names wherever they appear.
    if isinstance(value, Mapping):
        return {
            str(key): _without_ignored(item, ignored)
            for key, item in value.items()
            if str(key) not in ignored
        }
    if isinstance(value, (list, tuple)):
        return [_without_ignored(item, ignored) for item in value]
    return value


def canonical_tool_call(
    name: Any,
    arguments: Any = None,
    *,
    ignored_args: IgnoredArgs = None,
) -> ToolCall:
    """Canonicalize one call into a comparable `(tool, key-sorted JSON)` pair."""

    tool = str(name or "").strip().casefold()
    ignored = _ignored_fields(tool, ignored_args)
    payload = _without_ignored(_parsed_arguments(arguments), ignored)
    return tool, json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def tool_call_trajectory(
    source: TrajectorySource,
    *,
    ignored_args: IgnoredArgs = None,
) -> list[ToolCall]:
    """Build the canonical tool-call sequence from a run, events, or reference calls."""

    items = source.events if isinstance(source, AgentRun) else list(source)
    calls: list[ToolCall] = []
    for item in items:
        if isinstance(item, ReferenceToolCall):
            calls.append(canonical_tool_call(item.name, item.input, ignored_args=ignored_args))
            continue
        event = normalize_event(item)
        if event.type != EventType.TOOL_CALL:
            continue
        calls.append(canonical_tool_call(event.name, event.input, ignored_args=ignored_args))
    return calls


def redundant_call_count(calls: Sequence[ToolCall]) -> int:
    """Calls that repeat an identical canonical call already made earlier in the run.

    One definition serves both `redundant_call_rate` here and the argument-thrash count
    in the pathology detectors, so the two reported names cannot drift apart.
    """

    return len(calls) - len(set(calls))


def _lcs_length(observed: list[ToolCall], reference: list[ToolCall]) -> int:
    """Length of the longest common subsequence, which is the in-order match count."""
    if not observed or not reference:
        return 0
    previous = [0] * (len(reference) + 1)
    for call in observed:
        current = [0]
        for index, expected in enumerate(reference):
            if call == expected:
                current.append(previous[index] + 1)
            else:
                current.append(max(current[index], previous[index + 1]))
        previous = current
    return previous[-1]


def trajectory_metrics(
    observed: TrajectorySource,
    reference: TrajectorySource = (),
    *,
    ignored_args: IgnoredArgs = None,
) -> TrajectoryMetrics:
    """Score an observed trajectory against a reference trajectory.

    `observed` may be an `AgentRun` or any event sequence; non-tool-call events are
    skipped. `reference` may be `ReferenceToolCall` entries or plain call mappings.
    Recall is measured two ways: `in_order_recall` is `LCS(observed, reference)` over
    the reference length, and `any_order_recall` uses multiset intersection, so a
    reference that repeats a call requires that call to repeat in the trace.
    """

    return metrics_from_calls(
        tool_call_trajectory(observed, ignored_args=ignored_args),
        tool_call_trajectory(reference, ignored_args=ignored_args),
    )


def metrics_from_calls(
    observed_calls: list[ToolCall],
    reference_calls: list[ToolCall],
) -> TrajectoryMetrics:
    """Score trajectories already canonicalized by :func:`tool_call_trajectory`.

    Callers that need several measurements over one trace, such as scoring a run against
    its reference while also reporting the reference-free pathologies, canonicalize the
    calls once and share them instead of rebuilding the same sequence per measurement.
    """

    in_order = _lcs_length(observed_calls, reference_calls)
    any_order = sum((Counter(observed_calls) & Counter(reference_calls)).values())
    redundant = redundant_call_count(observed_calls)

    return TrajectoryMetrics(
        observed_calls=len(observed_calls),
        reference_calls=len(reference_calls),
        in_order_matches=in_order,
        any_order_matches=any_order,
        exact_match=observed_calls == reference_calls,
        in_order_recall=round(in_order / len(reference_calls), 4) if reference_calls else 1.0,
        any_order_recall=round(any_order / len(reference_calls), 4) if reference_calls else 1.0,
        precision=round(any_order / len(observed_calls), 4) if observed_calls else 1.0,
        redundant_calls=redundant,
        redundant_call_rate=round(redundant / len(observed_calls), 4) if observed_calls else 0.0,
    )
