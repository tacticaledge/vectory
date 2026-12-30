"""Reference-free loop, oscillation, and stall detection over tool-call trajectories.

Reference-based trajectory metrics ask how close a run came to an expected tool-call
sequence. These detectors need no reference at all: they ask whether the run got stuck,
which is visible from the trace alone.

Four pathologies are counted, every one of them deterministic and offline:

- **Cycle**: the block length `p` whose tool-name sequence repeats back to back the most
  times, together with that repeat count and where the repetition starts. Two consecutive
  repeats is the structural definition of a cycle, so `[a, b, a, b, a, b]` reports period
  `2` with `3` repetitions, while a sequence with no back-to-back repeat reports no cycle.
  The reported cycle is the one the verdict reacts to, so a short repeat cannot hide a
  longer block that spun more times, and ties go to the shortest block. Blocks longer
  than `MAX_CYCLE_PERIOD` are out of scope, which keeps the scan linear in trace length.
- **Oscillation**: A-B-A-B windows over canonical `(tool, arguments)` signatures, where
  `A` and `B` differ. Overlapping windows are counted separately, so a long ping-pong
  between two calls scores higher than a single flip-flop.
- **No-progress stall**: the fraction of consecutive observations that are byte-identical
  or whose normalized Levenshtein similarity exceeds `stall_similarity`.
- **Argument thrash**: calls that repeat an identical earlier `(tool, arguments)` pair,
  divided by the total number of calls. This is the duplicate count the reference-based
  metrics report as `redundant_call_rate`, taken from the same shared count and given a
  verdict here, so the two reported names cannot drift apart.

A stall verdict can be unknown if comparisons exceed the work budget. A verdict flips when its count or rate goes
strictly past the configured threshold, so a trace sitting exactly on a threshold is not
flagged. Verdicts compare the exact fraction while the reported rates are rounded for
presentation, so rounding can never decide a verdict. The defaults live on
:class:`PathologyThresholds`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from components.vectory_benchmark.schemas import (
    AgentRun,
    EventType,
    ReferenceToolCall,
    TraceEvent,
)
from components.vectory_benchmark.trace_parser import normalize_event
from components.vectory_benchmark.trajectory import (
    IgnoredArgs,
    ToolCall,
    TrajectorySource,
    redundant_call_count,
    tool_call_trajectory,
)

try:
    # The same optional dependency the rule-based Levenshtein evaluator uses.
    from Levenshtein import distance as levenshtein_distance
except ImportError:  # pragma: no cover - exercised only without python-Levenshtein
    levenshtein_distance = None


# A cycle needs at least this many back-to-back repeats of a block to exist at all.
MIN_CYCLE_REPETITIONS = 2

# Longest block the cycle scan considers, which bounds the scan to a multiple of the
# trace length instead of growing with the square of it on very long traces.
MAX_CYCLE_PERIOD = 50

# Work budget for comparing one pair of observations, in edit-matrix cells: the length of
# the longer differing region times the number of edits the comparison will consider. The
# distance check is cutoff-aware, so this bounds the work on traces that return large
# payloads while keeping every reported distance exact. A pair too far apart to measure
# within the budget is reported as indeterminate rather than estimated from a sample.
OBSERVATION_COMPARE_CELLS = 64_000_000

PATHOLOGY_CODES = ("tool_loop", "tool_oscillation", "no_progress_stall", "argument_thrash")


class PathologyThresholds(BaseModel):
    """Thresholds for the trajectory pathology verdicts, with their documented defaults."""

    model_config = ConfigDict(extra="forbid")

    # A block may repeat back to back twice before the trace counts as looping.
    max_cycle_repetitions: int = Field(default=MIN_CYCLE_REPETITIONS, ge=1)
    # One A-B-A-B window is tolerated; a longer ping-pong is not.
    max_oscillations: int = Field(default=1, ge=0)
    # Consecutive observations above this similarity carried no new information.
    stall_similarity: float = Field(default=0.95, ge=0.0, le=1.0)
    # Up to half of the consecutive observation pairs may stall.
    max_stall_score: float = Field(default=0.5, ge=0.0, le=1.0)
    # Up to a quarter of the calls may repeat an identical earlier call.
    max_thrash_rate: float = Field(default=0.25, ge=0.0, le=1.0)


class TrajectoryPathologyReport(BaseModel):
    """Per-pathology counts and verdicts for one trace."""

    model_config = ConfigDict(extra="forbid")

    total_calls: int = Field(ge=0)
    cycle_period: int | None = Field(default=None, ge=1)
    cycle_repetitions: int = Field(ge=0)
    cycle_start: int | None = Field(default=None, ge=0)
    oscillations: int = Field(ge=0)
    observations: int = Field(ge=0)
    stalled_steps: int = Field(ge=0)
    stall_unknown_pairs: int = Field(ge=0)
    stall_score: float | None = Field(ge=0.0, le=1.0)
    thrash_pairs: int = Field(ge=0)
    thrash_rate: float = Field(ge=0.0, le=1.0)
    looping: bool
    oscillating: bool
    stalled: bool | None
    thrashing: bool

    @property
    def codes(self) -> list[str]:
        """Codes of the pathologies this trace triggered, in a stable order."""
        flagged = (self.looping, self.oscillating, self.stalled, self.thrashing)
        return [code for code, triggered in zip(PATHOLOGY_CODES, flagged) if triggered]


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except TypeError:
        # Keys that cannot be sorted against each other, such as a payload mixing string
        # and integer keys, still have to produce an observation rather than abort scoring.
        return str(value)


def _observation_text(event: TraceEvent) -> str | None:
    """Text of one observation, or `None` when the event carried no result at all.

    An explicitly empty result is an observation: a tool that keeps returning nothing is
    exactly the no-progress case the stall score is meant to catch, and an empty `output`
    records that. An event carrying no payload at all is a different thing, an
    observation nobody recorded, so it is skipped instead of counting as one more empty
    result: a call event without any output is the agent's request rather than what came
    back, and a result event with no payload says nothing about whether the run made
    progress. An empty `content` is read as no text payload rather than as an empty
    result, because `content` defaults to the empty string and so an absent text field
    cannot be told from an empty one once an event has been through an ordinary
    `model_dump()`; a diagnostic must not depend on how a trace was serialized.
    """
    if event.output is not None:
        return _stringify(event.output)
    if event.type == EventType.TOOL_CALL:
        # Exporters that attach the result to the call instead of emitting a result event.
        return None
    return event.content or None


def observation_trail(source: TrajectorySource) -> list[str]:
    """Collect observation text in order from tool results, errors, and call outputs."""

    items = source.events if isinstance(source, AgentRun) else list(source)
    texts: list[str] = []
    for item in items:
        if isinstance(item, ReferenceToolCall):
            continue
        event = normalize_event(item)
        if event.type not in {EventType.TOOL_RESULT, EventType.TOOL_CALL, EventType.ERROR}:
            continue
        text = _observation_text(event)
        if text is not None:
            texts.append(text)
    return texts


def _shared_prefix(first: str, second: str) -> int:
    """Length of the prefix both payloads share, found by halving rather than scanning."""

    low, high = 0, min(len(first), len(second))
    while low < high:
        middle = (low + high + 1) // 2
        if first[:middle] == second[:middle]:
            low = middle
        else:
            high = middle - 1
    return low


def _shared_suffix(first: str, second: str, *, limit: int) -> int:
    """Length of the suffix both payloads share, never more than `limit`.

    The limit keeps the suffix from reaching back over characters the shared prefix
    already covered, which would count one region of a payload twice.
    """

    low, high = 0, limit
    while low < high:
        middle = (low + high + 1) // 2
        if first[len(first) - middle :] == second[len(second) - middle :]:
            low = middle
        else:
            high = middle - 1
    return low


def _differing_cores(first: str, second: str) -> tuple[str, str]:
    """The parts of two payloads that differ, with their shared ends stripped off.

    Dropping a shared prefix and a shared suffix leaves the edit distance between the two
    payloads unchanged, so this narrows the comparison to the region that actually
    changed instead of spending the work budget on a repeated banner.
    """

    prefix = _shared_prefix(first, second)
    suffix = _shared_suffix(first, second, limit=min(len(first), len(second)) - prefix)
    return first[prefix : len(first) - suffix], second[prefix : len(second) - suffix]


def _similarity_bounds(first: str, second: str) -> tuple[float, float]:
    """Bound similarity without treating the cutoff sentinel as an exact distance."""
    if first == second:
        return 1.0, 1.0
    left, right = _differing_cores(first, second)
    longest = max(len(first), len(second))
    # Replacing the entire differing region always suffices. A length change
    # requires at least that many edits, and distinct strings need at least one.
    most = max(len(left), len(right))
    least = max(1, abs(len(left) - len(right)))
    cutoff = min(most, OBSERVATION_COMPARE_CELLS // most)
    if least < most and least <= cutoff and levenshtein_distance is not None:
        distance = levenshtein_distance(left, right, score_cutoff=cutoff)
        if distance <= cutoff:
            least = most = distance
        else:
            least = cutoff + 1
    # Divide once to preserve strict comparisons at decimal thresholds.
    return (longest - most) / longest, (longest - least) / longest


def observation_similarity(first: str, second: str) -> float | None:
    """Return exact normalized Levenshtein similarity, or None if unresolved."""
    low, high = _similarity_bounds(first, second)
    return low if low == high else None


def dominant_cycle(names: Sequence[str]) -> tuple[int | None, int, int | None]:
    """Return `(period, repetitions, start)` of the block that repeated the most times.

    The block with the most back-to-back repeats wins, since that is the one the looping
    verdict reacts to; ties go to the shortest block and then to the earliest start, so a
    short repeat never hides a longer block that spun more times. A sequence with no
    back-to-back repeat returns `(None, 0, None)`, as does a repeat whose block is longer
    than `MAX_CYCLE_PERIOD`.
    """

    total = len(names)
    best: tuple[int, int, int] | None = None
    longest_period = min(total // MIN_CYCLE_REPETITIONS, MAX_CYCLE_PERIOD)
    for period in range(1, longest_period + 1):
        # A run of `length` positions that each equal the position `period` earlier spans
        # a window of `length + period` names with that period, holding that many whole
        # blocks. Scanning runs keeps this linear in the sequence for every period.
        run = 0
        for index in range(period, total):
            if names[index] != names[index - period]:
                run = 0
                continue
            run += 1
            repeats = (run + period) // period
            if repeats >= MIN_CYCLE_REPETITIONS and (best is None or repeats > best[0]):
                best = (repeats, period, index - run - period + 1)
    if best is None:
        return None, 0, None
    repeats, period, start = best
    return period, repeats, start


def count_oscillations(signatures: Sequence[ToolCall]) -> int:
    """Count A-B-A-B windows over canonical call signatures, where A and B differ."""

    return sum(
        1
        for index in range(len(signatures) - 3)
        if signatures[index] != signatures[index + 1]
        and signatures[index] == signatures[index + 2]
        and signatures[index + 1] == signatures[index + 3]
    )


def _stall_counts(observations: Sequence[str], *, similarity: float) -> tuple[int, int]:
    """Count confirmed stalls and comparisons that could go either way."""
    stalled = unknown = 0
    for index in range(1, len(observations)):
        first, second = observations[index - 1], observations[index]
        low, high = _similarity_bounds(first, second)
        if first == second or low > similarity:
            stalled += 1
        elif high > similarity:
            unknown += 1
    return stalled, unknown


def detect_trajectory_pathologies(
    source: TrajectorySource,
    *,
    thresholds: PathologyThresholds | None = None,
    ignored_args: IgnoredArgs = None,
) -> TrajectoryPathologyReport:
    """Detect loops, oscillation, stalls, and thrash in one trace.

    `source` may be an `AgentRun` or any event sequence; non-tool events are skipped by
    the call-based counts, and observations feed the stall score. A one-shot iterable is
    materialized first, since the calls and the observations are two passes over the same
    events. `ignored_args` drops volatile argument fields before calls are compared,
    exactly as it does for the reference-based trajectory metrics.
    """

    events = source if isinstance(source, AgentRun) else list(source)
    return pathologies_from_calls(
        tool_call_trajectory(events, ignored_args=ignored_args),
        observation_trail(events),
        thresholds=thresholds,
    )


def pathologies_from_calls(
    calls: Sequence[ToolCall],
    observations: Sequence[str],
    *,
    thresholds: PathologyThresholds | None = None,
) -> TrajectoryPathologyReport:
    """Detect pathologies from a canonical call sequence and its observation trail.

    Callers that already built both, such as scoring a run that also reports the
    reference-based trajectory metrics, share them here instead of canonicalizing the
    same calls a second time.
    """

    limits = thresholds or PathologyThresholds()
    names = [tool for tool, _ in calls]
    period, repetitions, start = dominant_cycle(names)
    oscillations = count_oscillations(calls)
    stalled_steps, unknown = _stall_counts(observations, similarity=limits.stall_similarity)
    pairs = len(observations) - 1
    low = stalled_steps / pairs if pairs > 0 else 0.0
    high = (stalled_steps + unknown) / pairs if pairs > 0 else 0.0
    stalled = None
    if low > limits.max_stall_score:
        stalled = True
    elif high <= limits.max_stall_score:
        stalled = False
    # The same canonical duplicate count the reference-based metrics report as
    # `redundant_call_rate`, read here as a pathology with a verdict attached.
    thrash_pairs = redundant_call_count(calls)
    thrash_rate = thrash_pairs / len(calls) if calls else 0.0

    # Rates are reported rounded and compared exact, so presentation precision cannot
    # decide a verdict that sits just past its threshold.
    return TrajectoryPathologyReport(
        total_calls=len(calls),
        cycle_period=period,
        cycle_repetitions=repetitions,
        cycle_start=start,
        oscillations=oscillations,
        observations=len(observations),
        stalled_steps=stalled_steps,
        stall_unknown_pairs=unknown,
        stall_score=None if unknown else round(low, 4),
        thrash_pairs=thrash_pairs,
        thrash_rate=round(thrash_rate, 4),
        looping=repetitions > limits.max_cycle_repetitions,
        oscillating=oscillations > limits.max_oscillations,
        stalled=stalled,
        thrashing=thrash_rate > limits.max_thrash_rate,
    )
