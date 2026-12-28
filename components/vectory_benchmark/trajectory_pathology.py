"""Reference-free loop, oscillation, and stall detection over tool-call trajectories.

Reference-based trajectory metrics ask how close a run came to an expected tool-call
sequence. These detectors need no reference at all: they ask whether the run got stuck,
which is visible from the trace alone.

Four pathologies are counted, every one of them deterministic and offline:

- **Cycle**: the smallest block length `p` whose tool-name sequence repeats back to back
  at least twice, together with how many times that block repeated. Two consecutive
  repeats is the structural definition of a cycle, so `[a, b, a, b, a, b]` reports period
  `2` with `3` repetitions, while a sequence with no back-to-back repeat reports no cycle.
  The smallest cycle is the reported one, but the verdict counts the repeats of every
  block, so a short repeat cannot hide a longer block that spun more times.
- **Oscillation**: A-B-A-B windows over canonical `(tool, arguments)` signatures, where
  `A` and `B` differ. Overlapping windows are counted separately, so a long ping-pong
  between two calls scores higher than a single flip-flop.
- **No-progress stall**: the fraction of consecutive observations that are byte-identical
  or whose normalized Levenshtein similarity exceeds `stall_similarity`.
- **Argument thrash**: calls that repeat an identical earlier `(tool, arguments)` pair,
  divided by the total number of calls.

Each count comes with a boolean verdict. A verdict flips when its count or rate goes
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
    tool_call_trajectory,
)

try:
    # The same optional dependency the rule-based Levenshtein evaluator uses.
    from Levenshtein import distance as levenshtein_distance
except ImportError:  # pragma: no cover - exercised only without python-Levenshtein
    levenshtein_distance = None


# A cycle needs at least this many back-to-back repeats of a block to exist at all.
MIN_CYCLE_REPETITIONS = 2

# Observations are compared over their leading characters, which bounds the edit-distance
# work on traces that return large payloads.
OBSERVATION_COMPARE_CHARS = 500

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
    stall_score: float = Field(ge=0.0, le=1.0)
    thrash_pairs: int = Field(ge=0)
    thrash_rate: float = Field(ge=0.0, le=1.0)
    looping: bool
    oscillating: bool
    stalled: bool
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
    return json.dumps(value, sort_keys=True, default=str)


def _observation_text(event: TraceEvent) -> str | None:
    """Text of one observation, or `None` when the event carried no result at all.

    An explicitly empty result is an observation: a tool that keeps returning nothing is
    exactly the no-progress case the stall score is meant to catch. A call event without
    any output, by contrast, is the agent's request rather than what came back.
    """
    if event.output is not None:
        return _stringify(event.output)
    if event.type == EventType.TOOL_CALL:
        # Exporters that attach the result to the call instead of emitting a result event.
        return None
    return event.content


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


def observation_similarity(first: str, second: str) -> float:
    """Normalized Levenshtein similarity of two observations, `1.0` when identical.

    Without python-Levenshtein only byte-identical observations are comparable, so
    everything else is reported as fully distinct rather than guessed at.
    """

    if first == second:
        return 1.0
    left, right = first[:OBSERVATION_COMPARE_CHARS], second[:OBSERVATION_COMPARE_CHARS]
    if left == right:
        return 1.0
    if levenshtein_distance is None:
        return 0.0
    longest = max(len(left), len(right))
    return 1.0 - (levenshtein_distance(left, right) / longest)


def _repeats_at(names: Sequence[str], start: int, period: int) -> int:
    """How often the block at `start` repeats back to back, counting the block itself."""
    repeats = 1
    index = start + period
    while index + period <= len(names) and all(
        names[index + offset] == names[start + offset] for offset in range(period)
    ):
        repeats += 1
        index += period
    return repeats


def smallest_cycle(names: Sequence[str]) -> tuple[int | None, int, int | None]:
    """Return `(period, repetitions, start)` of the smallest exact cycle, else no cycle.

    The smallest period wins; among positions sharing that period the longest run of
    consecutive repeats is reported. A sequence with no back-to-back repeat returns
    `(None, 0, None)`.
    """

    total = len(names)
    for period in range(1, total // MIN_CYCLE_REPETITIONS + 1):
        best_start, best_repeats = None, 0
        for start in range(total - period * MIN_CYCLE_REPETITIONS + 1):
            repeats = _repeats_at(names, start, period)
            if repeats >= MIN_CYCLE_REPETITIONS and repeats > best_repeats:
                best_start, best_repeats = start, repeats
        if best_repeats:
            return period, best_repeats, best_start
    return None, 0, None


def longest_cycle_repetitions(names: Sequence[str]) -> int:
    """Most back-to-back repeats reached by any block, `0` when nothing repeats.

    `smallest_cycle` reports the shortest repeating block, which can repeat fewer times
    than a longer block in the same sequence, so the looping verdict reads this instead.
    """

    total = len(names)
    best = 0
    for period in range(1, total // MIN_CYCLE_REPETITIONS + 1):
        # A run of `length` positions that each equal the position `period` earlier spans
        # a window of `length + period` names with that period, holding that many whole
        # blocks. Scanning runs keeps this linear in the sequence for every period.
        run = longest = 0
        for index in range(period, total):
            run = run + 1 if names[index] == names[index - period] else 0
            longest = max(longest, run)
        repeats = (longest + period) // period
        if repeats >= MIN_CYCLE_REPETITIONS:
            best = max(best, repeats)
    return best


def count_oscillations(signatures: Sequence[ToolCall]) -> int:
    """Count A-B-A-B windows over canonical call signatures, where A and B differ."""

    return sum(
        1
        for index in range(len(signatures) - 3)
        if signatures[index] != signatures[index + 1]
        and signatures[index] == signatures[index + 2]
        and signatures[index + 1] == signatures[index + 3]
    )


def stall_score(observations: Sequence[str], *, similarity: float) -> tuple[int, float]:
    """Return `(stalled steps, stall score)` over consecutive observation pairs.

    The score is the exact, unrounded fraction of consecutive pairs that carried no new
    information, so a caller comparing it with a threshold is never thrown off by
    presentation rounding. A trace with fewer than two observations scores `0.0`, having
    no pair to compare.
    """

    pairs = len(observations) - 1
    if pairs < 1:
        return 0, 0.0
    stalled = sum(
        1
        for index in range(pairs)
        if observations[index] == observations[index + 1]
        or observation_similarity(observations[index], observations[index + 1]) > similarity
    )
    return stalled, stalled / pairs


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

    limits = thresholds or PathologyThresholds()
    events = source if isinstance(source, AgentRun) else list(source)
    calls = tool_call_trajectory(events, ignored_args=ignored_args)
    names = [tool for tool, _ in calls]
    period, repetitions, start = smallest_cycle(names)
    oscillations = count_oscillations(calls)
    observations = observation_trail(events)
    stalled_steps, score = stall_score(observations, similarity=limits.stall_similarity)
    thrash_pairs = len(calls) - len(set(calls))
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
        stall_score=round(score, 4),
        thrash_pairs=thrash_pairs,
        thrash_rate=round(thrash_rate, 4),
        looping=longest_cycle_repetitions(names) > limits.max_cycle_repetitions,
        oscillating=oscillations > limits.max_oscillations,
        stalled=score > limits.max_stall_score,
        thrashing=thrash_rate > limits.max_thrash_rate,
    )
