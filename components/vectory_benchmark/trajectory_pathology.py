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

# Observations are compared over a bounded window of characters, which bounds the
# edit-distance work on traces that return large payloads. The window covers the part
# where the two payloads actually differ, so a long shared header or footer cannot hide
# what the tool returned between them.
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
    changed instead of spending the window budget on a repeated banner.
    """

    prefix = _shared_prefix(first, second)
    suffix = _shared_suffix(first, second, limit=min(len(first), len(second)) - prefix)
    return first[prefix : len(first) - suffix], second[prefix : len(second) - suffix]


def _compare_window(text: str) -> str:
    """Bounded slice of a differing core: a short one whole, a long one head and tail."""

    if len(text) <= OBSERVATION_COMPARE_CHARS:
        return text
    half = OBSERVATION_COMPARE_CHARS // 2
    return text[:half] + text[-half:]


def _sampled_core_distance(core_first: str, core_second: str) -> float:
    """Edit distance between two differing cores too long to compare whole.

    Both ends of the cores are measured, each within the window budget. When the
    unmeasured middles are byte-identical the measured ends already hold every edit
    there is, so their distance is the answer: payloads that differ only where they were
    sampled are not reported as more distant than they are. Otherwise the edit rate over
    the sampled window is projected across the rest of the core, floored at the
    difference in core lengths, since an edit distance is never smaller than that
    difference and a payload that grew by thousands of characters must not read as
    unchanged on the strength of two matching ends.
    """

    half = OBSERVATION_COMPARE_CHARS // 2
    if core_first[half:-half] == core_second[half:-half]:
        return float(
            levenshtein_distance(core_first[:half], core_second[:half])
            + levenshtein_distance(core_first[-half:], core_second[-half:])
        )
    left, right = _compare_window(core_first), _compare_window(core_second)
    projected = levenshtein_distance(left, right) * max(len(core_first), len(core_second))
    projected /= max(len(left), len(right))
    return max(projected, float(abs(len(core_first) - len(core_second))))


def observation_similarity(first: str, second: str) -> float:
    """Normalized Levenshtein similarity of two observations, `1.0` when identical.

    Only the region where the payloads differ is measured, which leaves the edit distance
    the same as one over the whole payloads while bounding the work: a shared header or
    footer is skipped by comparing whole slices rather than characters, and so cannot
    hide a change between them. A differing region longer than `OBSERVATION_COMPARE_CHARS`
    is sampled at both ends instead, as :func:`_sampled_core_distance` describes, so
    neither a change that fell outside the sample nor a payload that grew can read as
    unchanged. The result is normalized by the full payload length either way, so a single
    edit in a long result still reads as no progress.

    Without python-Levenshtein only byte-identical observations are comparable, so
    everything else is reported as fully distinct rather than guessed at.
    """

    if first == second:
        return 1.0
    if levenshtein_distance is None:
        return 0.0
    core_first, core_second = _differing_cores(first, second)
    if max(len(core_first), len(core_second)) <= OBSERVATION_COMPARE_CHARS:
        distance: float = levenshtein_distance(core_first, core_second)
    else:
        distance = _sampled_core_distance(core_first, core_second)
    longest = max(len(first), len(second))
    # Divided once rather than subtracted from one, so a pair sitting exactly on a
    # threshold, such as seven edits over ten characters against `0.3`, is not pushed
    # past it by the rounding error of the subtraction.
    return (longest - distance) / longest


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
    period, repetitions, start = dominant_cycle(names)
    oscillations = count_oscillations(calls)
    observations = observation_trail(events)
    stalled_steps, score = stall_score(observations, similarity=limits.stall_similarity)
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
        stall_score=round(score, 4),
        thrash_pairs=thrash_pairs,
        thrash_rate=round(thrash_rate, 4),
        looping=repetitions > limits.max_cycle_repetitions,
        oscillating=oscillations > limits.max_oscillations,
        stalled=score > limits.max_stall_score,
        thrashing=thrash_rate > limits.max_thrash_rate,
    )
