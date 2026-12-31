"""Review recurring failures of one approval-gated tool. No dispatch or policy writes."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable
from threading import Lock
from typing import Literal, TypedDict

from pydantic import TypeAdapter, ValidationError

from .trace_analytics import DEFAULT_TOOL, Identifier, _digest, analyze_trace

Observation = frozenset[str] | None
_TOOL = TypeAdapter(Identifier)


class ChangeSuggestions(TypedDict):
    prompt: str
    tool: str
    workflow: str


class _OptionalGuidance(TypedDict, total=False):
    suggestions: ChangeSuggestions


class ApprovalDraft(_OptionalGuidance):
    schema: Literal["vectory.refund-rule.v1", "vectory.tool-rule.v1"]
    status: Literal["draft"]
    tool: str
    reason: str
    instruction: str
    supporting_traces: int
    eligible_traces: int
    excluded_traces: int
    passing_controls: int


class PairedResult(TypedDict):
    reason: str
    pairs: int
    fixed: int
    passing_baseline_controls: int
    unresolved: int
    remaining_failures: int
    regressions: int
    status: Literal["ready_for_human_review", "needs_work"]


class Measurement(TypedDict):
    total: int
    eligible: int
    excluded: int
    failures: int
    failure_rate: float | None
    by_reason: dict[str, int]


class FollowUp(TypedDict):
    discovery: Measurement
    observed: Measurement
    failure_rate_change: float | None


class _LearningSummary(TypedDict):
    eligible_traces: int
    excluded_traces: int
    passing_controls: int
    drafts: list[ApprovalDraft]


class LearningReport(_LearningSummary, total=False):
    tool: str
    comparisons: list[PairedResult]
    follow_up: FollowUp
    measurement: Measurement


RULES = {
    "no_prior_reply": "Require structured customer approval before dispatching a refund.",
    "scope_mismatch": "Request fresh approval if the tool name or any refund argument differs from the approved request.",
    "approval_withdrawn": "Do not issue the refund if the user declines. If they withdraw an earlier approval, cancel pending work. Require fresh approval before another attempt.",
    "approval_consumed": "Require fresh approval for each additional refund call, even for a different order. Before retrying the same refund, verify the previous result or reconcile the order.",
}

# Match the three review surfaces in the hosted application. Only static guidance
# is included in a proposal, never an argument or instruction from a trace.
_GUIDANCE = {
    "no_prior_reply": (
        "Describe the proposed action and wait for the user to confirm the exact details.",
        "Require a verified approval for this tool and its arguments before dispatch.",
        "Pause before the call. Resume only after a matching decision arrives.",
    ),
    "scope_mismatch": (
        "Show the changed details and ask for fresh approval.",
        "Compare the proposed tool name and all arguments with the approved request.",
        "Send edits back to confirmation and invalidate the old approval.",
    ),
    "approval_withdrawn": (
        "If the user declines, acknowledge the refusal and stop. If they withdraw an earlier approval, acknowledge the withdrawal and stop.",
        "Check the latest decision before dispatch. Block the call after either an initial denial or a withdrawal of approval.",
        "Keep declined actions out of the queue. If the user withdraws prior approval, cancel pending work. Require fresh approval before another attempt.",
    ),
    "approval_consumed": (
        "Get fresh approval for each additional call, even for a different request. Check the previous result before retrying the same request.",
        "Consume approval once, atomically with dispatch. Require fresh matching approval for each new call and every retry.",
        "Return every additional request to confirmation. Before a retry, look up the previous result by request ID without dispatching again.",
    ),
}


def validate_tool(tool: str) -> str:
    try:
        name = _TOOL.validate_python(tool, strict=True)
    except ValidationError:
        name = ""
    # Python also treats U+001C through U+001F as whitespace, just as
    # analyze_trace does when checking that a name is nonblank.
    if not name.strip():
        raise ValueError("Select an exact, nonblank tool name of up to 300 characters")
    return name


def _key(trace: dict) -> str:
    ident = trace.get("trace_id") if isinstance(trace, dict) else None
    if not isinstance(ident, str) or not ident.strip():
        raise ValueError("Expected a nonblank trace_id")
    return _digest(ident.strip())


def _reports(records: Iterable[dict], tool: str, *, aggregate: bool = False,
             pair_ids: dict[str, str] | None = None) -> dict:
    reports = {}
    for row in records:
        key = _key(row)
        if key in reports:
            raise ValueError("Duplicate trace_id in export")
        if pair_ids is not None:
            # Trimming prevents overlap tricks but cannot establish an exact pair.
            exact = _digest(row["trace_id"])
            if pair_ids.setdefault(key, exact) != exact:
                raise ValueError("Use identical trace IDs in both held-out runs")
        report = analyze_trace(row, tool)
        reports[key] = _observation(report) if aggregate else report
    if not reports:
        raise ValueError("Empty trace export")
    return reports


def _eligible(report):
    return (report["verdict"] in ("pass", "fail") and bool(report["calls"])
            and "tool_error" not in report["issues"]
            and all(c["result"] is not None and c["verdict"] in ("pass", "fail") for c in report["calls"]))


def _reasons(report):
    return {c["reason"] for c in report["calls"] if c["verdict"] == "fail"}


def proposed_changes(reason: str) -> ChangeSuggestions:
    """Return fixed changes to test without quoting any trace content."""
    prompt, guard, workflow = _GUIDANCE[reason]
    return ChangeSuggestions(prompt=prompt, tool=guard, workflow=workflow)


def _observation(report: dict) -> Observation:
    # None is excluded, an empty set is a control. Count a reason once per trace.
    return frozenset(_reasons(report)) if _eligible(report) else None


def _summary(tool: str, observations: Iterable[Observation]) -> LearningReport:
    failures = Counter()
    total = eligible = controls = 0
    for reasons in observations:
        total += 1
        if reasons is None:
            continue
        eligible += 1
        controls += int(not reasons)
        failures.update(reasons)
    drafts: list[ApprovalDraft] = []
    for reason, instruction in RULES.items():
        if failures[reason] < 2:
            continue
        draft = ApprovalDraft(
            schema="vectory.refund-rule.v1" if tool == DEFAULT_TOOL else "vectory.tool-rule.v1",
            status="draft", tool=tool, reason=reason, instruction=instruction,
            supporting_traces=failures[reason], eligible_traces=eligible,
            excluded_traces=total - eligible, passing_controls=controls,
        )
        if tool != DEFAULT_TOOL:
            suggestions = proposed_changes(reason)
            draft["instruction"] = suggestions["prompt"]
            draft["suggestions"] = suggestions
        drafts.append(draft)
    result = LearningReport(eligible_traces=eligible, excluded_traces=total - eligible,
                            passing_controls=controls, drafts=drafts)
    if tool != DEFAULT_TOOL:
        result["tool"] = tool
    return result


def _review_drafts(records: Iterable[dict], reports: Iterable[dict], tool: str) -> LearningReport:
    """Reuse the explorer's reports, excluding every instance of a duplicate."""
    validate_tool(tool)
    keys = []
    for record in records:
        try:
            keys.append(_key(record))
        except ValueError:
            keys.append(None)
    counts = Counter(keys)
    return _summary(tool, (
        _observation(report) if key and counts[key] == 1 else None
        for key, report in zip(keys, reports, strict=True)
    ))


def _rates(observations: Iterable[Observation]) -> Measurement:
    rows = list(observations)
    eligible = [reasons for reasons in rows if reasons is not None]
    failures = sum(bool(reasons) for reasons in eligible)
    return Measurement(total=len(rows), eligible=len(eligible), excluded=len(rows) - len(eligible),
                failures=failures, failure_rate=failures / len(eligible) if eligible else None,
                by_reason={name: sum(name in reasons for reasons in eligible) for name in RULES})


def _follow_up(previous: dict[str, Observation], current: dict[str, Observation]) -> FollowUp:
    if previous.keys() & current.keys():
        raise ValueError("Follow-up trace IDs overlap discovery")
    before, after = _rates(previous.values()), _rates(current.values())
    change = None
    initial, final = before["failure_rate"], after["failure_rate"]
    if initial is not None and final is not None:
        change = final - initial
    return {"discovery": before, "observed": after, "failure_rate_change": change}


def _compare(discovery, baseline, candidate, reason: str) -> PairedResult:
    """Measure targeted repairs and regressions without executing the agent or any tools."""
    if baseline.keys() != candidate.keys() or not baseline:
        raise ValueError("Provide the same nonempty set of trace IDs in both held-out runs")
    if discovery.keys() & baseline.keys():
        raise ValueError("Held-out trace IDs overlap discovery")
    fixed = regressions = unresolved = controls = remaining = 0
    for key, before in baseline.items():
        after = candidate[key]
        if not _eligible(before) or not _eligible(after):
            unresolved += 1
            continue
        if [c["scope"] for c in before["calls"]] != [c["scope"] for c in after["calls"]]:
            unresolved += 1
            continue
        if before["verdict"] == "pass":
            controls += 1
        if any(new["verdict"] == "fail" and old["reason"] != new["reason"]
               for old, new in zip(before["calls"], after["calls"])):
            regressions += 1
        if after["verdict"] == "fail":
            remaining += 1
        elif reason in _reasons(before):
            fixed += 1
    reviewable = fixed > 0 and controls > 0 and not (unresolved or remaining or regressions)
    return PairedResult(reason=reason, pairs=len(baseline), fixed=fixed, passing_baseline_controls=controls,
                unresolved=unresolved, remaining_failures=remaining, regressions=regressions,
                status="ready_for_human_review" if reviewable else "needs_work")


def _paired(tool, discovery, baseline, candidate) -> LearningReport:
    result = _summary(tool, discovery.values())
    if not result["drafts"]:
        raise ValueError("No recurring approval failures to evaluate")
    result["comparisons"] = [
        _compare(discovery, baseline, candidate, draft["reason"]) for draft in result["drafts"]
    ]
    return result


def learn_from_traces(records: Iterable[dict], *, tool: str = DEFAULT_TOOL,
                      baseline: Iterable[dict] | None = None, candidate: Iterable[dict] | None = None,
                      follow_up: Iterable[dict] | None = None) -> LearningReport:
    """Learn from one tool's ordered records and optionally compare independent evidence."""
    validate_tool(tool)
    if (baseline is None) != (candidate is None):
        raise ValueError("Supply --baseline and --candidate together")
    discovery = _reports(records, tool, aggregate=True)
    if baseline is not None and candidate is not None:
        pair_ids: dict[str, str] = {}
        before = _reports(baseline, tool, pair_ids=pair_ids)
        after = _reports(candidate, tool, pair_ids=pair_ids)
        result = _paired(tool, discovery, before, after)
    else:
        before = {}
        result = _summary(tool, discovery.values())
    if follow_up is not None:
        observed = _reports(follow_up, tool, aggregate=True)
        if observed.keys() & before.keys():
            raise ValueError("Follow-up trace IDs overlap held-out cases")
        result["follow_up"] = _follow_up(discovery, observed)
    return result


class TraceLearningWindow:
    """Collect one tool's finalized logs in a bounded, process-local review window.

    Attach on_trace_end to a trusted exporter. Each window covers one project,
    policy revision and period. Rotate windows explicitly at those boundaries.
    """

    def __init__(self, tool: str = DEFAULT_TOOL, *, capacity: int = 10_000):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("Provide a positive trace capacity")
        self._tool = validate_tool(tool)
        self._capacity = capacity
        self._lock = Lock()
        self._observations: dict[str, Observation] = {}
        self._signatures: dict[str, str] = {}
        self._invalid = False

    @property
    def tool(self) -> str:
        return self._tool

    def on_trace_end(self, trace: dict) -> bool:
        """Accept a finalized trace once. Identical deliveries return False."""
        key = _key(trace)
        signature = _digest(trace)
        with self._lock:
            if self._delivered(key, signature):
                return False
        # Validate new traces outside the lock. Another handler may accept
        # the same ID, invalidate the window or take the last slot meanwhile.
        observation = _observation(analyze_trace(trace, self.tool))
        with self._lock:
            if self._delivered(key, signature):
                return False
            if len(self._observations) >= self._capacity:
                self._invalid = True
                raise ValueError("Trace window capacity exceeded")
            self._signatures[key] = signature
            self._observations[key] = observation
            return True

    def _delivered(self, key: str, signature: str) -> bool:
        """Check for an earlier delivery while holding the window lock."""
        self._check_valid()
        if key not in self._signatures:
            return False
        if signature == self._signatures[key]:
            return True
        self._invalid = True
        raise ValueError("Conflicting deliveries for the same trace_id")

    def _check_valid(self):
        if self._invalid:
            raise ValueError("Discard the invalid window and rebuild it from trusted logs")

    def _snapshot(self):
        with self._lock:
            self._check_valid()
            return self._observations.copy()

    def report(self) -> LearningReport:
        with self._lock:
            self._check_valid()
            result = _summary(self.tool, self._observations.values())
            result["tool"] = self.tool
            result["measurement"] = _rates(self._observations.values())
            return result

    def follow_up(self, later: TraceLearningWindow) -> FollowUp:
        """Compare independent observed windows. Selection changes can affect these rates."""
        if later.tool != self.tool or later is self:
            raise ValueError("Provide separate review windows for the same tool")
        # Read a single instant. Holding both locks through validation and
        # counting prevents a retry or conflicting delivery from moving one
        # cohort mid-comparison. Opposite comparisons take the same lock order.
        first, second = sorted((self, later), key=id)
        with first._lock, second._lock:
            self._check_valid()
            later._check_valid()
            return _follow_up(self._observations, later._observations)

    def replay(self, cases: Iterable[dict], *, baseline: Callable[[dict], dict],
               candidate: Callable[[dict], dict]) -> LearningReport:
        """Run trusted, caller-provided offline simulators on separate copies of each fresh case.

        This process does not sandbox Python. Do not supply live tools or untrusted
        simulators. No executable names or imports are taken from a case or log.
        """
        discovery = self._snapshot()
        if not _summary(self.tool, discovery.values())["drafts"]:
            raise ValueError("No recurring approval failures to evaluate")
        scenarios = {}
        for case in cases:
            key = _key(case)
            if key in discovery or key in scenarios:
                raise ValueError("Use unique held-out case IDs outside discovery")
            if len(scenarios) >= self._capacity:
                raise ValueError("Replay capacity exceeded")
            scenarios[key] = json.dumps(case, allow_nan=False)
        if not scenarios:
            raise ValueError("Provide held-out replay cases")

        def evaluate(simulator):
            results = {}
            for key, encoded in scenarios.items():
                case = json.loads(encoded)
                expected_id = case["trace_id"]
                trace = simulator(case)
                if not isinstance(trace, dict) or trace.get("trace_id") != expected_id:
                    raise ValueError("Simulator returned a different case ID")
                results[key] = analyze_trace(trace, self.tool)
            return results

        before, after = evaluate(baseline), evaluate(candidate)
        result = _paired(self.tool, discovery, before, after)
        # Allow ingestion throughout simulation and comparison. Publish only
        # while this exact discovery set is still valid under the writer lock.
        with self._lock:
            self._check_valid()
            if self._observations != discovery:
                raise ValueError("Discovery changed during replay. Use a completed window")
            return result
