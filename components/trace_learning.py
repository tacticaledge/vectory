"""Review recurring failures of one approval-gated tool. No dispatch or policy writes."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from threading import Lock

from .trace_analytics import DEFAULT_TOOL, _digest, analyze_trace

RULES = {
    "no_prior_reply": "Require structured customer approval before dispatching a refund.",
    "scope_mismatch": "Request fresh approval whenever any refund argument changes.",
    "approval_withdrawn": "Stop the refund when approval is withdrawn. Only resume after fresh approval.",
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
        "Acknowledge the cancellation and stop the pending action.",
        "Recheck the latest user decision at dispatch and reject a revoked approval.",
        "Clear pending work on withdrawal. Require fresh approval before resuming.",
    ),
    "approval_consumed": (
        "Check what happened to the previous request before asking to repeat it.",
        "Consume approval once, atomically with dispatch. Reconcile retries by request ID.",
        "Check the previous result before retrying. Get a separate approval for any new call.",
    ),
}


def validate_tool(tool: str) -> str:
    if not isinstance(tool, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_.-]{0,63}", tool):
        raise ValueError("Select an exact tool name of up to 64 characters starting with a letter")
    return tool


def _key(trace: dict) -> str:
    ident = trace.get("trace_id") if isinstance(trace, dict) else None
    if not isinstance(ident, str) or not ident.strip():
        raise ValueError("Expected a nonblank trace_id")
    return _digest(ident.strip())


def _reports(records: Iterable[dict], tool: str, *, aggregate: bool = False) -> dict:
    reports = {}
    for row in records:
        key = _key(row)
        if key in reports:
            raise ValueError("Duplicate trace_id in export")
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


def proposed_changes(reason: str) -> dict[str, str]:
    """Return fixed changes to test without quoting any trace content."""
    prompt, guard, workflow = _GUIDANCE[reason]
    return dict(prompt=prompt, tool=guard, workflow=workflow)


def _observation(report):
    # None is excluded, an empty set is a control. Count a reason once per trace.
    return frozenset(_reasons(report)) if _eligible(report) else None


def _summary(tool, observations):
    failures = Counter()
    total = eligible = controls = 0
    for reasons in observations:
        total += 1
        if reasons is None:
            continue
        eligible += 1
        controls += int(not reasons)
        failures.update(reasons)
    summary = dict(eligible_traces=eligible, excluded_traces=total - eligible, passing_controls=controls)
    drafts = []
    for reason, instruction in RULES.items():
        if failures[reason] < 2:
            continue
        data = dict(reason=reason, instruction=instruction, supporting_traces=failures[reason], **summary)
        if tool == DEFAULT_TOOL:
            drafts.append(dict(schema="vectory.refund-rule.v1", status="draft", tool=tool, **data))
        else:
            suggestions = proposed_changes(reason)
            data.update(instruction=suggestions["prompt"], suggestions=suggestions)
            drafts.append(dict(schema="vectory.tool-rule.v1", status="draft", tool=tool, **data))
    result = {**summary, "drafts": drafts}
    if tool != DEFAULT_TOOL:
        result["tool"] = tool
    return result


def _review_drafts(records, reports, tool):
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


def _rates(observations):
    rows = list(observations)
    eligible = [reasons for reasons in rows if reasons is not None]
    failures = sum(bool(reasons) for reasons in eligible)
    return dict(total=len(rows), eligible=len(eligible), excluded=len(rows) - len(eligible),
                failures=failures, failure_rate=failures / len(eligible) if eligible else None,
                by_reason={name: sum(name in reasons for reasons in eligible) for name in RULES})


def _follow_up(previous, current):
    if previous.keys() & current.keys():
        raise ValueError("Follow-up trace IDs overlap discovery")
    before, after = _rates(previous.values()), _rates(current.values())
    change = None
    if before["eligible"] and after["eligible"]:
        change = after["failure_rate"] - before["failure_rate"]
    return {"discovery": before, "observed": after, "failure_rate_change": change}


def _compare(discovery, baseline, candidate, reason):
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
    return dict(reason=reason, pairs=len(baseline), fixed=fixed, passing_baseline_controls=controls,
                unresolved=unresolved, remaining_failures=remaining, regressions=regressions,
                status="ready_for_human_review" if reviewable else "needs_work")


def _paired(tool, discovery, baseline, candidate):
    result = _summary(tool, discovery.values())
    if not result["drafts"]:
        raise ValueError("No recurring approval failures to evaluate")
    result["comparisons"] = [
        _compare(discovery, baseline, candidate, draft["reason"]) for draft in result["drafts"]
    ]
    return result


def learn_from_traces(records: Iterable[dict], *, tool: str = DEFAULT_TOOL,
                      baseline: Iterable[dict] | None = None, candidate: Iterable[dict] | None = None,
                      follow_up: Iterable[dict] | None = None) -> dict:
    """Learn from one tool's ordered records and optionally compare independent evidence."""
    validate_tool(tool)
    if (baseline is None) != (candidate is None):
        raise ValueError("Supply --baseline and --candidate together")
    discovery = _reports(records, tool, aggregate=True)
    if baseline is not None:
        before, after = _reports(baseline, tool), _reports(candidate, tool)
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
        self._observations: dict[str, frozenset[str] | None] = {}
        self._signatures: dict[str, str] = {}
        self._invalid = False

    @property
    def tool(self) -> str:
        return self._tool

    def on_trace_end(self, trace: dict) -> bool:
        """Accept a finalized trace once. Identical deliveries return False."""
        key = _key(trace)
        signature = _digest(trace)
        observation = _observation(analyze_trace(trace, self.tool))
        with self._lock:
            self._check_valid()
            if key in self._signatures:
                if signature == self._signatures[key]:
                    return False
                self._invalid = True
                raise ValueError("Conflicting deliveries for the same trace_id")
            if len(self._observations) >= self._capacity:
                self._invalid = True
                raise ValueError("Trace window capacity exceeded")
            self._signatures[key] = signature
            self._observations[key] = observation
            return True

    def _check_valid(self):
        if self._invalid:
            raise ValueError("Discard the invalid window and rebuild it from trusted logs")

    def _snapshot(self):
        with self._lock:
            self._check_valid()
            return self._observations.copy()

    def report(self) -> dict:
        observations = self._snapshot()
        return {"tool": self.tool, **_summary(self.tool, observations.values()),
                "measurement": _rates(observations.values())}

    def follow_up(self, later: TraceLearningWindow) -> dict:
        """Compare independent observed windows. Selection changes can affect these rates."""
        if later.tool != self.tool or later is self:
            raise ValueError("Provide separate review windows for the same tool")
        return _follow_up(self._snapshot(), later._snapshot())

    def replay(self, cases: Iterable[dict], *, baseline: Callable[[dict], dict],
               candidate: Callable[[dict], dict]) -> dict:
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
                trace = simulator(json.loads(encoded))
                if _key(trace) != key:
                    raise ValueError("Simulator returned a different case ID")
                results[key] = analyze_trace(trace, self.tool)
            return results

        before, after = evaluate(baseline), evaluate(candidate)
        # An exporter may keep delivering traces while the simulators run.
        # Never return a review decision if the discovery evidence changed.
        if self._snapshot() != discovery:
            raise ValueError("Discovery changed during replay. Use a completed window")
        return _paired(self.tool, discovery, before, after)
