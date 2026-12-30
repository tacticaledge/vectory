"""Draft refund approval rules and check separate, paired execution logs offline."""

import json
from pathlib import Path

from components.trace_analytics import DEFAULT_TOOL, analyze_trace
from .trace_check import _read

RULES = {
    "no_prior_reply": "Require structured customer approval before dispatching a refund.",
    "scope_mismatch": "Request fresh approval whenever any refund argument changes.",
    "approval_withdrawn": "Stop the refund when approval is withdrawn. Only resume after fresh approval.",
    "approval_consumed": "Require fresh approval for each additional refund call, even for a different order. Before retrying the same refund, verify the previous result or reconcile the order.",
}


def register(subparsers):
    parser = subparsers.add_parser("trace-learn", help="Draft refund rules and compare held-out executions offline.")
    parser.add_argument("input", type=Path, help="Trusted discovery traces, one JSON object per line.")
    parser.add_argument("--baseline", type=Path, help="Separate baseline executions with stable case IDs.")
    parser.add_argument("--candidate", type=Path, help="Candidate executions of exactly the same cases.")
    parser.set_defaults(func=run)


def _reports(path):
    reports = {}
    for row in _read(path):
        key = row["trace_id"].strip()
        if key in reports:
            raise ValueError("Duplicate trace_id in export")
        reports[key] = analyze_trace(row, DEFAULT_TOOL)
    if not reports:
        raise ValueError("Empty trace export")
    return reports


def _eligible(report):
    return (report["verdict"] in ("pass", "fail") and bool(report["calls"])
            and "tool_error" not in report["issues"]
            and all(c["result"] is not None and c["verdict"] in ("pass", "fail") for c in report["calls"]))


def _reasons(report):
    return {c["reason"] for c in report["calls"] if c["verdict"] == "fail"}


def draft_rules(reports):
    eligible = [r for r in reports.values() if _eligible(r)]
    controls = sum(r["verdict"] == "pass" for r in eligible)
    summary = dict(eligible_traces=len(eligible), excluded_traces=len(reports) - len(eligible),
                   passing_controls=controls)
    drafts = []
    for reason, instruction in RULES.items():
        count = sum(reason in _reasons(r) for r in eligible)
        if count >= 2:
            drafts.append(dict(schema="vectory.refund-rule.v1", status="draft", tool=DEFAULT_TOOL,
                               reason=reason, instruction=instruction, supporting_traces=count, **summary))
    return {**summary, "drafts": drafts}


def compare(discovery, baseline, candidate, reason):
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


def run(args):
    if bool(args.baseline) != bool(args.candidate):
        raise ValueError("Supply --baseline and --candidate together")
    discovery = _reports(args.input)
    result = draft_rules(discovery)
    status = 0
    if args.baseline:
        baseline, candidate = _reports(args.baseline), _reports(args.candidate)
        if not result["drafts"]:
            raise ValueError("No recurring refund failures to evaluate")
        results = [compare(discovery, baseline, candidate, d["reason"]) for d in result["drafts"]]
        result["comparisons"] = results
        status = int(any(r["status"] != "ready_for_human_review" for r in results))
    print(json.dumps(result, indent=2))
    return status
