"""Offline CLI for monitoring and comparing ordered trace exports."""

import json
from collections import Counter
from pathlib import Path

from components.trace_analytics import DEFAULT_TOOL, RegressionCase, analyze_trace, case_for, eligible_case, matches, question_filter


def register(subparsers):
    parser = subparsers.add_parser("trace-check", help="Check structured approvals in trusted event logs.")
    parser.add_argument("input", type=Path, help="Ordered JSONL export from your application.")
    parser.add_argument("--tool", default=DEFAULT_TOOL)
    parser.add_argument("--question", help="Ask about early calls, changed scope, errors, retries, unknowns or approval denials. Include approval for withdrawals and revocations. Filters rows only.")
    parser.add_argument("--out", type=Path)
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--save-cases", type=Path, help="Save expected tool and argument digests for review.")
    cases.add_argument("--require-cases", type=Path, help="Check fresh traces against reviewed expectations.")
    parser.set_defaults(func=run)


def _strict_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return value


def _invalid_number(_):
    raise ValueError("Invalid JSON number")


def _read(path):
    with path.open(encoding="utf-8-sig") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line, object_pairs_hook=_strict_object,
                                  parse_constant=_invalid_number)
                json.dumps(item, allow_nan=False)
            except (ValueError, RecursionError) as error:
                raise ValueError(f"Invalid JSON on line {line_no}") from error
            if not isinstance(item, dict) or not isinstance(item.get("trace_id"), str) or not item["trace_id"].strip():
                raise ValueError(f"Expected a nonblank trace_id on line {line_no}")
            yield item


def run(args):
    paths = [p.resolve() for p in (args.input, args.out, args.save_cases, args.require_cases) if p]
    if len(paths) != len(set(paths)):
        raise ValueError("Input, report and regression files must be different paths")
    expected = {}
    if args.require_cases:
        for case in _read(args.require_cases):
            case = RegressionCase.model_validate(case).model_dump()
            if case["trace_id"] in expected or case.get("tool") != args.tool or not case.get("scopes"):
                raise ValueError("Duplicate or invalid regression case")
            expected[case["trace_id"]] = case
        if not expected:
            raise ValueError("Expected at least one regression case")
    field = question_filter(args.question) if args.question else ""
    trends = {}
    seen = set()
    counts = Counter()
    by_model = {}
    results = []
    cases = []
    changed = []
    for record in _read(args.input):
        key = record["trace_id"]
        if key in seen:
            raise ValueError("Duplicate trace_id in export")
        seen.add(key)
        result = analyze_trace(record, args.tool)
        model = record.get("model")
        model = model if isinstance(model, str) and model.strip() else "(unspecified)"
        counts[result["verdict"]] += 1
        by_model.setdefault(model, Counter())[result["verdict"]] += 1
        period = record.get("period")
        if isinstance(period, str) and period.strip():
            trends.setdefault(period, {}).setdefault(model, Counter())[result["verdict"]] += 1
        if matches(result, field):
            results.append({"trace_id": key, "model": model, **result})
        case = case_for(record, result, args.tool) if eligible_case(result) else None
        if args.save_cases and case:
            cases.append(case)
        if key in expected and case != expected.pop(key):
            changed.append(key)
        if "tool_error" in result["issues"]:
            counts["tool_error"] += 1
    if not seen:
        raise ValueError("Empty trace export")
    if args.save_cases:
        if not cases:
            raise ValueError("No passing traces eligible for regression cases")
        with args.save_cases.open("x", encoding="utf-8") as output:
            for case in cases:
                output.write(json.dumps(case) + "\n")
    passed = bool(counts["pass"] and not (counts["fail"] or counts["unknown"] or
                  counts["tool_error"] or expected or changed))
    report = {"tool": args.tool, "trace_count": len(seen), "counts": counts, "by_model": by_model,
              "question": args.question, "filter": field, "by_period": trends, "results": results, "missing_cases": sorted(expected),
              "failed_cases": changed, "gate_passed": passed}
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0 if passed else 1
