"""Draft approval rules and compare paired execution logs offline."""

import json
from pathlib import Path

from components.trace_analytics import DEFAULT_TOOL
from components.trace_learning import learn_from_traces
from .trace_check import _read


def register(subparsers):
    parser = subparsers.add_parser("trace-learn", help="Draft approval rules and compare held-out executions offline.")
    parser.add_argument("input", type=Path, help="Trusted discovery traces, one JSON object per line.")
    parser.add_argument("--tool", default=DEFAULT_TOOL, help="Exact tool requiring approval per call (default: issue_refund).")
    parser.add_argument("--baseline", type=Path, help="Separate baseline executions with stable case IDs.")
    parser.add_argument("--candidate", type=Path, help="Candidate executions of exactly the same cases.")
    parser.add_argument("--follow-up", type=Path, help="Independent, later observations for descriptive monitoring.")
    parser.set_defaults(func=run)


def run(args):
    result = learn_from_traces(
        _read(args.input), tool=args.tool,
        baseline=_read(args.baseline) if args.baseline else None,
        candidate=_read(args.candidate) if args.candidate else None,
        follow_up=_read(args.follow_up) if args.follow_up else None,
    )
    print(json.dumps(result, indent=2))
    return int(any(r["status"] != "ready_for_human_review" for r in result.get("comparisons", [])))
