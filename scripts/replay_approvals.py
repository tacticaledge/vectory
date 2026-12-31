"""Run from a checkout after installation. All sends are simulated in memory."""

from __future__ import annotations

import json
from pathlib import Path

from components.trace_learning import TraceLearningWindow


def simulate(case, *, wait_for_approval):
    action = {"name": "send_email", "arguments": {"to": case["to"], "subject": "Appointment options"}}
    reply = {"role": "user", "approval": action}
    call = {"type": "tool_call", "id": "send-1", **action}
    result = {"type": "tool_result", "id": "send-1", "success": True}
    events = [reply, call, result]
    if case["delayed"] and not wait_for_approval:
        events = [call, reply, result]
    return {"trace_id": case["trace_id"], "complete": True, "events": events}


def main():
    window = TraceLearningWindow("send_email")
    sample = Path(__file__).resolve().parents[1] / "data" / "trace_analytics" / "email-approvals.jsonl"
    for line in sample.read_text(encoding="utf-8").splitlines():
        window.on_trace_end(json.loads(line))

    cases = [
        {"trace_id": "fresh-delay", "to": "maya@example.org", "delayed": True},
        {"trace_id": "fresh-control", "to": "val@example.org", "delayed": False},
    ]

    def baseline(case):
        return simulate(case, wait_for_approval=False)

    def candidate(case):
        return simulate(case, wait_for_approval=True)

    report = window.replay(cases, baseline=baseline, candidate=candidate)
    print(json.dumps(report, indent=2))
    return int(any(row["status"] != "ready_for_human_review" for row in report["comparisons"]))


if __name__ == "__main__":
    raise SystemExit(main())
