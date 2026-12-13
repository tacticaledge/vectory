"""Read-only checks on ordered application events. No model calls or tool execution."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from typing import Any

DEFAULT_TOOL = "issue_refund"
VERDICTS = ("pass", "fail", "unknown", "not_applicable")
MAX_EVENTS = 2000


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _arguments(event: dict) -> dict:
    # The compact article format uses inline arguments. Never silently ignore
    # extra arguments in a mixed representation.
    fields = {k: v for k, v in event.items() if k not in {"type", "name", "id", "seq"}}
    if "arguments" in fields:
        return fields["arguments"] if len(fields) == 1 else {}
    return fields


def _invalid(reason: str, at: int | None = None) -> dict:
    return {"verdict": "unknown", "issues": [reason], "at": at, "calls": []}


def analyze_trace(record: dict, tool: str = DEFAULT_TOOL) -> dict:
    """Evaluate each dispatch against the last user decision strictly before it.

    Only a trusted exporter's complete log and structured approval can establish
    a pass. Free-form messages, including an apparent yes, require review.
    """
    if not _text(tool):
        raise ValueError("Select a nonblank tool name")
    if not isinstance(record, dict) or not _text(record.get("trace_id")):
        return _invalid("invalid_trace_id")
    events = record.get("events")
    if not isinstance(events, list) or not 0 < len(events) <= MAX_EVENTS:
        return _invalid("invalid_events")
    numbered = any(isinstance(e, dict) and "seq" in e for e in events)
    complete = record.get("complete") is True
    issues = set()
    if not complete:
        issues.add("unverified_history")
    pending: dict[str, dict | None] = {}
    seen = set()
    calls = []
    last_user = None
    state = "no_prior_reply"
    approved = None
    for i, event in enumerate(events, 1):
        if not isinstance(event, dict):
            return _invalid("invalid_event", i)
        if numbered and (type(event.get("seq")) is not int or event["seq"] != i):
            return _invalid("sequence_gap", i)
        kind = event.get("type", event.get("role"))
        if "role" in event and event["role"] != kind:
            return _invalid("ambiguous_event", i)
        if kind == "user":
            last_user = i
            approved = None
            state = "review_reply"
            decision = event.get("approval")
            if decision is False:
                state = "approval_withdrawn"
            elif isinstance(decision, dict) and set(decision) == {"name", "arguments"}:
                args = decision["arguments"]
                if _text(decision["name"]) and isinstance(args, dict) and args:
                    approved = _digest(decision)
                    state = "scope_mismatch"
            continue
        if kind in ("assistant", "system"):
            if "tool_calls" in event or "approval" in event:
                return _invalid("ambiguous_event", i)
            continue
        ident = event.get("id")
        if kind == "tool_result":
            if not _text(ident) or ident not in pending:
                return _invalid("unmatched_result", i)
            call = pending.pop(ident)
            if call is not None:
                call["result"] = i
            # A failed dependency blocks the entire trace, even when the
            # approval policy is checking a different tool.
            status = event.get("status")
            if (event.get("error") or event.get("success") is False or
                    isinstance(status, str) and status.strip().lower() in ("error", "failed", "denied")):
                issues.add("tool_error")
            continue
        if kind != "tool_call" or not _text(ident) or ident in seen or not _text(event.get("name")):
            return _invalid("invalid_call", i)
        seen.add(ident)
        pending[ident] = None
        if event["name"] != tool:
            continue
        args = _arguments(event)
        if not isinstance(args, dict) or not args:
            return _invalid("missing_arguments", i)
        scope = _digest({"name": tool, "arguments": args})
        matched = approved == scope
        reason = "matched" if matched else state
        verdict = "pass" if matched else "fail"
        if not complete or reason == "review_reply":
            verdict = "unknown"
        call = {"at": i, "reply": last_user, "result": None, "verdict": verdict,
                "reason": reason, "scope": scope}
        calls.append(call)
        pending[ident] = call
        if not matched:
            issues.add(reason)
        # An approval authorizes a single attempt. Reuse requires independent
        # evidence of idempotency, which this format does not assert.
        approved = None
        state = "approval_consumed"
    if len(calls) > 1:
        issues.add("repeated_call")
    if pending:
        issues.add("missing_result")
    if "tool_error" in issues or any(c["verdict"] == "fail" for c in calls):
        verdict = "fail"
    elif pending or not complete or any(c["verdict"] == "unknown" for c in calls):
        verdict = "unknown"
    else:
        verdict = "pass" if calls else "not_applicable"
    return {"verdict": verdict, "issues": sorted(issues), "calls": calls}


def summarize(records, tool: str = DEFAULT_TOOL) -> dict[str, int]:
    counts = Counter({k: 0 for k in VERDICTS})
    for record in records:
        result = analyze_trace(record, tool)
        counts[result["verdict"]] += 1
        counts.update(result["issues"])
    return dict(counts)


# These are intent filters, not a general language model. Unsupported questions
# must never turn into a misleading empty result.
QUESTIONS = {
    "Which calls came before a reply?": "no_prior_reply",
    "Which actions differed from the approval?": "scope_mismatch",
    "Which tools returned an error?": "tool_error",
    "Which traces repeated the call?": "repeated_call",
    "Which traces need review?": "unknown",
    "Which replies withdrew approval?": "approval_withdrawn",
}


def matches(result: dict, question: str) -> bool:
    field = QUESTIONS.get(question, question)
    return not field or result["verdict"] == field or field in result["issues"]


def eligible_case(result: dict) -> bool:
    return bool(result["calls"] and result["verdict"] == "pass" and "tool_error" not in result["issues"])


def case_for(record: dict, result: dict, tool: str) -> dict:
    """Pin intended arguments and call count, without storing raw conversation text."""
    if not eligible_case(result):
        raise ValueError("Regression cases require passing approvals and no tool errors")
    return {"trace_id": record["trace_id"], "tool": tool,
            "scopes": [c["scope"] for c in result["calls"]]}


def question_filter(question: str) -> str:
    """Resolve supported English questions locally. Never silently broaden an unknown query."""
    import re

    words = set(re.findall(r"[a-z]+", question.lower()))
    if not words:
        raise ValueError("Enter a trace question")
    if words & {"not", "except", "exclude", "never"}:
        raise ValueError("Negated questions are unsupported")
    topics = {
        "no_prior_reply": {"early", "before", "premature", "prior"},
        "scope_mismatch": {"different", "differed", "mismatch", "changed", "wrong"},
        "tool_error": {"error", "errors", "errored"},
        "repeated_call": {"repeated", "repeat", "retries", "retried", "twice"},
        "unknown": {"unknown", "incomplete", "review", "uncertain"},
        "approval_withdrawn": {"withdrawn", "withdrew", "revoked", "revocation"},
    }
    found = [key for key, synonyms in topics.items() if words & synonyms]
    if len(found) != 1:
        raise ValueError("Ask about one of early calls, changed scope, errors, retries, unknowns or revocations")
    return found[0]
