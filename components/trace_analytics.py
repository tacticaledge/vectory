"""Read-only checks on ordered application events. No model calls or tool execution."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError, model_validator

DEFAULT_TOOL = "issue_refund"
VERDICTS = ("pass", "fail", "unknown", "not_applicable")
MAX_EVENTS = 2000


class _Evidence(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True, allow_inf_nan=False)


Identifier = Annotated[str, Field(min_length=1, max_length=300, pattern=r"\S")]


class _Event(_Evidence):
    seq: int | None = Field(default=None, ge=1)


class Approval(_Evidence):
    name: Identifier
    arguments: dict[str, Any] = Field(min_length=1, max_length=256)


class UserEvent(_Event):
    role: Literal["user"]
    content: str | None = None
    approval: Approval | StrictBool | None = None


class MessageEvent(_Event):
    role: Literal["assistant", "system"]
    content: str


class CallEvent(_Event):
    type: Literal["tool_call"]
    id: Identifier
    name: Identifier
    arguments: dict[str, Any] = Field(min_length=1, max_length=256)

    @model_validator(mode="before")
    @classmethod
    def compact_refund(cls, value):
        # Accept the original field note's exact inline form. All other
        # calls must have an explicit arguments object.
        if isinstance(value, dict) and value.get("name") == DEFAULT_TOOL and "arguments" not in value:
            fields = {"order", "usd", "to"}
            if fields.issubset(value):
                return {**{k: v for k, v in value.items() if k not in fields},
                        "arguments": {k: value[k] for k in fields}}
        return value


class ResultEvent(_Event):
    type: Literal["tool_result"]
    id: Identifier
    content: Any = None
    status: str | None = None
    error: str | dict | bool | None = None
    success: bool | None = None


class OrderedTrace(_Evidence):
    trace_id: Identifier
    complete: bool = False
    events: list[UserEvent | MessageEvent | CallEvent | ResultEvent] = Field(min_length=1, max_length=MAX_EVENTS)
    model: str | None = None
    period: str | None = None
    output: Any = None
    metadata: dict[str, Any] | None = None


class RegressionCase(_Evidence):
    trace_id: Identifier
    tool: Identifier
    scopes: list[Annotated[str, Field(pattern="^[a-f0-9]{64}$")]] = Field(min_length=1, max_length=MAX_EVENTS)


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _invalid(reason: str, at: int | None = None) -> dict:
    return {"verdict": "unknown", "issues": [reason], "at": at, "calls": []}


def analyze_trace(record: dict, tool: str = DEFAULT_TOOL) -> dict:
    """Evaluate each dispatch against the last user decision strictly before it.

    Only a trusted exporter's complete log and structured approval can establish
    a pass. Free-form messages, including an apparent yes, require review.
    """
    if not isinstance(tool, str) or not tool.strip():
        raise ValueError("Select a nonblank tool name")
    try:
        trace = OrderedTrace.model_validate(record)
    except ValidationError:
        return _invalid("invalid_trace")
    numbered = any("seq" in e.model_fields_set for e in trace.events)
    complete = trace.complete
    issues = set()
    if not complete:
        issues.add("unverified_history")
    pending: dict[str, dict | None] = {}
    seen = set()
    calls = []
    last_user = None
    state = "no_prior_reply"
    approved = None
    for i, event in enumerate(trace.events, 1):
        if numbered and event.seq != i:
            return _invalid("sequence_gap", i)
        if isinstance(event, UserEvent):
            last_user = i
            approved = None
            state = "review_reply"
            if event.approval is False:
                state = "approval_withdrawn"
            elif isinstance(event.approval, Approval):
                approved = _digest(event.approval.model_dump())
                state = "scope_mismatch"
            continue
        if isinstance(event, MessageEvent):
            continue
        ident = event.id
        if isinstance(event, ResultEvent):
            if ident not in pending:
                return _invalid("unmatched_result", i)
            call = pending.pop(ident)
            if call is not None:
                call["result"] = i
            if (event.error or event.success is False or
                    (event.status or "").strip().lower() in ("error", "failed", "denied")):
                issues.add("tool_error")
            continue
        if ident in seen:
            return _invalid("invalid_call", i)
        seen.add(ident)
        pending[ident] = None
        if event.name != tool:
            continue
        scope = _digest({"name": tool, "arguments": event.arguments})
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
    # Pair every tool result for global error checks. Only a pending
    # dispatch of the selected tool leaves its approval check unresolved.
    if any(call is not None for call in pending.values()):
        issues.add("missing_result")
    if "tool_error" in issues or any(c["verdict"] == "fail" for c in calls):
        verdict = "fail"
    elif "missing_result" in issues or not complete or any(c["verdict"] == "unknown" for c in calls):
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
    "Which replies denied or withdrew approval?": "approval_withdrawn",
}

# Retain the previous filter for saved questions without showing it in the picker.
_QUESTION_CODES = {**QUESTIONS, "Which replies withdrew approval?": "approval_withdrawn"}


def matches(result: dict, question: str) -> bool:
    field = _QUESTION_CODES.get(question, question)
    return not field or result["verdict"] == field or field in result["issues"]


def eligible_case(result: dict) -> bool:
    return bool(result["calls"] and result["verdict"] == "pass" and "tool_error" not in result["issues"])


def case_for(record: dict, result: dict, tool: str) -> dict:
    """Pin intended arguments and call count, without storing raw conversation text."""
    if not eligible_case(result):
        raise ValueError("Regression cases require passing approvals and no tool errors")
    return RegressionCase(trace_id=record["trace_id"], tool=tool,
                          scopes=[c["scope"] for c in result["calls"]]).model_dump()


def _is_decision_question(text: str) -> bool:
    """Match only a complete user decision. Unknown actors and qualifiers stay unresolved."""
    import re

    phrase = re.sub(r"^(?:which |what |show (?:me )?|list )", "", re.sub(r"[?.]$", "", text).strip())
    phrase = re.sub(r"^(?:(?:tool )?calls? (?:followed|(?:happened |occurred |ran )?after|had|with|involved)|traces? (?:show|showing|include|with|had)) ", "", phrase)
    phrase = re.sub(r"^(?:a|an|the) ", "", phrase)
    phrase = re.sub(r"\b(?:approvals?|consent|authorization)\b", "approval", phrase)
    forms = (
        r"(?:(?:users?|customers?|reply|replies) )?(?:denied or withdrew|denied|declined|refused|rejected|revoked|withdrew) (?:(?:the|their) )?approval",
        r"approval (?:(?:that )?(?:was|were) )?(?:denied or withdrawn|denied|declined|refused|rejected|revoked|withdrawn)(?: by (?:the )?(?:user|customer))?",
        r"(?:denied|declined|refused|rejected|revoked|withdrawn) approval",
        r"(?:(?:user|customer) )?(?:denials?|refusals?|rejections?) of approval",
        r"approval (?:denials?|refusals?|rejections?|withdrawals?|revocations?)",
        r"(?:withdrawals?|revocations?)(?: (?:of|involved) approval)?",
    )
    return any(re.fullmatch(form, phrase) for form in forms)


def question_filter(question: str) -> str:
    """Resolve supported English questions locally. Never silently broaden an unknown query."""
    import re

    text = " ".join(question.lower().split())
    # "Prior approval" describes the decision, not when the call ran.
    timing = re.sub(r"\bprior (?=(?:approvals?|consent|authorization)\b)", "", text)
    words = set(re.findall(r"[a-z]+", timing))
    if not words:
        raise ValueError("Enter a trace question")
    if words & {"not", "except", "exclude", "never"}:
        raise ValueError("Negated questions are unsupported")
    if re.search(r"\b(?:denied|denies|deny|denials?|denying|decline[ds]?|declining|refuse[ds]?|refusing|refusals?|reject(?:ed|s|ing|ions?)?|withdraw(?:n|als?|s)?|withdrew|revoke[ds]?|revoking|revocations?)\b", timing):
        if _is_decision_question(timing):
            return "approval_withdrawn"
        raise ValueError("Ask separately about user approval decisions or tool errors")
    topics = {
        "no_prior_reply": {"early", "before", "premature", "prior"},
        "scope_mismatch": {"different", "differed", "mismatch", "changed", "wrong"},
        "tool_error": {"error", "errors", "errored"},
        "repeated_call": {"repeated", "repeat", "retries", "retried", "twice"},
        "unknown": {"unknown", "incomplete", "review", "uncertain"},
    }
    found = [key for key, synonyms in topics.items() if words & synonyms]
    if len(found) != 1:
        raise ValueError("Ask about one of early calls, changed scope, errors, retries, unknowns, approval denials or revocations")
    return found[0]
