"""Probability-weighted judge scores read from the verdict position's token logprobs.

A judge that emits one integer clusters its ratings on a few values, so most items tie at
the same rating and the order inside a tie is arbitrary. G-Eval
(https://arxiv.org/abs/2303.16634) replaces that integer with the expectation over the
rubric labels, ``sum_i p(s_i) * s_i``, taken from the candidate tokens the model weighed
at the position where it wrote the verdict. The discrete verdict is unchanged; the
expectation is recorded beside it as a continuous score that separates tied items.

Only the labels the rubric declares carry score mass: probability on any other candidate
token is dropped and the remainder is renormalized, so the weights always sum to 1.

These weights are the model's own token probabilities, renormalized over the rubric
labels. Nothing here compares them against observed outcomes, so they are not calibrated
in the sense ``components.eval_workflow.validation`` uses that word, where an evaluator's
true-pass and true-fail rates are measured against trusted human labels.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from components.agentic import TokenLogprobs


# Score value of each rubric label, by decision mode. A binary judge's expectation is the
# probability the model put on writing "Pass", on the same 0/1 scale as its verdict.
LABEL_VALUES = {
    "binary": {"pass": 1.0, "fail": 0.0},
    "scale_1_5": {"1": 1.0, "2": 2.0, "3": 3.0, "4": 4.0, "5": 5.0},
}

# Text each mode's requested response format writes immediately before the verdict, used
# to find the decision token rather than an earlier label-shaped token in the critique.
VERDICT_ANCHORS = {"binary": '"result"', "scale_1_5": "score:"}

# Candidates requested per position; the Chat Completions API caps top_logprobs at 20.
TOP_LOGPROBS = 10

# Punctuation, quoting, and emphasis a provider may tokenize together with the label itself.
_LABEL_PADDING = " \t\r\n\"'.,:*"


def supports_probability_weighting(decision_mode: str) -> bool:
    """Return whether a decision mode writes a single verdict token that can be weighed."""
    return decision_mode in LABEL_VALUES


def _label(token: str, labels: dict[str, float]) -> str | None:
    """Return the rubric label a candidate token spells, or None when it spells none."""
    normalized = token.strip(_LABEL_PADDING).casefold()
    return normalized if normalized in labels else None


def _is_blank(token: str) -> bool:
    """Return whether a token writes only spacing, quoting, punctuation, or emphasis."""
    return token.strip(_LABEL_PADDING) == ""


def _probability(logprob: float) -> float | None:
    """Return the probability a reported logprob stands for, or None when it reports none.

    A log-probability is finite and at most 0. A positive value is not one, and
    exponentiating a large positive value overflows, so such a value is dropped here
    instead of raising out of the run.
    """
    if not math.isfinite(logprob) or logprob > 0.0:
        return None
    return math.exp(logprob)


def _verdict_position(
    token_logprobs: Sequence[TokenLogprobs], labels: dict[str, float], anchor: str
) -> TokenLogprobs | None:
    """Return the position that carries the verdict, or None when no label was written.

    The decision is the first position after the anchor that writes more than spacing or
    punctuation: a 1-5 reply writes "Score: 4" and a binary reply writes its result field
    after the critique, so a digit in a list marker or a "pass" inside the critique is not
    mistaken for the verdict. When that position spells no rubric label, as in the
    out-of-scale "Score: 8" the discrete parser clamps, the reply wrote no verdict this
    module can weigh and a later label-shaped token in the critique is not read in its
    place. A provider may also write the anchor and the verdict as one token, as in a
    single "Score: 4": that position's candidates weigh the whole string rather than the
    rubric labels, so the reply carries no verdict position to read, and the critique
    token written before the anchor is not read in its place either. A reply that never
    wrote the anchor falls back to its first label-shaped token, which is the token the
    discrete parser read its verdict from.
    """
    fallback = None
    written = ""
    for position in token_logprobs:
        anchored = anchor in written.casefold()
        written += position.token
        if _is_blank(position.token):
            continue
        if anchored:
            return position if _label(position.token, labels) is not None else None
        _, anchor_written, after_anchor = written.casefold().partition(anchor)
        if anchor_written:
            # The anchor completes inside this token, so anything the reply wrote after it
            # here is the verdict. Only an anchor this token merely closes, such as a
            # '"result"' field name, leaves the verdict to a later position.
            if not _is_blank(after_anchor):
                return None
            continue
        if fallback is None and _label(position.token, labels) is not None:
            fallback = position
    return fallback


def label_probabilities(
    token_logprobs: Sequence[TokenLogprobs] | None, decision_mode: str
) -> dict[str, float]:
    """Return renormalized probabilities over the rubric labels at the verdict position.

    Empty when the provider reported no logprobs, when the reply wrote no verdict token,
    or when none of that position's candidates spell a rubric label. Candidates spelling
    the same label, such as "4" and " 4", pool their probability. A candidate whose
    logprob is not a log-probability carries no usable probability and is dropped, so an
    odd provider value leaves the row unweighted instead of aborting the run.
    """
    labels = LABEL_VALUES.get(decision_mode)
    if not token_logprobs or labels is None:
        return {}
    position = _verdict_position(token_logprobs, labels, VERDICT_ANCHORS[decision_mode])
    if position is None:
        return {}
    mass: dict[str, float] = {}
    for token, logprob in position.top_logprobs:
        label = _label(token, labels)
        probability = _probability(logprob) if label is not None else None
        if probability is not None:
            mass[label] = mass.get(label, 0.0) + probability
    total = sum(mass.values())
    if total <= 0:
        return {}
    return {label: weight / total for label, weight in mass.items()}


def expected_score(probabilities: dict[str, float], decision_mode: str) -> float | None:
    """Return ``sum_i p(s_i) * s_i`` over the labels, or None without any probabilities."""
    labels = LABEL_VALUES.get(decision_mode)
    if not probabilities or labels is None:
        return None
    return sum(labels[label] * probability for label, probability in probabilities.items())


def weighted_score_fields(
    token_logprobs: Sequence[TokenLogprobs] | None, decision_mode: str
) -> dict[str, Any]:
    """Return the per-row probability-weighted columns for one judged response.

    A response whose verdict position carried no usable label probabilities keeps a
    ``continuous_score`` of None and is flagged, so its discrete verdict still counts and
    the row is never read as a weighted score it does not have.
    """
    probabilities = label_probabilities(token_logprobs, decision_mode)
    score = expected_score(probabilities, decision_mode)
    if score is None:
        return {"continuous_score": None, "logprobs_unavailable": True}
    return {"continuous_score": score, "score_probabilities": probabilities}
