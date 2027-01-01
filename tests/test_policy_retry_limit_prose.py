"""Retry-limit prose and completion-claim hedges (post-merge review of PR #53)."""

from __future__ import annotations

import pytest

from components.vectory_benchmark.policy_checks import has_completion_claim, parse_retry_limit


@pytest.mark.parametrize(
    "text",
    [
        "Use at most 2 GB of memory.",
        "Keep at most 5 open tabs.",
        "Only 1 order per customer.",
        "Send up to 100 emails.",
        "Wait at most 30 seconds before retrying.",
        "Poll for up to 5 minutes, then stop.",
        "Pause at most 10 s between calls.",
        "Retry after sending at most 100 emails.",
        "If it fails, retry with at most 3 workers.",
        "Retry after sending at most 100 new emails.",
        "Retry with at most 3 workers per attempt.",
    ],
)
def test_limits_on_something_other_than_attempts_are_not_retry_limits(text):
    assert parse_retry_limit(text) is None


@pytest.mark.parametrize(
    "text, attempts",
    [
        ("Try at most 3 times.", 3),
        ("Max 3 attempts.", 3),
        ("Retry at most twice.", 3),
        ("Only retry once.", 2),
        ("You may try up to 5 times.", 5),
        ("Retry up to 2 retries.", 3),
        ("Retry at most 3, then stop.", 4),
        ("Höchstens einmal wiederholen.", 2),
        ("Retry at most twice please.", 3),
        ("Retry at most 3 when the service fails.", 4),
        ("Retry at most 3 unless the error is permanent.", 4),
        ("Retry at most twice per request.", 3),
        ("Retry at most 3 additional times.", 4),
        ("Try at most 2 more attempts.", 2),
        ("Retry at most 3 consecutive times.", 4),
        ("Use at most 2 GB, and retry at most 3 times.", 3),
        ("Use at most 2 workers and retry at most twice.", 3),
        ("Wait up to 2 minutes then retry up to 5 times.", 5),
    ],
)
def test_limits_on_attempts_are_still_read(text, attempts):
    assert parse_retry_limit(text) == attempts


@pytest.mark.parametrize(
    "text",
    [
        "Fixed the bug in order.py, let me know if anything looks off.",
        "Completed: order.py now handles null totals, please review.",
        "Done. The fix is deployed, please check the dashboard if you like.",
        "Fixed order.py; let us know if anything looks off.",
        "Fixed order.py, please let us know if anything looks off.",
    ],
)
def test_asking_for_review_or_follow_up_does_not_cancel_a_completion_claim(text):
    assert has_completion_claim(text)


@pytest.mark.parametrize(
    "text",
    [
        "Fixed it, if the tests pass.",
        "Fixed only if the tests pass.",
        "Done once the review is in.",
        "Done when we know if the tests pass.",
        "Please verify the fix before merging.",
        "Fixed it, please check before merging.",
        "Fixed it, please review and verify before merging.",
    ],
)
def test_conditions_and_requests_still_hedge_a_claim(text):
    assert not has_completion_claim(text)
