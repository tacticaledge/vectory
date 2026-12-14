import math
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from types import SimpleNamespace

import pandas as pd
import pytest

from components.agentic import Bot, Completion, TokenLogprobs
from components.evaluators.calibration import (
    calibration_fields,
    expected_score,
    label_probabilities,
)
from components.evaluators.llm_judge import LLMJudgeEvaluator
from components.usage import TokenUsage

JUDGE_PAGE = Path(__file__).resolve().parents[1] / "pages" / "2_🤖_LLM_Judge.py"


def position(token: str, probabilities: dict[str, float]) -> TokenLogprobs:
    """Build one output position from the probabilities a provider reported for it."""
    return TokenLogprobs(
        token=token,
        top_logprobs=tuple(
            (candidate, math.log(probability)) for candidate, probability in probabilities.items()
        ),
    )


def scale_reply(probabilities: dict[str, float], verdict: str = "4") -> tuple[TokenLogprobs, ...]:
    """Token stream of a 1-5 reply whose verdict token carries the given candidates."""
    return (
        TokenLogprobs(token="Score"),
        TokenLogprobs(token=":"),
        TokenLogprobs(token=" "),
        position(verdict, probabilities),
        TokenLogprobs(token="\nReasoning: Mostly correct"),
    )


class CalibratedBot:
    """Stub provider that replays one recorded completion and its logprobs."""

    def __init__(self, text, token_logprobs=None):
        self.text = text
        self.token_logprobs = token_logprobs
        self.calls = []

    def complete_with_usage(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return Completion(
            text=self.text,
            usage=TokenUsage(input_tokens=100, output_tokens=20),
            token_logprobs=self.token_logprobs,
        )


def make_evaluator(text, token_logprobs=None, decision_mode="scale_1_5", calibrated=True):
    evaluator = LLMJudgeEvaluator.__new__(LLMJudgeEvaluator)
    evaluator.provider = "openai"
    evaluator.model = "gpt-5-mini"
    evaluator.decision_mode = decision_mode
    evaluator.custom_prompt = None
    evaluator.criteria = "The response must answer the request without inventing facts."
    evaluator.include_reference = True
    evaluator.result_cache = None
    evaluator.rubric = None
    evaluator.rate_limit_delay = 0
    evaluator.calibrated_scores = calibrated
    evaluator.client = CalibratedBot(text, token_logprobs)
    return evaluator


def test_continuous_score_is_the_probability_weighted_expectation():
    evaluator = make_evaluator(
        "Score: 4\nReasoning: Mostly correct",
        scale_reply({"4": 0.6, "5": 0.3, "3": 0.1}),
    )

    result = evaluator.evaluate_single("Answer")

    assert result["score"] == 4
    assert result["continuous_score"] == pytest.approx(4.2, abs=1e-6)
    assert "logprobs_unavailable" not in result


def test_probability_outside_the_rubric_labels_is_dropped_and_renormalized():
    probabilities = label_probabilities(
        scale_reply({"4": 0.6, "5": 0.3, " the": 0.08, "Pass": 0.02}), "scale_1_5"
    )

    assert sorted(probabilities) == ["4", "5"]
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-12)
    assert probabilities["4"] == pytest.approx(0.6 / 0.9)
    assert expected_score(probabilities, "scale_1_5") == pytest.approx((0.6 * 4 + 0.3 * 5) / 0.9)


def test_candidates_spelling_the_same_label_pool_their_probability():
    probabilities = label_probabilities(scale_reply({"4": 0.5, " 4": 0.2, "2": 0.3}), "scale_1_5")

    assert probabilities["4"] == pytest.approx(0.7)
    assert expected_score(probabilities, "scale_1_5") == pytest.approx(0.7 * 4 + 0.3 * 2)


def test_missing_logprobs_leave_the_run_complete_and_flagged():
    evaluator = make_evaluator("Score: 4\nReasoning: Mostly correct", None)

    result = evaluator.evaluate_single("Answer")

    assert result["score"] == 4
    assert result["continuous_score"] is None
    assert result["logprobs_unavailable"] is True
    assert "error" not in result


def test_verdict_position_without_any_rubric_label_is_flagged_not_scored():
    reply = (TokenLogprobs(token="Score"), TokenLogprobs(token=":"), position(" n/a", {" n/a": 1.0}))

    assert calibration_fields(reply, "scale_1_5") == {
        "continuous_score": None,
        "logprobs_unavailable": True,
    }


def test_pass_rate_over_discrete_verdicts_is_unchanged_by_the_mode():
    reply = '{"critique": "Grounded and complete.", "result": "Pass"}'
    tokens = (
        TokenLogprobs(token='{"critique": "Grounded and complete.", '),
        TokenLogprobs(token='"result"'),
        TokenLogprobs(token=': "'),
        position("Pass", {"Pass": 0.8, "Fail": 0.2}),
        TokenLogprobs(token='"}'),
    )
    plain = make_evaluator(reply, tokens, decision_mode="binary", calibrated=False)
    calibrated = make_evaluator(reply, tokens, decision_mode="binary", calibrated=True)

    plain_results = plain.evaluate_batch(["a", "b"])
    calibrated_results = calibrated.evaluate_batch(["a", "b"])

    assert (plain_results["verdict"] == "Pass").mean() == 1.0
    assert (calibrated_results["verdict"] == "Pass").mean() == 1.0
    assert plain_results["score"].mean() == calibrated_results["score"].mean() == 1.0
    assert "continuous_score" not in plain_results.columns
    # A binary expectation is the calibrated probability of passing, on the verdict's scale.
    assert calibrated_results["continuous_score"].tolist() == [pytest.approx(0.8)] * 2


def test_binary_verdict_is_read_after_the_critique_not_from_a_word_inside_it():
    tokens = (
        TokenLogprobs(token='{"critique": "The refund step would '),
        position("pass", {"pass": 0.9, "fail": 0.1}),
        TokenLogprobs(token=' review.", '),
        TokenLogprobs(token='"result"'),
        TokenLogprobs(token=': "'),
        position("Fail", {"Fail": 0.7, "Pass": 0.3}),
        TokenLogprobs(token='"}'),
    )

    probabilities = label_probabilities(tokens, "binary")

    assert probabilities["fail"] == pytest.approx(0.7)
    assert expected_score(probabilities, "binary") == pytest.approx(0.3)


def test_tied_discrete_verdicts_are_separated_and_ranked_by_the_continuous_score():
    confident = make_evaluator(
        "Score: 4\nReasoning: Mostly correct", scale_reply({"4": 0.9, "3": 0.1})
    )
    borderline = make_evaluator(
        "Score: 4\nReasoning: Mostly correct", scale_reply({"4": 0.5, "5": 0.5})
    )

    results = pd.DataFrame(
        [confident.evaluate_single("Answer A"), borderline.evaluate_single("Answer B")]
    )

    assert results["score"].tolist() == [4, 4]
    assert results["continuous_score"].tolist() == [pytest.approx(3.9), pytest.approx(4.5)]
    assert results.sort_values("continuous_score")["continuous_score"].tolist() == [
        pytest.approx(3.9),
        pytest.approx(4.5),
    ]


def test_calibrated_run_requests_logprobs_only_when_enabled():
    calibrated = make_evaluator("Score: 4\nReasoning: Fine", scale_reply({"4": 1.0}))
    plain = make_evaluator("Score: 4\nReasoning: Fine", scale_reply({"4": 1.0}), calibrated=False)

    calibrated.evaluate_single("Answer")
    plain.evaluate_single("Answer")

    assert calibrated.client.calls[0][1]["top_logprobs"] == 10
    assert plain.client.calls[0][1]["top_logprobs"] is None


def test_calibrated_verdicts_are_not_reused_across_the_two_modes():
    cache = {}
    plain = make_evaluator("Score: 4\nReasoning: Fine", None, calibrated=False)
    plain.result_cache = cache
    plain.evaluate_single("Answer")

    calibrated = make_evaluator("Score: 4\nReasoning: Fine", scale_reply({"4": 0.8, "5": 0.2}))
    calibrated.result_cache = cache
    result = calibrated.evaluate_single("Answer")

    assert "reused" not in result
    assert result["continuous_score"] == pytest.approx(4.2)


def test_rubric_mode_rejects_calibration_because_it_has_no_verdict_token():
    with pytest.raises(ValueError, match="binary and scale_1_5"):
        LLMJudgeEvaluator(
            provider="openai",
            api_key="not-used",
            decision_mode="rubric",
            rubric={
                "rubric_id": "refund-reply",
                "criteria": [{"id": "states_window", "text": "States the window.", "weight": 1}],
            },
            calibrated_scores=True,
        )


def test_openai_bot_normalizes_requested_logprobs():
    class Completions:
        def create(self, **kwargs):
            self.kwargs = kwargs
            candidates = [
                SimpleNamespace(token="4", logprob=math.log(0.6)),
                SimpleNamespace(token="5", logprob=math.log(0.4)),
            ]
            logprobs = SimpleNamespace(
                content=[SimpleNamespace(token="4", logprob=math.log(0.6), top_logprobs=candidates)]
            )
            choice = SimpleNamespace(
                message=SimpleNamespace(content="Score: 4"), logprobs=logprobs
            )
            return SimpleNamespace(choices=[choice], usage=None)

    completions = Completions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    bot = Bot(provider="openai", api_key="unused", model="gpt-5-mini", client=client)

    completion = bot.complete_with_usage(
        [{"role": "user", "content": "Judge this"}],
        max_tokens=50,
        temperature=0,
        top_logprobs=10,
    )

    assert completions.kwargs["logprobs"] is True
    assert completions.kwargs["top_logprobs"] == 10
    assert completion.token_logprobs[0].token == "4"
    assert label_probabilities(completion.token_logprobs, "scale_1_5") == {
        "4": pytest.approx(0.6),
        "5": pytest.approx(0.4),
    }


def test_judge_page_offers_the_mode_and_shows_the_continuous_score():
    source = JUDGE_PAGE.read_text(encoding="utf-8")

    compile(source, str(JUDGE_PAGE), "exec")
    assert "calibrated_scores=calibrated_scores" in source
    assert '"continuous_score"' in source


def test_completion_without_requested_logprobs_reports_none():
    class Completions:
        def create(self, **kwargs):
            self.kwargs = kwargs
            choice = SimpleNamespace(message=SimpleNamespace(content="Score: 4"), logprobs=None)
            return SimpleNamespace(choices=[choice], usage=None)

    completions = Completions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    bot = Bot(provider="openai", api_key="unused", model="gpt-5-mini", client=client)

    completion = bot.complete_with_usage(
        [{"role": "user", "content": "Judge this"}], max_tokens=50, temperature=0
    )

    assert "logprobs" not in completions.kwargs
    assert completion.token_logprobs is None


if __name__ == "__main__":
    from tests.utils import pytest_this_file

    raise SystemExit(pytest_this_file(__file__))
