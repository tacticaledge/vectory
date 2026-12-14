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
    expected_score,
    label_probabilities,
    weighted_score_fields,
)
from components.evaluators.llm_judge import LLMJudgeEvaluator
from components.usage import TokenUsage

JUDGE_PAGE = Path(__file__).resolve().parents[1] / "pages" / "2_🤖_LLM_Judge.py"
WORKFLOW_DOC = Path(__file__).resolve().parents[1] / "docs" / "evaluation_workflow.md"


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


class WeightedBot:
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


def make_evaluator(text, token_logprobs=None, decision_mode="scale_1_5", weighted=True):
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
    evaluator.probability_weighted_scores = weighted
    evaluator.client = WeightedBot(text, token_logprobs)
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

    assert weighted_score_fields(reply, "scale_1_5") == {
        "continuous_score": None,
        "logprobs_unavailable": True,
    }


def test_non_finite_candidate_logprobs_are_dropped_instead_of_exponentiated():
    reply = (
        TokenLogprobs(token="Score"),
        TokenLogprobs(token=":"),
        TokenLogprobs(
            token=" 4",
            top_logprobs=(("4", float("inf")), ("5", float("nan")), ("3", math.log(0.25))),
        ),
    )

    probabilities = label_probabilities(reply, "scale_1_5")

    # Only the finite candidate carries probability, so it takes the whole renormalized mass.
    assert probabilities == {"3": pytest.approx(1.0)}
    assert expected_score(probabilities, "scale_1_5") == pytest.approx(3.0)


def test_a_candidate_logprob_above_zero_is_dropped_instead_of_exponentiated():
    # exp() of a large positive value overflows, so a logprob that is not a
    # log-probability leaves the row unweighted instead of aborting the batch.
    reply = (
        TokenLogprobs(token="Score"),
        TokenLogprobs(token=":"),
        TokenLogprobs(
            token=" 4", top_logprobs=(("4", 1000.0), ("5", 0.5), ("3", math.log(0.25)))
        ),
    )

    assert label_probabilities(reply, "scale_1_5") == {"3": pytest.approx(1.0)}


def test_overflowing_provider_logprobs_do_not_abort_the_batch():
    class Completions:
        def create(self, **kwargs):
            candidates = [SimpleNamespace(token="4", logprob=1000.0)]
            logprobs = SimpleNamespace(
                content=[SimpleNamespace(token="4", logprob=1000.0, top_logprobs=candidates)]
            )
            choice = SimpleNamespace(
                message=SimpleNamespace(content="Score: 4\nReasoning: Fine"), logprobs=logprobs
            )
            return SimpleNamespace(choices=[choice], usage=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    bot = Bot(provider="openai", api_key="unused", model="gpt-5-mini", client=client)
    evaluator = make_evaluator("unused", None)
    evaluator.client = bot

    results = evaluator.evaluate_batch(["a", "b"])

    assert results["score"].tolist() == [4, 4]
    assert results["continuous_score"].isna().all()
    assert results["logprobs_unavailable"].tolist() == [True, True]
    assert "error" not in results.columns


def test_out_of_scale_verdict_is_not_weighed_from_a_digit_in_the_reasoning():
    # "Score: 8" clamps to a discrete 5, and the "3" written later is prose: weighing it
    # would publish a continuous score for a token that is not the verdict.
    tokens = (
        TokenLogprobs(token="Score"),
        TokenLogprobs(token=":"),
        position(" 8", {" 8": 0.9, " 9": 0.1}),
        TokenLogprobs(token="\nReasoning: Clearer than option"),
        position(" 3", {" 3": 0.8, " 4": 0.2}),
    )
    evaluator = make_evaluator("Score: 8\nReasoning: Clearer than option 3", tokens)

    result = evaluator.evaluate_single("Answer")

    assert result["score"] == 5
    assert result["continuous_score"] is None
    assert result["logprobs_unavailable"] is True


def test_verdict_emphasis_written_around_the_label_is_still_weighed():
    # "Score: **4**" writes the verdict with markdown emphasis; the emphasis tokens are
    # not the decision and the label they wrap still carries it.
    tokens = (
        TokenLogprobs(token="Score"),
        TokenLogprobs(token=":"),
        TokenLogprobs(token=" **"),
        position("4", {"4": 0.7, "5": 0.3}),
        TokenLogprobs(token="**\nReasoning: Mostly correct"),
    )

    assert label_probabilities(tokens, "scale_1_5") == {
        "4": pytest.approx(0.7),
        "5": pytest.approx(0.3),
    }


def test_a_position_whose_candidates_are_all_non_finite_leaves_the_row_flagged():
    reply = (
        TokenLogprobs(token="Score"),
        TokenLogprobs(token=":"),
        TokenLogprobs(token=" 4", top_logprobs=(("4", float("inf")),)),
    )

    assert weighted_score_fields(reply, "scale_1_5") == {
        "continuous_score": None,
        "logprobs_unavailable": True,
    }


def test_non_finite_provider_logprobs_do_not_abort_the_batch():
    class Completions:
        def create(self, **kwargs):
            candidates = [
                SimpleNamespace(token="4", logprob=float("inf")),
                SimpleNamespace(token="5", logprob=float("nan")),
            ]
            logprobs = SimpleNamespace(
                content=[SimpleNamespace(token="4", logprob=float("inf"), top_logprobs=candidates)]
            )
            choice = SimpleNamespace(
                message=SimpleNamespace(content="Score: 4\nReasoning: Fine"), logprobs=logprobs
            )
            return SimpleNamespace(choices=[choice], usage=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    bot = Bot(provider="openai", api_key="unused", model="gpt-5-mini", client=client)
    evaluator = make_evaluator("unused", None)
    evaluator.client = bot

    results = evaluator.evaluate_batch(["a", "b"])

    assert results["score"].tolist() == [4, 4]
    assert results["continuous_score"].isna().all()
    assert results["logprobs_unavailable"].tolist() == [True, True]
    assert "error" not in results.columns


def test_reply_without_a_parsed_verdict_is_not_given_a_continuous_score():
    # The parser reads no score from this reply, so the digit in the critique is prose and
    # must not be published as a weighted verdict.
    reply = "Reasoning: The response addresses 4 requirements.\nRating = 4"
    tokens = (
        TokenLogprobs(token="Reasoning: The response addresses "),
        position("4", {"4": 0.7, "5": 0.3}),
        TokenLogprobs(token=" requirements.\nRating = 4"),
    )
    evaluator = make_evaluator(reply, tokens)

    result = evaluator.evaluate_single("Answer")

    assert result["score"] is None
    assert "continuous_score" not in result
    assert "score_probabilities" not in result


def test_rows_without_a_continuous_score_are_counted_from_the_scored_rows():
    source = JUDGE_PAGE.read_text(encoding="utf-8")

    # A row that failed before the weighting ran carries neither column, so the summary
    # counts what is missing rather than reading a flag that was never written.
    assert "unweighted = len(results) - len(continuous)" in source


def test_a_failed_row_carries_no_probability_weighted_columns():
    evaluator = make_evaluator("Score: 4\nReasoning: Fine", scale_reply({"4": 1.0}))
    evaluator.client = SimpleNamespace(
        complete_with_usage=lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("rate limit"))
    )

    result = evaluator.evaluate_single("Answer")

    assert result["error"] == "rate limit"
    assert "continuous_score" not in result
    assert "logprobs_unavailable" not in result


def test_pass_rate_over_discrete_verdicts_is_unchanged_by_the_mode():
    reply = '{"critique": "Grounded and complete.", "result": "Pass"}'
    tokens = (
        TokenLogprobs(token='{"critique": "Grounded and complete.", '),
        TokenLogprobs(token='"result"'),
        TokenLogprobs(token=': "'),
        position("Pass", {"Pass": 0.8, "Fail": 0.2}),
        TokenLogprobs(token='"}'),
    )
    plain = make_evaluator(reply, tokens, decision_mode="binary", weighted=False)
    weighted = make_evaluator(reply, tokens, decision_mode="binary", weighted=True)

    plain_results = plain.evaluate_batch(["a", "b"])
    weighted_results = weighted.evaluate_batch(["a", "b"])

    assert (plain_results["verdict"] == "Pass").mean() == 1.0
    assert (weighted_results["verdict"] == "Pass").mean() == 1.0
    assert plain_results["score"].mean() == weighted_results["score"].mean() == 1.0
    assert "continuous_score" not in plain_results.columns
    # A binary expectation is the probability the model put on "Pass", on the verdict's scale.
    assert weighted_results["continuous_score"].tolist() == [pytest.approx(0.8)] * 2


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


def test_anchor_and_verdict_in_one_token_is_flagged_not_read_from_the_critique():
    # A provider may write the anchor and the verdict as a single token. Its candidates
    # weigh that whole string rather than the rubric labels, so the row is unweighted;
    # the "pass" written earlier in the critique is prose and must not be weighed instead.
    tokens = (
        TokenLogprobs(token='{"critique": "The refund step would '),
        position("pass", {"pass": 0.9, "fail": 0.1}),
        TokenLogprobs(token=' review.", '),
        position('"result": "Fail"}', {'"result": "Fail"}': 0.7, '"result": "Pass"}': 0.3}),
    )

    assert label_probabilities(tokens, "binary") == {}
    assert weighted_score_fields(tokens, "binary") == {
        "continuous_score": None,
        "logprobs_unavailable": True,
    }


def test_anchor_ending_a_token_still_weighs_the_verdict_that_follows_it():
    # The anchor may close a token of its own; the verdict is then the next written
    # token, and recognizing the anchor inside a token must not skip it.
    tokens = (
        TokenLogprobs(token='{"critique": "Grounded.", "result"'),
        TokenLogprobs(token=': "'),
        position("Pass", {"Pass": 0.8, "Fail": 0.2}),
        TokenLogprobs(token='"}'),
    )

    assert label_probabilities(tokens, "binary") == {
        "pass": pytest.approx(0.8),
        "fail": pytest.approx(0.2),
    }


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


def test_weighted_run_requests_logprobs_only_when_enabled():
    weighted = make_evaluator("Score: 4\nReasoning: Fine", scale_reply({"4": 1.0}))
    plain = make_evaluator("Score: 4\nReasoning: Fine", scale_reply({"4": 1.0}), weighted=False)

    weighted.evaluate_single("Answer")
    plain.evaluate_single("Answer")

    assert weighted.client.calls[0][1]["top_logprobs"] == 10
    assert plain.client.calls[0][1]["top_logprobs"] is None


def test_weighted_verdicts_are_not_reused_across_the_two_modes():
    cache = {}
    plain = make_evaluator("Score: 4\nReasoning: Fine", None, weighted=False)
    plain.result_cache = cache
    plain.evaluate_single("Answer")

    weighted = make_evaluator("Score: 4\nReasoning: Fine", scale_reply({"4": 0.8, "5": 0.2}))
    weighted.result_cache = cache
    result = weighted.evaluate_single("Answer")

    assert "reused" not in result
    assert result["continuous_score"] == pytest.approx(4.2)


def test_rubric_mode_rejects_probability_weighting_because_it_has_no_verdict_token():
    with pytest.raises(ValueError, match="binary and scale_1_5"):
        LLMJudgeEvaluator(
            provider="openai",
            api_key="not-used",
            decision_mode="rubric",
            rubric={
                "rubric_id": "refund-reply",
                "criteria": [{"id": "states_window", "text": "States the window.", "weight": 1}],
            },
            probability_weighted_scores=True,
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
    assert "probability_weighted_scores=probability_weighted_scores" in source
    assert '"continuous_score"' in source


def test_the_weighted_score_is_never_described_as_a_calibrated_probability():
    # "Calibration" in this repo means an evaluator measured against trusted human labels
    # (components/eval_workflow/validation.py). These weights are the model's own token
    # probabilities, never compared to an outcome, so neither the guide nor the module may
    # promise them as calibrated.
    section = WORKFLOW_DOC.read_text(encoding="utf-8").partition(
        "## Weigh a verdict by its token probabilities"
    )[2].partition("\n## ")[0]
    module = (
        Path(__file__).resolve().parents[1] / "components" / "evaluators" / "calibration.py"
    ).read_text(encoding="utf-8")

    assert section, "the workflow guide must keep the probability-weighted score section"
    assert "calibrated probability" not in section
    assert "calibrated probability" not in module
    assert "not one calibrated against observed outcomes" in section
    assert "held-out human labels" in section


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
