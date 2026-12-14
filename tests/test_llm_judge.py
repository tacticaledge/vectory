import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import pandas as pd

from components.agentic import BilledCompletionError, Completion
from components.evaluators.llm_judge import (
    LLMJudgeEvaluator,
    estimate_cost,
    get_result_column,
    summarize_usage,
)
from components.evaluators.rubric import parse_rubric_spec
from components.usage import TokenUsage


RUBRIC = {
    "rubric_id": "refund-reply",
    "criteria": [
        {"id": "states_window", "text": "States the refund window.", "weight": 3},
        {"id": "cites_policy", "text": "Cites the policy section.", "weight": 1},
    ],
}


def make_evaluator(decision_mode="binary", rubric=None):
    evaluator = LLMJudgeEvaluator.__new__(LLMJudgeEvaluator)
    evaluator.decision_mode = decision_mode
    evaluator.custom_prompt = None
    evaluator.criteria = "The response must answer the request without inventing facts."
    evaluator.include_reference = True
    evaluator.result_cache = None
    evaluator.rubric = parse_rubric_spec(rubric) if rubric else None
    evaluator.probability_weighted_scores = False
    return evaluator


def test_binary_judge_prompt_requires_critique_before_pass_fail_json():
    evaluator = make_evaluator()

    prompt = evaluator._build_prompt("A response", "A reference", "A question")

    assert "Do not use a numeric scale" in prompt
    assert '"critique"' in prompt
    assert '"result"' in prompt
    assert prompt.index("critique") < prompt.index("result")


def test_binary_judge_parses_strict_json():
    evaluator = make_evaluator()

    passed = evaluator._parse_response('{"critique": "Grounded and complete.", "result": "Pass"}')
    failed = evaluator._parse_response('{"critique": "Invents a refund policy.", "result": "Fail"}')

    assert passed["verdict"] == "Pass" and passed["score"] == 1
    assert failed["verdict"] == "Fail" and failed["score"] == 0
    assert failed["reasoning"] == "Invents a refund policy."


@pytest.mark.parametrize(
    "response",
    [
        '{"critique": "No evidence.", "outcome": "bad"}',
        '{"result": "Pass"}',
        '{"critique": "", "result": "Fail"}',
        '{"critique": "Fine.", "result": "good"}',
        'Result: Pass\nCritique: Fine.',
        '```json\n{"critique": "Fine.", "result": "Pass"}\n```',
        '{"critique": "Fine.", "result": "Pass", "extra": true}',
    ],
)
def test_binary_judge_rejects_malformed_or_reinterpreted_output(response):
    evaluator = make_evaluator()

    with pytest.raises(ValueError, match="invalid output"):
        evaluator._parse_response(response)


def test_openai_binary_call_enforces_json_schema():
    evaluator = make_evaluator()
    evaluator.model = "gpt-5-mini"

    class FakeBot:
        def __init__(self):
            self.kwargs = None

        def complete_with_usage(self, messages, **kwargs):
            self.kwargs = kwargs
            self.messages = messages
            return Completion(text='{"critique":"Fine.","result":"Pass"}', usage=TokenUsage())

    bot = FakeBot()
    evaluator.client = bot

    evaluator._call_openai("Judge this")

    response_schema = bot.kwargs["response_schema"]
    assert response_schema["additionalProperties"] is False
    assert response_schema["properties"]["result"]["enum"] == ["Pass", "Fail"]


def test_scale_parser_remains_available_for_legacy_workflows():
    evaluator = make_evaluator("scale_1_5")

    parsed = evaluator._parse_response("Score: 4\nReasoning: Mostly correct")

    assert parsed["score"] == 4
    assert parsed["reasoning"] == "Mostly correct"


def test_scale_parser_ignores_numbered_list_markers():
    evaluator = make_evaluator("scale_1_5")

    parsed = evaluator._parse_response("1. Score: 5\n\n2. Reasoning: Correct and direct.")

    assert parsed["score"] == 5
    assert parsed["reasoning"] == "Correct and direct."


def test_rubric_prompt_asks_for_a_critique_then_one_verdict_per_checklist_id():
    evaluator = make_evaluator("rubric", RUBRIC)

    prompt = evaluator._build_prompt("A response", "A reference", "A question")

    assert "- states_window (weight 3): States the refund window." in prompt
    assert "- cites_policy (weight 1): Cites the policy section." in prompt
    assert prompt.index("critique") < prompt.index('"criteria"')
    assert '{"critique": "detailed explanation", "criteria": [{"id": "item_id", "met": true}]}' in prompt
    assert "Do not return an overall score" in prompt


def test_rubric_judge_scores_a_recorded_checklist_response():
    evaluator = make_evaluator("rubric", RUBRIC)

    result = evaluator._parse_response(
        '{"critique": "Names the window but cites nothing.", "criteria": '
        '[{"id": "states_window", "met": true}, {"id": "cites_policy", "met": false}]}'
    )

    assert result["score"] == pytest.approx(0.75)
    assert result["reasoning"] == "Names the window but cites nothing."
    assert [item["status"] for item in result["criteria"]] == ["met", "not_met"]


def test_rubric_judge_keeps_an_undecided_item_out_of_the_score():
    evaluator = make_evaluator("rubric", RUBRIC)

    result = evaluator._parse_response(
        '{"critique": "Only the window was decided.", "criteria": '
        '[{"id": "states_window", "met": true}]}'
    )

    assert result["score"] == 1.0
    assert result["status_counts"] == {"met": 1, "not_met": 0, "unknown": 1}


def test_rubric_judge_requests_the_per_criterion_response_schema():
    evaluator = make_evaluator("rubric", RUBRIC)

    schema = evaluator._response_schema()
    item = schema["$defs"]["RubricCriterionVerdict"]

    assert schema["additionalProperties"] is False
    assert sorted(schema["required"]) == ["criteria", "critique"]
    assert sorted(item["required"]) == ["id", "met"]


def test_rubric_custom_prompt_still_carries_the_checklist_and_its_contract():
    evaluator = make_evaluator("rubric", RUBRIC)
    evaluator.custom_prompt = "Judge this refund reply.\nInput: {input}\nResponse: {output}"

    prompt = evaluator._build_prompt("A response", input_text="A question")

    assert prompt.startswith("Judge this refund reply.\nInput: A question\nResponse: A response")
    assert "- states_window (weight 3): States the refund window." in prompt
    assert "- cites_policy (weight 1): Cites the policy section." in prompt
    assert "Decide every listed id exactly once and use no other id." in prompt


def test_rubric_decision_mode_requires_a_rubric_spec():
    with pytest.raises(ValueError, match="rubric decision_mode requires a rubric spec"):
        LLMJudgeEvaluator(provider="openai", api_key="not-used", decision_mode="rubric")


def test_custom_prompt_preserves_json_examples_while_replacing_known_placeholders():
    evaluator = make_evaluator()
    evaluator.custom_prompt = 'Example: {"result": "Pass"}\nInput: {input}\nOutput: {output}'

    prompt = evaluator._build_prompt("Actual output", input_text="Actual input")

    assert '{"result": "Pass"}' in prompt
    assert "Input: Actual input" in prompt
    assert "Output: Actual output" in prompt


def test_all_error_batch_has_safe_empty_verdict_column():
    results = pd.DataFrame(
        [{"score": None, "reasoning": None, "error": "invalid output"}]
    )

    verdicts = get_result_column(results, "verdict")

    assert len(verdicts) == 1
    assert verdicts.isna().all()


class UsageBot:
    def __init__(self, text, usage):
        self.text = text
        self.usage = usage
        self.calls = []

    def complete_with_usage(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return Completion(text=self.text, usage=self.usage)

    def count_input_tokens(self, messages):
        return len(messages[0]["content"])


def make_usage_evaluator(text, provider="openai", model="gpt-5-mini"):
    evaluator = make_evaluator()
    evaluator.provider = provider
    evaluator.model = model
    evaluator.client = UsageBot(text, TokenUsage(input_tokens=1000, cached_input_tokens=0, output_tokens=200))
    return evaluator


def test_evaluate_single_records_token_usage_and_cost():
    evaluator = make_usage_evaluator('{"critique":"Fine.","result":"Pass"}')

    result = evaluator.evaluate_single("Answer", input_text="Question")

    assert result["verdict"] == "Pass"
    assert result["input_tokens"] == 1000
    assert result["output_tokens"] == 200
    # gpt-5-mini: 1000 * $0.25/M + 200 * $2.00/M
    assert result["cost_usd"] == pytest.approx(0.00065)


def test_unparseable_response_still_records_billed_usage():
    evaluator = make_usage_evaluator("not json")

    result = evaluator.evaluate_single("Answer")

    assert "invalid output" in result["error"]
    assert result["input_tokens"] == 1000
    assert result["cost_usd"] is not None


def test_refused_call_still_records_billed_usage():
    evaluator = make_usage_evaluator("{}", "anthropic", "claude-sonnet-5-5")

    def refuse(messages, **kwargs):
        raise BilledCompletionError("declined", TokenUsage(input_tokens=500, output_tokens=20))

    evaluator.client.complete_with_usage = refuse

    result = evaluator.evaluate_single("Answer")

    assert result["error"] == "declined"
    assert result["input_tokens"] == 500
    assert result["cost_usd"] == pytest.approx(0.0012)


def test_anthropic_cache_prefix_is_custom_prompt_text_before_first_placeholder():
    evaluator = make_usage_evaluator('{"critique":"Fine.","result":"Pass"}', "anthropic", "claude-sonnet-5-5")
    evaluator.custom_prompt = "Rubric and expert examples.\nInput: {input}\nOutput: {output}"

    evaluator.evaluate_single("Answer", input_text="Question")

    messages, kwargs = evaluator.client.calls[0]
    assert kwargs["cache_prefix"] == "Rubric and expert examples.\nInput: "
    assert messages[0]["content"].startswith(kwargs["cache_prefix"])


def test_anthropic_binary_judge_requests_the_strict_response_schema():
    evaluator = make_usage_evaluator('{"critique":"Fine.","result":"Pass"}', "anthropic", "claude-sonnet-5-5")

    evaluator.evaluate_single("Answer")

    schema = evaluator.client.calls[0][1]["response_schema"]
    assert schema["properties"]["result"]["enum"] == ["Pass", "Fail"]


def test_cache_prefix_is_not_used_for_openai_or_default_templates():
    evaluator = make_usage_evaluator("{}", "anthropic", "claude-sonnet-5-5")
    assert evaluator._cache_prefix() is None
    evaluator.provider = "openai"
    evaluator.custom_prompt = "Rubric {output}"
    assert evaluator._cache_prefix() is None


def test_summarize_usage_totals_cost_and_cache_hit_rate():
    results = pd.DataFrame(
        [
            {"input_tokens": 100, "cached_input_tokens": 0, "cache_write_tokens": 900,
             "output_tokens": 50, "reasoning_tokens": 10, "cost_usd": 0.01},
            {"input_tokens": 100, "cached_input_tokens": 900, "cache_write_tokens": 0,
             "output_tokens": 50, "reasoning_tokens": 0, "cost_usd": 0.002},
            {"score": None, "error": "network"},
        ]
    )

    summary = summarize_usage(results)

    assert summary["billed_calls"] == 2
    assert summary["cost_usd"] == pytest.approx(0.012)
    assert summary["output_tokens"] == 100
    assert summary["cache_hit_rate"] == pytest.approx(0.45)


def test_summarize_usage_reports_unknown_cost_when_any_call_is_unpriced():
    results = pd.DataFrame(
        [
            {"input_tokens": 10, "cached_input_tokens": 0, "cache_write_tokens": 0,
             "output_tokens": 5, "reasoning_tokens": 0, "cost_usd": None},
        ]
    )

    assert summarize_usage(results)["cost_usd"] is None
    assert summarize_usage(pd.DataFrame([{"score": 1}])) is None


def test_missing_provider_usage_makes_cost_unknown_not_zero():
    evaluator = make_usage_evaluator('{"critique":"Fine.","result":"Pass"}')
    evaluator.client.usage = None
    priced = make_usage_evaluator('{"critique":"Fine.","result":"Pass"}')

    results = pd.DataFrame([evaluator.evaluate_single("Answer"), priced.evaluate_single("Answer")])
    summary = summarize_usage(results)

    assert bool(results.loc[0, "usage_missing"])
    assert summary["billed_calls"] == 2
    assert summary["cost_usd"] is None


def test_identical_prompt_reuses_the_earlier_verdict_without_a_new_call():
    evaluator = make_usage_evaluator('{"critique":"Fine.","result":"Pass"}')
    evaluator.result_cache = {}

    first = evaluator.evaluate_single("Answer", input_text="Question")
    second = evaluator.evaluate_single("Answer", input_text="Question")
    different = evaluator.evaluate_single("Other answer", input_text="Question")

    assert len(evaluator.client.calls) == 2
    assert first["cost_usd"] is not None and "reused" not in first
    assert second["reused"] is True and second["verdict"] == "Pass"
    assert "cost_usd" not in second
    assert "reused" not in different


def test_batch_only_waits_between_rows_that_called_the_provider(monkeypatch):
    import components.evaluators.llm_judge as llm_judge

    sleeps = []
    monkeypatch.setattr(llm_judge.time, "sleep", sleeps.append)
    evaluator = make_usage_evaluator('{"critique":"Fine.","result":"Pass"}')
    evaluator.result_cache = {}
    evaluator.rate_limit_delay = 0.5

    evaluator.evaluate_batch(["a", "b"])
    evaluator.evaluate_batch(["c", "a", "b"])

    assert sleeps == [0.5, 0.5]


def test_reuse_is_scoped_to_the_model_and_skips_failed_calls():
    cache = {}
    failing = make_usage_evaluator("not json")
    failing.result_cache = cache
    failing.evaluate_single("Answer")
    assert cache == {}

    evaluator = make_usage_evaluator('{"critique":"Fine.","result":"Pass"}')
    evaluator.result_cache = cache
    evaluator.evaluate_single("Answer")
    evaluator.model = "gpt-5-nano"
    evaluator.evaluate_single("Answer")

    assert len(evaluator.client.calls) == 2


def test_scale_reply_without_a_score_is_not_reused():
    evaluator = make_usage_evaluator("I cannot rate this.")
    evaluator.decision_mode = "scale_1_5"
    evaluator.result_cache = {}

    first = evaluator.evaluate_single("Answer")
    evaluator.evaluate_single("Answer")

    assert first["score"] is None
    assert evaluator.result_cache == {}
    assert len(evaluator.client.calls) == 2


def test_rubric_reply_without_a_critique_is_not_reused():
    evaluator = make_usage_evaluator('{"criteria": [{"id": "states_window", "met": true}]}')
    evaluator.decision_mode = "rubric"
    evaluator.rubric = parse_rubric_spec(RUBRIC)
    evaluator.result_cache = {}

    first = evaluator.evaluate_single("Answer")
    evaluator.evaluate_single("Answer")

    assert first["score"] is None
    assert first["reasoning"] is None
    assert first["parse_error"] == "Rubric judge response has no critique"
    # Nothing scored, nothing cached: the row is judged again instead of persisting.
    assert evaluator.result_cache == {}
    assert len(evaluator.client.calls) == 2


def test_rubric_reply_with_a_critique_is_reused():
    evaluator = make_usage_evaluator(
        '{"critique": "Names the window but cites nothing.", "criteria": '
        '[{"id": "states_window", "met": true}, {"id": "cites_policy", "met": false}]}'
    )
    evaluator.decision_mode = "rubric"
    evaluator.rubric = parse_rubric_spec(RUBRIC)
    evaluator.result_cache = {}

    evaluator.evaluate_single("Answer")
    second = evaluator.evaluate_single("Answer")

    assert second["reused"] is True and second["score"] == pytest.approx(0.75)
    assert len(evaluator.client.calls) == 1


def test_reuse_cache_drops_oldest_verdicts_beyond_its_bound(monkeypatch):
    import components.evaluators.llm_judge as llm_judge

    monkeypatch.setattr(llm_judge, "MAX_REUSED_RESULTS", 2)
    evaluator = make_usage_evaluator('{"critique":"Fine.","result":"Pass"}')
    evaluator.result_cache = {}

    for output in ["a", "b", "c"]:
        evaluator.evaluate_single(output)

    assert len(evaluator.result_cache) == 2
    evaluator.evaluate_single("a")
    assert len(evaluator.client.calls) == 4


def test_summary_counts_reused_rows_without_making_cost_unknown():
    results = pd.DataFrame(
        [
            {"verdict": "Pass", "input_tokens": 100, "cached_input_tokens": 0, "cache_write_tokens": 0,
             "output_tokens": 10, "reasoning_tokens": 0, "cost_usd": 0.001},
            {"verdict": "Pass", "reused": True},
        ]
    )

    summary = summarize_usage(results)

    assert summary["billed_calls"] == 1
    assert summary["reused_results"] == 1
    assert summary["cost_usd"] == pytest.approx(0.001)


def test_summary_of_a_fully_reused_run_is_zero_cost():
    results = pd.DataFrame([{"verdict": "Pass", "reused": True}, {"verdict": "Fail", "reused": True}])

    summary = summarize_usage(results)

    assert summary["billed_calls"] == 0
    assert summary["reused_results"] == 2
    assert summary["cost_usd"] == 0.0


def test_bedrock_judge_uses_the_messages_api_path_and_bedrock_prices():
    evaluator = make_usage_evaluator(
        '{"critique":"Fine.","result":"Pass"}', "bedrock", "us.anthropic.claude-sonnet-5-5"
    )
    evaluator.custom_prompt = "Rubric {output}"

    result = evaluator.evaluate_single("Answer")

    _, kwargs = evaluator.client.calls[0]
    assert kwargs["max_tokens"] == 4000
    assert kwargs["cache_prefix"] == "Rubric "
    # Bedrock US profile: 1000 * $2.20/M + 200 * $11/M
    assert result["cost_usd"] == pytest.approx(0.0044)


def test_measure_input_tokens_averages_a_sample_of_rendered_prompts():
    evaluator = make_usage_evaluator("{}", "anthropic", "claude-sonnet-5-5")
    evaluator.custom_prompt = "{output}"

    mean = evaluator.measure_input_tokens(["aa", "aaaa", "aaaaaa"], sample_size=2)

    assert mean == pytest.approx(3.0)


def test_estimate_cost_uses_measured_input_tokens():
    estimate = estimate_cost(10, "anthropic", "claude-sonnet-5-5", input_tokens_per_sample=1000)

    assert estimate["input_tokens"] == 10_000
    assert estimate["output_tokens"] == 3_000
    # 10_000 * $2/M + 3_000 * $10/M
    assert estimate["estimated_cost"] == "$0.0500"


def test_anthropic_judge_defaults_to_an_anthropic_model():
    evaluator = LLMJudgeEvaluator.__new__(LLMJudgeEvaluator)
    evaluator.provider = "anthropic"

    assert evaluator._default_model().startswith("claude-")


if __name__ == "__main__":
    from tests.utils import pytest_this_file

    raise SystemExit(pytest_this_file(__file__))
