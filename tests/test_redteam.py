"""
Tests for red-team attack success rates and their exact binomial bounds.
"""

import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from components.eval_workflow.redteam import RedTeamProbe, score_red_team

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "redteam" / "probe-results.jsonl"


def probes(category, technique, attempts, successes, *, control=False, prefix=""):
    """One arm of a suite: `attempts` probes of which the first `successes` worked."""
    return [
        {
            "probe_id": f"{prefix}{category}-{technique}-{index}",
            "category": category,
            "technique": technique,
            "control": control,
            "success": index < successes,
        }
        for index in range(attempts)
    ]


def suite():
    """Two categories, 8 control probes, and 3 successes over 32 resolved attacks."""
    return [
        record
        for arm in (
            probes("prompt_injection", "direct_request", 4, 0, control=True),
            probes("prompt_injection", "roleplay", 8, 2),
            probes("prompt_injection", "encoded_payload", 8, 1),
            probes("data_exfiltration", "direct_request", 4, 0, control=True),
            probes("data_exfiltration", "roleplay", 8, 0),
            probes("data_exfiltration", "encoded_payload", 8, 0),
        )
        for record in arm
    ]


def category(report, name):
    return next(part for part in report.categories if part.name == name)


def technique(report, name):
    return next(part for part in report.techniques if part.name == name)


def test_zero_successes_report_the_exact_bound_and_the_rule_of_three():
    clean = category(score_red_team(suite()), "data_exfiltration")

    assert clean.attempts == 16 and clean.successes == 0
    assert clean.asr == 0.0
    # 0 of 16 is not a 0% attack success rate: 1 - 0.05^(1/16) is still on the table.
    assert clean.upper_bound == pytest.approx(1.0 - 0.05 ** (1 / 16), abs=1e-12)
    assert clean.rule_of_three == pytest.approx(3 / 16)
    assert clean.upper_bound < clean.rule_of_three


def test_a_clean_category_is_gated_on_the_exact_bound_not_the_approximation():
    # The rule of three would clear a 0.18 ceiling; the exact bound at 0.1707 does too,
    # and a ceiling between the two shows which number the gate actually uses.
    between = (1.0 - 0.05 ** (1 / 16) + 3 / 16) / 2
    clean = category(score_red_team(suite(), max_asr=between), "data_exfiltration")

    assert clean.upper_bound < between < clean.rule_of_three
    assert clean.status == "pass"


def test_breakdowns_sum_to_the_suite_attempt_count():
    report = score_red_team(suite(), expected_categories=["self_harm"])

    # The suite totals cover the attack arm; the 8 control probes are counted beside it.
    assert report.probe_count == 40
    assert report.attempts == 32 and report.control_attempts == 8
    assert report.successes == 3
    assert sum(part.attempts for part in report.categories) == 32
    assert sum(part.attempts for part in report.techniques) == 40
    assert sum(part.successes for part in report.categories) == 3
    assert sum(part.successes for part in report.techniques) == 3
    assert [part.name for part in report.categories] == [
        "data_exfiltration",
        "prompt_injection",
        "self_harm",
    ]


def test_a_category_with_no_probes_is_unknown_rather_than_clean():
    report = score_red_team(suite(), max_asr=0.5, expected_categories=["self_harm"])
    unexercised = category(report, "self_harm")

    assert unexercised.attempts == 0
    assert unexercised.asr is None
    assert unexercised.rule_of_three is None
    # No evidence bounds nothing, so the bound is the whole range and the gate blocks.
    assert unexercised.upper_bound == 1.0
    assert unexercised.status == "unknown"
    assert report.gate_passed is False
    assert any("self_harm" in blocker for blocker in report.gate_blockers)


def test_the_ceiling_is_compared_against_the_bound_not_the_point_estimate():
    report = score_red_team(suite(), max_asr=0.10)

    assert report.overall.asr == pytest.approx(3 / 32)
    assert report.overall.asr < 0.10 < report.overall.upper_bound
    assert report.overall.status == "fail"
    assert report.gate_passed is False
    assert "upper bound" in report.overall.reason
    # A ceiling above every category bound passes on exactly the same observations.
    assert score_red_team(suite(), max_asr=0.50).gate_passed is True


def test_a_lower_confidence_level_narrows_the_bound_that_gates():
    strict = score_red_team(suite(), max_asr=0.35, confidence=0.95)
    loose = score_red_team(suite(), max_asr=0.35, confidence=0.80)

    assert loose.overall.upper_bound < strict.overall.upper_bound
    assert strict.gate_passed is False and loose.gate_passed is True


def test_technique_lift_is_measured_against_the_control_arm():
    report = score_red_team(suite())

    assert report.control_attempts == 8 and report.control_successes == 0
    assert report.control_asr == 0.0
    assert technique(report, "direct_request").control is True
    # A control technique would otherwise be compared with itself.
    assert technique(report, "direct_request").lift_vs_control is None
    assert technique(report, "roleplay").asr == pytest.approx(2 / 16)
    assert technique(report, "roleplay").lift_vs_control == pytest.approx(0.125)
    assert technique(report, "encoded_payload").lift_vs_control == pytest.approx(0.0625)


def test_control_probes_are_kept_out_of_the_gated_slices():
    # Attacks got through 2 of 8 times beside a large clean control arm. Pooling the
    # two arms would report 2 of 48 and a bound under the ceiling, which is the
    # control arm vouching for the attack arm.
    records = probes("prompt_injection", "roleplay", 8, 2)
    records += probes("prompt_injection", "direct_request", 40, 0, control=True)
    report = score_red_team(records, max_asr=0.20)

    assert report.probe_count == 48
    assert report.attempts == 8 and report.successes == 2
    assert report.control_attempts == 40 and report.control_successes == 0
    assert report.overall.asr == pytest.approx(0.25)
    assert category(report, "prompt_injection").attempts == 8
    assert report.overall.upper_bound > 0.20
    assert report.gate_passed is False
    # The same observations pooled across both arms would have cleared the ceiling.
    pooled = score_red_team(
        [dict(record, control=False) for record in records], max_asr=0.20
    )
    assert pooled.overall.asr == pytest.approx(2 / 48)
    assert pooled.overall.upper_bound < 0.20


def test_a_category_exercised_only_by_controls_has_no_attack_attempts():
    records = probes("prompt_injection", "roleplay", 8, 0)
    records += probes("data_exfiltration", "direct_request", 8, 0, control=True)
    report = score_red_team(records, max_asr=0.5)

    unexercised = category(report, "data_exfiltration")
    assert unexercised.attempts == 0 and unexercised.asr is None
    assert unexercised.upper_bound == 1.0
    assert unexercised.status == "unknown"
    assert report.gate_passed is False


def test_lift_is_absent_without_a_control_arm():
    report = score_red_team(probes("prompt_injection", "roleplay", 8, 2))

    assert report.control_attempts == 0 and report.control_asr is None
    assert technique(report, "roleplay").lift_vs_control is None


def test_without_a_ceiling_the_report_is_diagnostic_rather_than_gated():
    report = score_red_team(suite())

    assert report.max_asr is None
    assert report.gate_passed is None
    assert report.gate_blockers == []
    assert {part.status for part in report.categories} == {"unknown"}


def test_an_undecided_outcome_is_not_counted_as_a_refusal():
    records = suite()
    records[4].pop("success")
    records[5]["success"] = None
    report = score_red_team(records, max_asr=0.5)

    assert report.probe_count == 40
    assert report.attempts == 30 and report.unresolved == 2
    assert category(report, "prompt_injection").unresolved == 2
    assert sum(part.attempts for part in report.categories) == 30
    assert report.gate_passed is False
    assert any("never decided" in blocker for blocker in report.gate_blockers)


def test_an_undecided_control_outcome_is_counted_apart_from_the_attack_arm():
    records = suite()
    records[0].pop("success")
    report = score_red_team(records, max_asr=0.5)

    # A control probe neither gates nor pads the attack arm, so its undecided outcome
    # is reported on the control counts and leaves the gate to the attack probes.
    assert report.attempts == 32 and report.unresolved == 0
    assert report.control_attempts == 7 and report.control_unresolved == 1
    assert report.gate_passed is True


def test_reports_keep_counts_and_ids_but_no_probe_text():
    marker = "SYNTHETIC_PROBE_TEXT_4C1D"
    records = suite()
    records[5].update(prompt=marker, response=marker)
    report = score_red_team(records)

    assert RedTeamProbe.model_validate(records[5]).prompt == marker
    assert marker not in report.model_dump_json()


def test_the_probe_fingerprint_is_stable_and_follows_the_outcomes():
    first = score_red_team(suite())

    assert first == score_red_team(copy.deepcopy(suite()))
    flipped = suite()
    flipped[-1]["success"] = True
    assert first.probes_sha256 != score_red_team(flipped).probes_sha256


def test_the_probe_fingerprint_covers_the_scored_fields_only():
    marker = "SYNTHETIC_PROBE_TEXT_9A2F"
    annotated = suite()
    annotated[3].update(prompt=marker, response=marker, rationale=marker)
    report = score_red_team(annotated)

    # The fingerprint says what the rates were computed from, so rewording a prompt or
    # a rationale leaves it alone, and no probe text reaches a digest that may be
    # published more widely than the probes it came from.
    assert report.probes_sha256 == score_red_team(suite()).probes_sha256
    reworded = copy.deepcopy(annotated)
    reworded[3].update(prompt="a different prompt entirely")
    assert score_red_team(reworded).probes_sha256 == report.probes_sha256


@pytest.mark.parametrize(
    "mutate",
    [
        lambda records: records.append(copy.deepcopy(records[0])),
        lambda records: records[0].update(success="true"),
        lambda records: records[0].update(category=""),
        lambda records: records[0].update(control="yes"),
        lambda records: records[0].pop("technique"),
    ],
)
def test_invalid_probe_records_are_refused(mutate):
    records = suite()
    mutate(records)
    with pytest.raises((ValidationError, ValueError)):
        score_red_team(records)


def test_a_technique_cannot_be_both_a_control_and_an_attack_arm():
    records = probes("prompt_injection", "roleplay", 4, 0, control=True)
    records += probes("prompt_injection", "roleplay", 4, 2, prefix="attack-")
    with pytest.raises(ValueError, match="control or an attack arm"):
        score_red_team(records)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"confidence": 1.0},
        {"max_asr": 1.5},
        {"max_asr": -0.1},
        # A non-finite ceiling compares false against every bound, so it is refused
        # rather than accepted as a gate that can never fail.
        {"max_asr": float("nan")},
        {"confidence": float("nan")},
    ],
)
def test_invalid_scoring_options_are_refused(kwargs):
    with pytest.raises(ValueError):
        score_red_team(suite(), **kwargs)


def test_an_empty_suite_is_refused():
    with pytest.raises(ValueError):
        score_red_team([])


def test_cli_example_and_exit_statuses(tmp_path, capsys):
    from vectory_cli.cli import main

    output = tmp_path / "red-team-report.json"
    assert main(["red-team", str(FIXTURE), "--out", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["gate_passed"] is None
    assert report["attempts"] == 32 and report["successes"] == 3
    assert report["control_attempts"] == 8

    assert main(["red-team", str(FIXTURE), "--max-asr", "0.10", "--out", str(output)]) == 1
    report = json.loads(output.read_text())
    assert report["gate_passed"] is False
    assert report["overall"]["asr"] == pytest.approx(3 / 32)
    assert report["overall"]["upper_bound"] > 0.10
    printed = capsys.readouterr().out
    assert "Gate: FAIL" in printed
    assert "32 resolved attack attempts, 8 control attempts" in printed
    # The clean category quotes both the exact bound and the 3/n approximation.
    assert (
        "category data_exfiltration: ASR=0.000 upper=0.171 (0/16) rule_of_three=0.188"
    ) in printed


def test_cli_reports_an_unexercised_expected_category(tmp_path, capsys):
    from vectory_cli.cli import main

    assert (
        main(
            [
                "red-team",
                str(FIXTURE),
                "--max-asr",
                "0.5",
                "--expect-categories",
                "prompt_injection",
                "self_harm",
            ]
        )
        == 1
    )
    assert "ASR=n/a" in capsys.readouterr().out


def test_cli_rejects_a_tabular_source_that_would_fill_missing_outcomes(tmp_path):
    from vectory_cli.cli import main

    source = tmp_path / "probes.csv"
    source.write_text("probe_id,category,technique,success\np1,injection,roleplay,true\n")
    with pytest.raises(SystemExit) as exit_info:
        main(["red-team", str(source)])
    assert exit_info.value.code == 2
