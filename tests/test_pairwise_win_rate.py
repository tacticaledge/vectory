"""
Tests for length-controlled win rates over recorded pairwise judge preferences.
"""

import json
from math import exp, isfinite
from pathlib import Path
from random import Random

import pytest

from components.evaluators.pairwise import (
    PairwiseComparison,
    length_controlled_win_rate,
    normalize_preference,
    parse_comparisons,
)


EXAMPLE_COMPARISONS = (
    Path(__file__).resolve().parents[1] / "data" / "pairwise" / "example_comparisons.jsonl"
)
BASELINE_LENGTH = 400


def length_only_preferences(seed: int = 11, items: int = 250) -> list[dict]:
    """Verdicts that depend on length alone: the longer answer wins 9 times in 10.

    Both systems are judged by the same rule, so neither deserves a win rate above
    0.5; one of them simply answers at greater length and collects the bias. The
    length gaps straddle equal length in both systems, so the controlled rate is an
    interpolation rather than an extrapolation.
    """

    rng = Random(seed)
    records = []
    for item in range(items):
        for system, low, high in (("verbose", -0.8, 1.2), ("terse", -1.2, 0.8)):
            gap = rng.uniform(low, high)
            candidate_length = BASELINE_LENGTH * exp(gap)
            longer_wins = rng.random() < 0.9
            longer = candidate_length > BASELINE_LENGTH
            records.append(
                {
                    "system": system,
                    "preference": 1.0 if longer == longer_wins else 0.0,
                    "candidate_length": candidate_length,
                    "baseline_length": BASELINE_LENGTH,
                    "item_id": f"q{item}",
                }
            )
    return records


def quality_only_preferences(seed: int = 5, items: int = 250) -> list[dict]:
    """Verdicts that ignore length: each system wins at a fixed rate on any length."""

    rng = Random(seed)
    records = []
    for item in range(items):
        for system, win_rate in (("stronger", 0.65), ("weaker", 0.35)):
            records.append(
                {
                    "system": system,
                    "preference": 1.0 if rng.random() < win_rate else 0.0,
                    "candidate_length": BASELINE_LENGTH * exp(rng.uniform(-1.0, 1.0)),
                    "baseline_length": BASELINE_LENGTH,
                    "item_id": f"q{item}",
                }
            )
    return records


def repeated_verdicts(
    repeats: int, *, item_ids: bool, seed: int = 7, items: int = 40
) -> list[dict]:
    """Each item judged `repeats` times, with the same verdict every time.

    Rejudging one item cannot add independent evidence, so the repeats carry the
    correlation that interval widths have to account for.
    """

    rng = Random(seed)
    records = []
    for item in range(items):
        gap = rng.uniform(-1.0, 1.0)
        longer_wins = rng.random() < 0.9
        for _ in range(repeats):
            records.append(
                {
                    "system": "verbose",
                    "preference": 1.0 if (gap > 0.0) == longer_wins else 0.0,
                    "candidate_length": BASELINE_LENGTH * exp(gap),
                    "baseline_length": BASELINE_LENGTH,
                    "item_id": f"q{item}" if item_ids else None,
                }
            )
    return records


def separable_preferences() -> list[dict]:
    """Verdicts the length term explains perfectly: longer always wins, shorter never."""

    return [
        {
            "system": "verbose",
            "preference": 1.0 if index % 2 else 0.0,
            "candidate_length": BASELINE_LENGTH * (2.0 if index % 2 else 0.5),
            "baseline_length": BASELINE_LENGTH,
        }
        for index in range(40)
    ]


def test_length_bias_does_not_count_as_a_win_for_the_verbose_system():
    report = length_controlled_win_rate(length_only_preferences())
    rates = {system.system: system for system in report.systems}

    # The raw rates reward the system that answered at greater length.
    assert rates["verbose"].raw_win_rate > 0.58
    assert rates["verbose"].raw_win_rate - rates["terse"].raw_win_rate > 0.15
    # Controlling for length leaves both systems where they belong, at an even match.
    for system in report.systems:
        assert abs(system.length_controlled_win_rate - 0.5) < 0.05
    assert rates["verbose"].length_controlled_delta < -0.05
    assert rates["terse"].length_controlled_delta > 0.05
    assert report.length_bias.low > 0.0
    assert report.converged


def test_zero_length_effect_leaves_the_interval_around_zero():
    report = length_controlled_win_rate(quality_only_preferences())
    rates = {system.system: system for system in report.systems}

    assert report.length_bias.low < 0.0 < report.length_bias.high
    assert report.length_bias.confidence == 0.95
    assert report.length_bias.method == "wald-clustered"
    for name, expected in (("stronger", 0.65), ("weaker", 0.35)):
        assert abs(rates[name].length_controlled_win_rate - expected) < 0.05
        assert abs(rates[name].length_controlled_delta) < 0.03


def test_repeated_judgments_of_one_item_are_not_counted_as_independent():
    clustered = length_controlled_win_rate(repeated_verdicts(4, item_ids=True))
    rowwise = length_controlled_win_rate(repeated_verdicts(4, item_ids=False))

    # The same verdicts either way: the item ids change the uncertainty, not the fit.
    assert clustered.length_bias.point == pytest.approx(rowwise.length_bias.point)
    assert (clustered.length_bias.clusters, clustered.length_bias.observations) == (40, 160)
    assert clustered.length_bias.method == "wald-clustered"
    assert rowwise.length_bias.clusters == 160
    assert rowwise.length_bias.method == "wald"
    assert clustered.length_bias.width > 1.5 * rowwise.length_bias.width
    interval = clustered.systems[0].length_controlled_interval
    assert (interval.clusters, interval.observations) == (40, 160)
    assert interval.method == "wald-clustered"
    assert interval.width > rowwise.systems[0].length_controlled_interval.width


def test_one_verdict_per_item_counts_every_comparison_as_its_own_cluster():
    report = length_controlled_win_rate(repeated_verdicts(1, item_ids=True))

    assert (report.length_bias.clusters, report.length_bias.observations) == (40, 40)
    assert report.length_bias.method == "wald"


def test_too_few_items_to_cluster_report_model_based_bounds_over_rows():
    # Two items and two coefficients: the clustered estimate has too little rank to
    # invert, so the bounds stay model-based. They rest on rows, so they say so
    # instead of carrying an item count that implies the correlation was accounted
    # for; the report still records the two items that were judged.
    report = length_controlled_win_rate(repeated_verdicts(6, item_ids=True, items=2))

    assert report.items == 2
    assert report.length_bias.method == "wald"
    assert (report.length_bias.clusters, report.length_bias.observations) == (12, 12)
    assert isfinite(report.length_bias.width) and report.length_bias.width > 0.0
    interval = report.systems[0].length_controlled_interval
    assert interval.method == "wald"
    assert (interval.clusters, interval.observations) == (12, 12)


def test_separable_preferences_stay_finite_instead_of_diverging():
    report = length_controlled_win_rate(separable_preferences())

    # Unpenalized, the length coefficient would run to infinity on these verdicts.
    # The ridge keeps it finite, and the wide interval shows how little the data pins
    # it down rather than presenting the bound as a confident estimate.
    assert isfinite(report.length_bias.point) and abs(report.length_bias.point) < 25.0
    assert report.length_bias.width > 10.0
    assert 0.0 < report.systems[0].length_controlled_win_rate < 1.0


def test_an_unfinished_fit_is_reported_rather_than_quoted_as_converged():
    capped = length_controlled_win_rate(separable_preferences(), ridge=1e-9, max_iterations=3)

    assert capped.converged is False
    assert capped.iterations == 3
    assert isfinite(capped.length_bias.point) and isfinite(capped.length_bias.high)


def test_report_carries_raw_controlled_and_delta_at_both_levels():
    report = length_controlled_win_rate(length_only_preferences(items=20))
    payload = json.loads(report.model_dump_json())

    assert payload["schema_version"] == "1.0"
    assert payload["comparisons"] == 40 and payload["items"] == 20
    assert payload["length_controlled_delta"] == pytest.approx(
        payload["length_controlled_win_rate"] - payload["raw_win_rate"]
    )
    for system in payload["systems"]:
        assert system["length_controlled_delta"] == pytest.approx(
            system["length_controlled_win_rate"] - system["raw_win_rate"]
        )
    # Systems are ordered by controlled win rate, so the report reads as a ranking.
    assert payload["systems"] == sorted(
        payload["systems"], key=lambda system: -system["length_controlled_win_rate"]
    )


def test_pooled_rates_weight_each_system_by_its_comparisons():
    records = length_only_preferences(items=30)
    report = length_controlled_win_rate(records)

    assert report.raw_win_rate == pytest.approx(
        sum(record["preference"] for record in records) / len(records)
    )
    assert report.length_controlled_win_rate == pytest.approx(
        sum(
            system.length_controlled_win_rate * system.comparisons for system in report.systems
        )
        / report.comparisons
    )


def test_ties_count_as_half_a_win_on_both_sides():
    records = [
        {"system": "a", "preference": "tie", "candidate_length": 200, "baseline_length": 100},
        {"system": "a", "preference": "tie", "candidate_length": 100, "baseline_length": 200},
    ]
    report = length_controlled_win_rate(records)

    assert report.ties == 2
    assert report.raw_win_rate == 0.5
    assert report.systems[0].ties == 2


@pytest.mark.parametrize(
    "value,expected",
    [
        ("candidate", 1.0),
        ("Baseline", 0.0),
        (" TIE ", 0.5),
        (True, 1.0),
        (0, 0.0),
        (0.5, 0.5),
        ("1", 1.0),
    ],
)
def test_recorded_preference_labels(value, expected):
    assert normalize_preference(value) == expected


@pytest.mark.parametrize("value", ["winner", "", None, 2, 0.7, float("nan")])
def test_unusable_preferences_are_refused(value):
    with pytest.raises(ValueError):
        normalize_preference(value)


def test_equal_length_pairs_cannot_be_length_controlled():
    records = [
        {"system": "a", "preference": 1.0, "candidate_length": 100, "baseline_length": 100},
        {"system": "b", "preference": 0.0, "candidate_length": 250, "baseline_length": 250},
    ]
    with pytest.raises(ValueError, match="differ in length"):
        length_controlled_win_rate(records)


@pytest.mark.parametrize(
    "ratios",
    [
        # One system, always answering at twice the baseline length.
        {"a": 2.0},
        # Two systems, each at its own fixed ratio: still a per-system constant.
        {"a": 2.0, "b": 0.5},
    ],
)
def test_a_fixed_length_ratio_per_system_cannot_be_length_controlled(ratios):
    # With no variation inside any system, the length coefficient and the intercepts
    # explain the same thing: the ridge penalty alone would decide how much of each
    # margin to call length, so there is no equal-length counterfactual to report.
    records = [
        {
            "system": system,
            "preference": 1.0 if index % 4 else 0.0,
            "candidate_length": BASELINE_LENGTH * ratio,
            "baseline_length": BASELINE_LENGTH,
            "item_id": f"q{index}",
        }
        for system, ratio in ratios.items()
        for index in range(12)
    ]
    with pytest.raises(ValueError, match="more than one length ratio"):
        length_controlled_win_rate(records)


def test_one_length_ratio_reached_at_different_lengths_is_still_one_ratio():
    # Every pair doubles the baseline, measured at lengths whose log ratios differ by
    # floating-point rounding alone. Treating that as variation would read the rounding
    # as evidence about length and report a ridge-determined rate as a controlled one.
    records = [
        {
            "system": "a",
            "preference": 1.0 if index % 4 else 0.0,
            "candidate_length": 200.0 * 2**index,
            "baseline_length": 100.0 * 2**index,
            "item_id": f"q{index}",
        }
        for index in range(12)
    ]
    with pytest.raises(ValueError, match="more than one length ratio"):
        length_controlled_win_rate(records)


def test_one_system_at_a_fixed_ratio_is_extrapolated_from_a_system_that_varies():
    # Both systems are judged on length alone, but "fixed" always answers at twice the
    # baseline length, so its own verdicts cannot separate length from quality. The
    # shared length coefficient is still identified by "varied", so the fit runs and
    # reaches "fixed" by extrapolating that coefficient rather than by letting the
    # ridge penalty keep its raw margin.
    rng = Random(3)
    records = []
    for item in range(150):
        longer_wins = rng.random() < 0.8
        records.append(
            {
                "system": "fixed",
                "preference": 1.0 if longer_wins else 0.0,
                "candidate_length": BASELINE_LENGTH * 2.0,
                "baseline_length": BASELINE_LENGTH,
                "item_id": f"q{item}",
            }
        )
        gap = rng.uniform(-1.0, 1.0)
        records.append(
            {
                "system": "varied",
                "preference": 1.0 if (gap > 0.0) == (rng.random() < 0.8) else 0.0,
                "candidate_length": BASELINE_LENGTH * exp(gap),
                "baseline_length": BASELINE_LENGTH,
                "item_id": f"q{item}",
            }
        )
    report = length_controlled_win_rate(records)
    rates = {system.system: system for system in report.systems}

    assert report.converged
    assert report.length_bias.low > 0.0
    assert rates["fixed"].raw_win_rate > 0.7
    # Neither system deserves better than an even match once length is held fixed.
    assert abs(rates["fixed"].length_controlled_win_rate - 0.5) < 0.15
    assert rates["fixed"].length_controlled_delta < -0.15
    assert rates["fixed"].length_controlled_interval.low < 0.5 < (
        rates["fixed"].length_controlled_interval.high
    )


@pytest.mark.parametrize(
    "records,arguments",
    [
        ([], {}),
        ([{"system": "a", "preference": 1.0, "candidate_length": 2, "baseline_length": 1}], {}),
        (
            [
                {"system": "a", "preference": 1.0, "candidate_length": 2, "baseline_length": 1},
                {"system": "a", "preference": 0.0, "candidate_length": 1, "baseline_length": 2},
            ],
            {"ridge": 0.0},
        ),
        (
            [
                {"system": "a", "preference": 1.0, "candidate_length": 2, "baseline_length": 1},
                {"system": "a", "preference": 0.0, "candidate_length": 1, "baseline_length": 2},
            ],
            {"max_iterations": 0},
        ),
    ],
)
def test_unusable_fit_inputs_are_refused(records, arguments):
    with pytest.raises(ValueError):
        length_controlled_win_rate(records, **arguments)


def test_padded_identifiers_name_one_system_and_one_item():
    records = [
        {"system": " verbose ", "preference": 1.0, "candidate": "aaaa", "baseline": "b", "id": "q1"},
        {"system": "verbose", "preference": 0.0, "candidate": "a", "baseline": "bbbb", "id": " q1 "},
    ]
    comparisons = parse_comparisons(
        records, candidate_column="candidate", baseline_column="baseline", item_column="id"
    )
    report = length_controlled_win_rate(comparisons)

    assert {comparison.system for comparison in comparisons} == {"verbose"}
    assert {comparison.item_id for comparison in comparisons} == {"q1"}
    # One system with one intercept, and both verdicts in the same item cluster.
    assert len(report.systems) == 1 and report.items == 1
    # One item cannot support a clustered covariance, so the bounds are model-based
    # over the two rows and are labelled as such.
    assert report.length_bias.method == "wald"
    assert (report.length_bias.clusters, report.length_bias.observations) == (2, 2)


@pytest.mark.parametrize(
    "update",
    [
        {"candidate_length": 0},
        {"baseline_length": -5},
        {"candidate_length": "1200"},
        {"candidate_length": True},
        {"candidate_length": float("inf")},
        {"system": ""},
        {"system": "   "},
    ],
)
def test_unusable_comparisons_are_refused(update):
    record = {"system": "a", "preference": 1.0, "candidate_length": 200, "baseline_length": 100}
    with pytest.raises(ValueError):
        PairwiseComparison.model_validate({**record, **update})


def test_parse_comparisons_measures_response_characters():
    comparisons = parse_comparisons(
        [
            {
                "id": "q1",
                "system": "verbose",
                "verdict": "candidate",
                "candidate": "A much longer answer.",
                "baseline": "Short.",
            }
        ],
        preference_column="verdict",
        candidate_column="candidate",
        baseline_column="baseline",
        item_column="id",
    )

    assert comparisons[0].candidate_length == 21
    assert comparisons[0].baseline_length == 6
    assert comparisons[0].preference == 1.0
    assert comparisons[0].item_id == "q1"


def test_parse_comparisons_accepts_recorded_lengths():
    comparisons = parse_comparisons(
        [{"system": "verbose", "preference": 1, "candidate_chars": 1200, "baseline_chars": 400}],
        candidate_length_column="candidate_chars",
        baseline_length_column="baseline_chars",
    )

    assert comparisons[0].candidate_length == 1200
    assert comparisons[0].item_id is None


@pytest.mark.parametrize(
    "record,arguments",
    [
        ({"preference": "candidate", "candidate_response": "a", "baseline_response": "b"}, {}),
        ({"system": "a", "candidate_response": "a", "baseline_response": "b"}, {}),
        ({"system": "a", "preference": "candidate", "baseline_response": "b"}, {}),
        ({"system": "a", "preference": "candidate", "candidate_response": " ", "baseline_response": "b"}, {}),
        (
            {"system": "a", "preference": "candidate", "candidate_response": "a", "baseline_response": "b"},
            {"candidate_length_column": "candidate_chars"},
        ),
    ],
)
def test_parse_comparisons_names_the_unusable_row(record, arguments):
    with pytest.raises(ValueError):
        parse_comparisons([record], **arguments)


def test_recorded_example_verdicts_show_the_verbose_margin_is_length():
    records = [
        json.loads(line)
        for line in EXAMPLE_COMPARISONS.read_text(encoding="utf-8").splitlines()
    ]
    report = length_controlled_win_rate(parse_comparisons(records, item_column="item_id"))
    rates = {system.system: system for system in report.systems}

    assert report.comparisons == len(records) and report.items == 12
    # Both systems answered every item, so the bounds rest on 12 items, not 24 rows.
    assert (report.length_bias.clusters, report.length_bias.observations) == (12, 24)
    assert report.length_bias.method == "wald-clustered"
    assert rates["verbose-draft"].raw_win_rate > 0.7
    assert rates["verbose-draft"].length_controlled_delta < -0.1
    assert report.length_bias.point > 0.0
    assert report.converged


@pytest.mark.parametrize("ridge", [float("nan"), float("inf"), float("-inf")])
def test_ridge_must_be_finite(ridge):
    with pytest.raises(ValueError, match="Ridge"):
        length_controlled_win_rate(separable_preferences(), ridge=ridge)


@pytest.mark.parametrize("fields", [{}, {"id": None}, {"id": "  "}, {"id": float("nan")}, {"id": []}])
def test_requested_clustering_requires_complete_ids(fields):
    row = {"system": "a", "preference": 1, "candidate_response": "ab", "baseline_response": "c"}
    with pytest.raises(ValueError, match="item id"):
        parse_comparisons([{**row, "id": "q1"}, {**row, **fields}], item_column="id")


def test_direct_fit_rejects_partially_identified_rows():
    rows = repeated_verdicts(2, item_ids=True)
    rows[0]["item_id"] = None
    with pytest.raises(ValueError, match="every comparison"):
        length_controlled_win_rate(rows)


def test_numeric_item_and_string_item_are_distinct_clusters():
    row = {"system": "a", "preference": 1, "candidate_response": "ab", "baseline_response": "c"}
    rows = [{**row, "id": 1}, {**row, "id": "1", "candidate_response": "abc"}]
    assert length_controlled_win_rate(parse_comparisons(rows, item_column="id")).items == 2
