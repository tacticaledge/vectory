"""
Tests for inter-annotator agreement and the `vectory agreement` command.

The kappa cases are published worked examples from the Wikipedia articles on Cohen's
kappa and Fleiss' kappa, with the arithmetic repeated in the comments, so a change in
the implementation has to agree with the definitions rather than with itself.
"""

import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from pydantic import ValidationError

from components.eval_workflow.agreement import (
    cohens_kappa,
    fleiss_kappa,
    interpret_kappa,
    normalize_annotation_label,
    percent_agreement,
    recommends_rubric_revision,
    summarize_agreement,
    unanimous_rate,
)
from components.eval_workflow.schemas import AnnotatorDisagreement
from vectory_cli.cli import main

EXAMPLE_ANNOTATIONS = (
    Path(__file__).resolve().parents[1] / "data" / "agreement" / "example_annotations.jsonl"
)


def labels_from_table(counts_by_item, categories):
    """Expand a Fleiss count table into one label list per item."""
    return [
        [category for category, count in zip(categories, counts) for _ in range(count)]
        for counts in counts_by_item
    ]


def two_rater_labels(both_yes, first_yes, second_yes, both_no):
    """Expand a 2x2 contingency table into the two annotators' label sequences."""
    pairs = (
        [("yes", "yes")] * both_yes
        + [("yes", "no")] * first_yes
        + [("no", "yes")] * second_yes
        + [("no", "no")] * both_no
    )
    return [first for first, _ in pairs], [second for _, second in pairs]


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


class TestCohensKappa:
    """Tests for two-annotator chance-corrected agreement."""

    def test_matches_the_published_worked_example(self):
        # 50 items: 20 both yes, 5 first only, 10 second only, 15 both no.
        # p_o = 35/50 = 0.70; p_e = (25/50)(30/50) + (25/50)(20/50) = 0.50; kappa = 0.40.
        first, second = two_rater_labels(20, 5, 10, 15)

        assert cohens_kappa(first, second) == pytest.approx(0.4)

    def test_matches_the_published_marginal_imbalance_examples(self):
        # Two tables with the same 60% observed agreement and different marginals.
        # 45/15/25/15: p_e = (60*70 + 40*30) / 100^2 = 0.54; kappa = 0.06/0.46 = 0.1304.
        balanced_first, balanced_second = two_rater_labels(45, 15, 25, 15)
        # 25/35/5/35: p_e = (60*30 + 40*70) / 100^2 = 0.46; kappa = 0.14/0.54 = 0.2593.
        skewed_first, skewed_second = two_rater_labels(25, 35, 5, 35)

        assert cohens_kappa(balanced_first, balanced_second) == pytest.approx(0.1304, abs=1e-4)
        assert cohens_kappa(skewed_first, skewed_second) == pytest.approx(0.2593, abs=1e-4)

    def test_perfect_agreement_over_two_categories_is_one(self):
        assert cohens_kappa(["pass", "fail", "pass"], ["pass", "fail", "pass"]) == 1.0

    def test_agreement_at_chance_is_zero(self):
        # Each annotator passes half the items and they coincide on half of them.
        first = ["pass", "pass", "fail", "fail"]
        second = ["pass", "fail", "pass", "fail"]

        assert cohens_kappa(first, second) == pytest.approx(0.0)

    def test_systematic_opposition_is_negative(self):
        assert cohens_kappa(["pass", "fail"], ["fail", "pass"]) == pytest.approx(-1.0)

    def test_a_single_used_category_leaves_kappa_undefined(self):
        # Expected agreement is 1, so kappa is 0/0: agreeing on one label everywhere is
        # no evidence of a shared standard and must not be reported as perfect.
        assert cohens_kappa(["pass", "pass"], ["pass", "pass"]) is None

    def test_opposing_constant_annotators_score_zero_rather_than_undefined(self):
        # Two labels are in play, so expected agreement is 0 rather than 1: the pair is
        # scored at chance instead of being reported as a single-label table.
        assert cohens_kappa(["pass"] * 5, ["fail"] * 5) == pytest.approx(0.0)

    def test_unequal_label_counts_are_refused(self):
        with pytest.raises(ValueError, match="same items"):
            cohens_kappa(["pass", "fail"], ["pass"])


class TestFleissKappa:
    """Tests for agreement among three or more annotators."""

    def test_matches_the_published_worked_example(self):
        # The published 10-subject, 14-rater, 5-category table:
        # P_bar = 0.378, P_e = 0.213, kappa = 0.165/0.787 = 0.210.
        ratings = labels_from_table(
            [
                (0, 0, 0, 0, 14),
                (0, 2, 6, 4, 2),
                (0, 0, 3, 5, 6),
                (0, 3, 9, 2, 0),
                (2, 2, 8, 1, 1),
                (7, 7, 0, 0, 0),
                (3, 2, 6, 3, 0),
                (2, 5, 3, 2, 2),
                (6, 5, 2, 1, 0),
                (0, 2, 2, 3, 7),
            ],
            ("1", "2", "3", "4", "5"),
        )

        assert percent_agreement(ratings) == pytest.approx(0.378, abs=1e-3)
        assert fleiss_kappa(ratings) == pytest.approx(0.210, abs=1e-3)

    def test_perfect_agreement_over_two_categories_is_one(self):
        assert fleiss_kappa([["pass"] * 3, ["fail"] * 3]) == 1.0

    def test_a_single_used_category_leaves_kappa_undefined(self):
        assert fleiss_kappa([["pass"] * 3, ["pass"] * 3]) is None

    def test_ragged_annotations_are_refused(self):
        # Kappa is defined for a fixed number of ratings per item, so an item one
        # annotator skipped cannot be scored beside the items all of them rated.
        with pytest.raises(ValueError, match="same number of annotations"):
            fleiss_kappa([["pass", "pass", "fail"], ["pass", "fail"]])

    def test_a_missing_label_is_refused(self):
        with pytest.raises(ValueError, match="missing at least one"):
            fleiss_kappa([["pass", "pass", "fail"], ["pass", None, "fail"]])


class TestPercentAgreement:
    """Tests for the uncorrected agreement rate."""

    def test_two_annotators_give_the_plain_agreement_fraction(self):
        assert percent_agreement([["pass", "pass"], ["pass", "fail"]]) == pytest.approx(0.5)

    def test_more_annotators_average_over_the_pairs(self):
        # Two of three pairs agree on the first item, all three on the second: (1/3 + 1)/2.
        ratings = [["pass", "pass", "fail"], ["fail", "fail", "fail"]]

        assert percent_agreement(ratings) == pytest.approx(2 / 3)
        assert unanimous_rate(ratings) == pytest.approx(0.5)


class TestLabelNormalization:
    """Tests for reading one annotator's label cell."""

    def test_case_and_whitespace_do_not_create_a_disagreement(self):
        assert normalize_annotation_label(" Pass ") == normalize_annotation_label("pass")

    def test_booleans_and_whole_floats_normalize_to_stable_categories(self):
        assert normalize_annotation_label(True) == "true"
        # A tabular round trip turns the rating 3 into 3.0.
        assert normalize_annotation_label(3.0) == normalize_annotation_label(3) == "3"

    def test_missing_cells_have_no_label(self):
        assert normalize_annotation_label(None) is None
        assert normalize_annotation_label(float("nan")) is None
        assert normalize_annotation_label("   ") is None


class TestInterpretKappa:
    """Tests for the Landis-Koch interpretation bands."""

    def test_bands_follow_the_published_thresholds(self):
        assert interpret_kappa(-0.1) == "poor"
        assert interpret_kappa(0.0) == interpret_kappa(0.20) == "slight"
        assert interpret_kappa(0.21) == interpret_kappa(0.40) == "fair"
        assert interpret_kappa(0.41) == interpret_kappa(0.60) == "moderate"
        assert interpret_kappa(0.61) == interpret_kappa(0.80) == "substantial"
        assert interpret_kappa(0.81) == interpret_kappa(1.0) == "almost perfect"

    def test_an_undefined_kappa_is_named_rather_than_scored(self):
        assert interpret_kappa(None) == "undefined"


class TestSummarizeAgreement:
    """Tests for the report built from one label column per annotator."""

    def test_two_annotators_report_cohens_kappa_and_their_disagreements(self):
        records = [
            {"id": "a", "rater_a": "pass", "rater_b": "pass"},
            {"id": "b", "rater_a": "pass", "rater_b": "fail"},
            {"id": "c", "rater_a": "fail", "rater_b": "fail"},
            {"id": "d", "rater_a": "fail", "rater_b": "pass"},
        ]

        report = summarize_agreement(records, ["rater_a", "rater_b"], id_column="id")

        assert report["kappa"]["statistic"] == "cohen"
        assert report["kappa"]["value"] == pytest.approx(0.0)
        assert report["percent_agreement"] == pytest.approx(0.5)
        assert [item["id"] for item in report["disagreements"]] == ["b", "d"]
        assert report["disagreements"][0]["labels"] == {"rater_a": "pass", "rater_b": "fail"}
        # Two annotators on two labels can never form a majority, so neither the label
        # nor a count of it is reported.
        assert report["disagreements"][0]["majority_label"] is None
        assert report["disagreements"][0]["majority_count"] is None
        assert report["pairwise"] == []

    def test_a_tied_plurality_reports_no_majority_label_and_no_count(self):
        records = [
            {"id": "a", "r1": "pass", "r2": "pass", "r3": "fail", "r4": "fail"},
            {"id": "b", "r1": "pass", "r2": "pass", "r3": "pass", "r4": "fail"},
        ]

        report = summarize_agreement(records, ["r1", "r2", "r3", "r4"], id_column="id")

        tied, plurality = report["disagreements"]
        # Two labels at two votes each: the first one counted is not a majority.
        assert tied["id"] == "a"
        assert tied["majority_label"] is None
        assert tied["majority_count"] is None
        assert (plurality["majority_label"], plurality["majority_count"]) == ("pass", 3)

    def test_three_annotators_report_fleiss_kappa_and_every_pair(self):
        records = [
            {"id": "a", "r1": "pass", "r2": "pass", "r3": "fail"},
            {"id": "b", "r1": "fail", "r2": "fail", "r3": "fail"},
        ]

        report = summarize_agreement(records, ["r1", "r2", "r3"], id_column="id")

        assert report["kappa"]["statistic"] == "fleiss"
        assert [pair["annotators"] for pair in report["pairwise"]] == [
            ["r1", "r2"],
            ["r1", "r3"],
            ["r2", "r3"],
        ]
        assert report["disagreements"][0]["majority_label"] == "pass"
        assert report["disagreements"][0]["majority_count"] == 2

    def test_rows_missing_an_annotator_label_stay_out_of_every_statistic(self):
        records = [
            {"id": "a", "r1": "pass", "r2": "pass"},
            {"id": "b", "r1": "fail", "r2": "fail"},
            {"id": "c", "r1": "pass", "r2": None},
        ]

        report = summarize_agreement(records, ["r1", "r2"], id_column="id")

        assert report["records"] == 3
        assert report["scored_records"] == 2
        assert report["incomplete_records"] == 1
        assert report["percent_agreement"] == 1.0
        assert report["kappa"]["items"] == 2

    def test_low_kappa_recommends_revising_the_rubric(self):
        # Chance-level agreement on balanced labels gives kappa 0.
        records = [
            {"r1": "pass", "r2": "pass"},
            {"r1": "pass", "r2": "fail"},
            {"r1": "fail", "r2": "pass"},
            {"r1": "fail", "r2": "fail"},
        ]

        report = summarize_agreement(records, ["r1", "r2"])

        assert report["minimum_kappa"] == 0.6
        assert report["rubric_revision_recommended"] is True
        assert "revise the rubric" in report["recommendation"]

    def test_kappa_at_the_threshold_does_not_recommend_revision(self):
        # 16 of 20 items agreed with balanced marginals: p_e = 0.5, kappa = 0.6.
        first = ["pass"] * 10 + ["fail"] * 10
        second = ["pass"] * 8 + ["fail"] * 2 + ["pass"] * 2 + ["fail"] * 8
        records = [{"r1": a, "r2": b} for a, b in zip(first, second)]

        report = summarize_agreement(records, ["r1", "r2"])

        assert report["kappa"]["value"] == pytest.approx(0.6)
        assert report["kappa"]["interpretation"] == "moderate"
        assert report["rubric_revision_recommended"] is False
        assert "reaches 0.60" in report["recommendation"]

    def test_an_undefined_kappa_recommends_revision_rather_than_perfect_agreement(self):
        records = [{"r1": "pass", "r2": "pass"}, {"r1": "pass", "r2": "pass"}]

        report = summarize_agreement(records, ["r1", "r2"])

        assert report["percent_agreement"] == 1.0
        assert report["kappa"]["value"] is None
        assert report["rubric_revision_recommended"] is True
        assert "undefined" in report["recommendation"]

    def test_opposing_constant_annotators_are_not_diagnosed_as_one_label(self):
        # Each annotator is constant but on a different label, so the table is not the
        # single-label one that leaves kappa undefined: it is scored, and at chance.
        records = [{"r1": "pass", "r2": "fail"} for _ in range(4)]

        report = summarize_agreement(records, ["r1", "r2"])

        assert report["labels"] == ["fail", "pass"]
        assert report["kappa"]["value"] == pytest.approx(0.0)
        assert report["rubric_revision_recommended"] is True
        assert "undefined" not in report["recommendation"]
        assert "single label" not in report["recommendation"]

    def test_a_column_no_record_carries_is_refused(self):
        with pytest.raises(ValueError, match="Missing annotator label columns: r3"):
            summarize_agreement([{"r1": "pass", "r2": "pass"}], ["r1", "r3"])

    def test_an_id_column_no_record_carries_is_refused(self):
        # Scoring it would declare that column while naming every disagreement null.
        records = [{"ticket": "t1", "r1": "pass", "r2": "fail"}]
        with pytest.raises(ValueError, match="Missing ID column: id"):
            summarize_agreement(records, ["r1", "r2"], id_column="id")

    def test_records_identified_only_on_some_rows_keep_the_id_column(self):
        records = [
            {"id": "a", "r1": "pass", "r2": "fail"},
            {"r1": "pass", "r2": "fail"},
        ]

        report = summarize_agreement(records, ["r1", "r2"], id_column="id")

        assert [item["id"] for item in report["disagreements"]] == ["a", None]

    def test_one_annotator_cannot_be_measured_against_itself(self):
        with pytest.raises(ValueError, match="at least two annotator"):
            summarize_agreement([{"r1": "pass"}], ["r1"])
        with pytest.raises(ValueError, match="distinct"):
            summarize_agreement([{"r1": "pass"}], ["r1", "r1"])

    def test_no_complete_record_is_refused(self):
        with pytest.raises(ValueError, match="every annotator"):
            summarize_agreement([{"r1": "pass", "r2": None}], ["r1", "r2"])

    def test_the_report_is_byte_identical_across_runs(self):
        records = [{"r1": "pass", "r2": "fail"}, {"r1": "fail", "r2": "fail"}]

        first = summarize_agreement(records, ["r1", "r2"])
        second = summarize_agreement(records, ["r1", "r2"])

        assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


class TestDisagreementContract:
    """Tests for the typed disagreement rows the exports publish."""

    def test_a_count_without_a_majority_label_is_refused(self):
        with pytest.raises(ValidationError):
            AnnotatorDisagreement.model_validate(
                {
                    "index": 0,
                    "labels": {"r1": "pass", "r2": "fail"},
                    "distinct_labels": 2,
                    "majority_label": None,
                    "majority_count": 1,
                }
            )

    def test_a_majority_label_without_its_count_is_refused(self):
        with pytest.raises(ValidationError):
            AnnotatorDisagreement.model_validate(
                {
                    "index": 0,
                    "labels": {"r1": "pass", "r2": "pass", "r3": "fail"},
                    "distinct_labels": 2,
                    "majority_label": "pass",
                }
            )


class TestAgreementCommand:
    """Tests for `vectory agreement`."""

    def test_writes_a_report_and_the_disagreeing_records(self, tmp_path, capsys):
        annotations = tmp_path / "annotations.jsonl"
        write_jsonl(
            annotations,
            [
                {"id": "a", "r1": "pass", "r2": "pass", "r3": "pass"},
                {"id": "b", "r1": "pass", "r2": "pass", "r3": "fail"},
                {"id": "c", "r1": "fail", "r2": "fail", "r3": "fail"},
                {"id": "d", "r1": "fail", "r2": "pass", "r3": "fail"},
            ],
        )
        report_path = tmp_path / "agreement.json"
        disagreements_path = tmp_path / "disagreements.jsonl"

        assert (
            main(
                [
                    "agreement",
                    str(annotations),
                    "--annotator-columns",
                    "r1",
                    "r2",
                    "r3",
                    "--out",
                    str(report_path),
                    "--disagreements-out",
                    str(disagreements_path),
                ]
            )
            == 0
        )

        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["dataset"] == str(annotations)
        assert report["annotator_columns"] == ["r1", "r2", "r3"]
        assert report["kappa"]["statistic"] == "fleiss"
        assert report["labels"] == ["fail", "pass"]
        disagreements = [
            json.loads(line) for line in disagreements_path.read_text(encoding="utf-8").splitlines()
        ]
        assert [item["id"] for item in disagreements] == ["b", "d"]
        output = capsys.readouterr().out
        assert "Fleiss' kappa:" in output
        assert "Disagreements: 2 record(s)" in output
        assert "Recommendation:" in output

    def test_the_disagreement_export_carries_the_annotated_record(self, tmp_path):
        annotations = tmp_path / "annotations.jsonl"
        write_jsonl(
            annotations,
            [
                {"id": "a", "question": "Agreed?", "answer": "Yes.", "r1": "pass", "r2": "pass"},
                # An unscored record still occupies a row, so the export has to index past it.
                {"id": "b", "question": "Unrated?", "answer": "Maybe.", "r1": "pass"},
                {"id": "c", "question": "Split?", "answer": "Maybe.", "r1": "pass", "r2": "fail"},
            ],
        )
        disagreements_path = tmp_path / "disagreements.jsonl"

        assert (
            main(
                [
                    "agreement",
                    str(annotations),
                    "--annotator-columns",
                    "r1",
                    "r2",
                    "--disagreements-out",
                    str(disagreements_path),
                ]
            )
            == 0
        )

        disagreements = [
            json.loads(line) for line in disagreements_path.read_text(encoding="utf-8").splitlines()
        ]
        assert len(disagreements) == 1
        # The rubric discussion needs the text behind the labels, not just the index.
        assert disagreements[0]["labels"] == {"r1": "pass", "r2": "fail"}
        assert disagreements[0]["id"] == "c"
        assert disagreements[0]["record"]["question"] == "Split?"
        assert disagreements[0]["record"]["answer"] == "Maybe."

    def test_two_annotators_print_cohens_kappa(self, tmp_path, capsys):
        annotations = tmp_path / "annotations.jsonl"
        write_jsonl(
            annotations,
            [
                {"id": "a", "r1": "pass", "r2": "pass"},
                {"id": "b", "r1": "pass", "r2": "fail"},
                {"id": "c", "r1": "fail", "r2": "fail"},
            ],
        )

        assert main(["agreement", str(annotations), "--annotator-columns", "r1", "r2"]) == 0

        output = capsys.readouterr().out
        assert "Cohen's kappa:" in output
        assert "Annotators: 2 (r1, r2)" in output

    def test_a_mistyped_column_fails_instead_of_scoring_fewer_annotators(self, tmp_path, capsys):
        annotations = tmp_path / "annotations.jsonl"
        write_jsonl(annotations, [{"r1": "pass", "r2": "pass"}, {"r1": "fail", "r2": "fail"}])

        with pytest.raises(SystemExit) as error:
            main(["agreement", str(annotations), "--annotator-columns", "r1", "reviewer_2"])

        assert error.value.code == 2
        assert "reviewer_2" in capsys.readouterr().err

    def test_annotations_without_an_id_column_declare_none(self, tmp_path, capsys):
        annotations = tmp_path / "annotations.jsonl"
        write_jsonl(
            annotations,
            [
                {"ticket": "t1", "r1": "pass", "r2": "fail"},
                {"ticket": "t2", "r1": "fail", "r2": "fail"},
            ],
        )
        report_path = tmp_path / "agreement.json"

        assert (
            main(
                [
                    "agreement",
                    str(annotations),
                    "--annotator-columns",
                    "r1",
                    "r2",
                    "--out",
                    str(report_path),
                ]
            )
            == 0
        )

        report = json.loads(report_path.read_text(encoding="utf-8"))
        # The default column is absent, so the report says the records are unidentified
        # instead of claiming an 'id' column behind a disagreement named null.
        assert report["id_column"] is None
        assert [item["id"] for item in report["disagreements"]] == [None]

    def test_a_mistyped_id_column_fails_instead_of_naming_records_null(self, tmp_path, capsys):
        annotations = tmp_path / "annotations.jsonl"
        write_jsonl(
            annotations,
            [
                {"ticket": "t1", "r1": "pass", "r2": "fail"},
                {"ticket": "t2", "r1": "fail", "r2": "fail"},
            ],
        )

        with pytest.raises(SystemExit) as error:
            main(
                [
                    "agreement",
                    str(annotations),
                    "--annotator-columns",
                    "r1",
                    "r2",
                    "--id-column",
                    "tickets",
                ]
            )

        assert error.value.code == 2
        assert "Missing ID column: tickets" in capsys.readouterr().err

    def test_one_path_for_both_exports_fails_instead_of_overwriting_the_report(
        self, tmp_path, capsys
    ):
        annotations = tmp_path / "annotations.jsonl"
        write_jsonl(
            annotations,
            [
                {"id": "a", "r1": "pass", "r2": "pass"},
                {"id": "b", "r1": "pass", "r2": "fail"},
            ],
        )
        shared = tmp_path / "agreement.json"

        with pytest.raises(SystemExit) as error:
            main(
                [
                    "agreement",
                    str(annotations),
                    "--annotator-columns",
                    "r1",
                    "r2",
                    "--out",
                    str(shared),
                    # The same target by another spelling: the report would otherwise be
                    # replaced by the disagreements while the command reported writing it.
                    "--disagreements-out",
                    str(tmp_path / "." / "agreement.json"),
                ]
            )

        assert error.value.code == 2
        assert "must name different files" in capsys.readouterr().err
        # Neither artifact is written, so no half-finished export survives the failure.
        assert not shared.exists()

    @pytest.mark.parametrize("flag", ["--out", "--disagreements-out"])
    def test_an_export_onto_the_annotations_fails_instead_of_replacing_them(
        self, tmp_path, capsys, flag
    ):
        annotations = tmp_path / "annotations.jsonl"
        records = [
            {"id": "a", "r1": "pass", "r2": "pass"},
            {"id": "b", "r1": "pass", "r2": "fail"},
        ]
        write_jsonl(annotations, records)
        original = annotations.read_text(encoding="utf-8")

        with pytest.raises(SystemExit) as error:
            main(
                [
                    "agreement",
                    str(annotations),
                    "--annotator-columns",
                    "r1",
                    "r2",
                    # The source dataset by another spelling: the human labels would
                    # otherwise be replaced by a derived artifact that cannot be annotated.
                    flag,
                    str(tmp_path / "." / "annotations.jsonl"),
                ]
            )

        assert error.value.code == 2
        assert "must not name the annotations dataset" in capsys.readouterr().err
        assert annotations.read_text(encoding="utf-8") == original

    def test_scores_the_bundled_example_annotations(self, tmp_path, capsys):
        report_path = tmp_path / "agreement.json"

        assert (
            main(
                [
                    "agreement",
                    str(EXAMPLE_ANNOTATIONS),
                    "--annotator-columns",
                    "reviewer_a",
                    "reviewer_b",
                    "reviewer_c",
                    "--out",
                    str(report_path),
                ]
            )
            == 0
        )

        report = json.loads(report_path.read_text(encoding="utf-8"))
        # 36 ratings split evenly between pass and fail, so P_e = 0.5; six unanimous
        # items and six split two-to-one give P_bar = (6 + 6/3) / 12 = 2/3.
        assert report["scored_records"] == 12
        assert report["percent_agreement"] == pytest.approx(2 / 3)
        assert report["kappa"]["value"] == pytest.approx(1 / 3)
        assert report["kappa"]["interpretation"] == "fair"
        assert report["rubric_revision_recommended"] is True
        assert len(report["disagreements"]) == 6
        assert "revise the rubric" in capsys.readouterr().out


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_kappa_threshold_is_rejected(threshold):
    with pytest.raises(ValueError, match="Minimum kappa"):
        recommends_rubric_revision(0.8, threshold)
    with pytest.raises(ValueError, match="Minimum kappa"):
        summarize_agreement([{"a": 1, "b": 1}], ["a", "b"], minimum_kappa=threshold)


def test_every_annotator_pair_is_printed_with_its_own_kappa(capsys):
    assert (
        main(
            [
                "agreement",
                str(EXAMPLE_ANNOTATIONS),
                "--annotator-columns",
                "reviewer_a",
                "reviewer_b",
                "reviewer_c",
            ]
        )
        == 0
    )

    lines = capsys.readouterr().out.splitlines()
    # One line per pair, so disagreement concentrated on one reviewer stays readable
    # behind the pooled Fleiss' kappa printed above them.
    pairs = [line.strip() for line in lines if " vs " in line]
    assert [pair.split(":")[0] for pair in pairs] == [
        "reviewer_a vs reviewer_b",
        "reviewer_a vs reviewer_c",
        "reviewer_b vs reviewer_c",
    ]
    assert all("agreement=" in pair and "kappa=" in pair for pair in pairs)
