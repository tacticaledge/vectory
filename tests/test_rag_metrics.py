"""
Tests for the dataset-level RAG retrieval metrics and the `vectory rag` command.

Expected metric values are computed by hand in the comments beside them, so a change in
the implementation has to agree with the definitions rather than with itself.
"""

import json
import math
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

from components.evaluators.rag_metrics import (
    aggregate_retrieval_scores,
    parse_document_ids,
    parse_relevance,
    retrieval_inputs_fingerprint,
    score_retrieval_query,
    score_retrieval_records,
)
from vectory_cli.cli import main

EXAMPLE_QUERIES = Path(__file__).resolve().parents[1] / "data" / "rag" / "example_queries.jsonl"
METRICS_PAGE = Path(__file__).resolve().parents[1] / "pages" / "3_📏_Metrics.py"

# Discount of the second and third rank positions: 1/log2(1+i) for i = 2, 3.
DISCOUNT_2 = 1 / math.log2(3)
DISCOUNT_3 = 1 / math.log2(4)


class TestParseDocumentIds:
    """Tests for reading retrieved and relevant id cells."""

    def test_comma_separated_string_is_split_and_stripped(self):
        assert parse_document_ids(" d1, d2 ,d3 ") == ["d1", "d2", "d3"]

    def test_list_keeps_ranking_order(self):
        assert parse_document_ids(["d3", "d1", 7]) == ["d3", "d1", "7"]

    def test_missing_cell_is_an_empty_ranking(self):
        assert parse_document_ids(None) == []
        assert parse_document_ids(float("nan")) == []
        assert parse_document_ids("") == []

    def test_id_containing_a_comma_is_refused(self):
        with pytest.raises(ValueError, match="contains a comma"):
            parse_document_ids(["d1,d2"])

    def test_json_list_text_is_decoded_rather_than_split(self):
        # A CSV export of a JSON dataset holds the list as its JSON text.
        assert parse_document_ids('["d1", "d2", "d3"]') == ["d1", "d2", "d3"]
        assert parse_document_ids('[ "policy-refunds" ]') == ["policy-refunds"]
        assert parse_document_ids("[]") == []

    def test_bracketed_text_that_is_not_a_json_list_is_still_split(self):
        assert parse_document_ids("[a],[b]") == ["[a]", "[b]"]
        assert parse_document_ids("[d1]") == ["[d1]"]

    def test_non_scalar_entry_is_refused_rather_than_stringified(self):
        # A nested object or list names no document, and stringifying it would invent an
        # id that matches nothing and silently lowers every metric.
        with pytest.raises(ValueError, match="names no document"):
            parse_document_ids([{"id": "d1"}])
        with pytest.raises(ValueError, match="names no document"):
            parse_document_ids([["d1"]])
        with pytest.raises(ValueError, match="names no document"):
            parse_document_ids('[{"id": "d1"}, "d2"]')
        with pytest.raises(ValueError, match="names no document"):
            parse_document_ids(["d1", None])
        with pytest.raises(ValueError, match="names no document"):
            parse_document_ids(["d1", float("nan")])


class TestParseRelevance:
    """Tests for reading graded relevance labels."""

    def test_grades_default_to_binary_relevance(self):
        assert parse_relevance("d1:3, d2") == {"d1": 3.0, "d2": 1.0}

    def test_grades_survive_a_json_list_cell(self):
        assert parse_relevance('["d1:3", "d2"]') == {"d1": 3.0, "d2": 1.0}

    def test_namespaced_id_is_not_mistaken_for_a_grade(self):
        assert parse_relevance("policy:refunds") == {"policy:refunds": 1.0}

    def test_numeric_namespaced_id_is_kept_whole_by_spelling_out_its_grade(self):
        assert parse_relevance("policy:2024:1") == {"policy:2024": 1.0}
        assert parse_relevance("policy:2024:3") == {"policy:2024": 3.0}

    def test_label_is_read_the_same_way_whatever_was_retrieved(self):
        # A label means one thing on its own: nothing about the ranking being scored can
        # reach the parser, so the same ground truth cannot score two different ways.
        assert parse_relevance("policy:3") == {"policy": 3.0}
        assert parse_relevance("policy:refunds") == {"policy:refunds": 1.0}

    def test_non_positive_grades_are_not_relevant(self):
        assert parse_relevance("d1:0, d2:-1, d3:2") == {"d3": 2.0}

    def test_duplicate_labels_keep_the_highest_grade_whatever_their_order(self):
        # Whichever duplicate is written last must not decide the grade, or the same
        # labels in another order would score the same query differently.
        assert parse_relevance("d1:3, d1:1") == {"d1": 3.0}
        assert parse_relevance("d1:1, d1:3") == {"d1": 3.0}
        assert parse_relevance("d1:2, d1") == parse_relevance("d1, d1:2") == {"d1": 2.0}
        # A non-positive duplicate marks no relevance and cannot erase a positive grade.
        assert parse_relevance("d1:3, d1:0") == parse_relevance("d1:0, d1:3") == {"d1": 3.0}

    def test_duplicate_labels_grade_ndcg_the_same_in_either_order(self):
        first = score_retrieval_query(["d2", "d1"], ["d1:3", "d2:1", "d1:1"], k=2)
        second = score_retrieval_query(["d2", "d1"], ["d1:1", "d2:1", "d1:3"], k=2)

        # One document graded 3 and one graded 1, so gains [1, 3] against ideal [3, 1].
        assert first["relevant"] == second["relevant"] == 2
        assert first["ndcg_at_k"] == second["ndcg_at_k"] == pytest.approx(
            (1 + 3 * DISCOUNT_2) / (3 + DISCOUNT_2)
        )

    def test_non_finite_grade_is_refused(self):
        with pytest.raises(ValueError, match="must be a finite number"):
            parse_relevance("d1:inf")


class TestScoreRetrievalQuery:
    """Tests for the per-query precision@k, recall@k, reciprocal rank, and NDCG@k."""

    def test_hand_computed_metrics_for_one_hit_at_rank_two(self):
        # Top 3 of [d1, d2, d3, d4] with d2 and d4 relevant: one hit, at rank 2.
        row = score_retrieval_query(["d1", "d2", "d3", "d4"], ["d2", "d4"], k=3)

        assert row["relevant_in_top_k"] == 1
        assert row["precision_at_k"] == pytest.approx(1 / 3)  # 1 hit in 3 retrieved
        assert row["recall_at_k"] == pytest.approx(1 / 2)  # 1 of 2 relevant documents
        assert row["reciprocal_rank"] == pytest.approx(1 / 2)  # first hit at rank 2
        assert row["first_relevant_rank"] == 2
        # Gains [0, 1, 0] against the ideal [1, 1].
        assert row["ndcg_at_k"] == pytest.approx(DISCOUNT_2 / (1 + DISCOUNT_2))

    def test_no_relevant_document_in_the_top_k_scores_zero(self):
        # d3 is relevant but ranks below the cutoff, so nothing in the window is a hit.
        row = score_retrieval_query(["d1", "d2", "d3"], ["d3"], k=2)

        assert row["scored"] is True
        assert row["relevant_in_top_k"] == 0
        assert row["precision_at_k"] == 0.0
        assert row["recall_at_k"] == 0.0
        assert row["reciprocal_rank"] == 0.0
        assert row["ndcg_at_k"] == 0.0
        assert row["first_relevant_rank"] is None

    def test_perfect_ranking_scores_one_on_every_metric(self):
        row = score_retrieval_query(["d1", "d2"], ["d1", "d2"], k=2)

        assert row["precision_at_k"] == 1.0
        assert row["recall_at_k"] == 1.0
        assert row["reciprocal_rank"] == 1.0
        assert row["ndcg_at_k"] == pytest.approx(1.0)

    def test_graded_relevance_rewards_the_better_document_first(self):
        # d1 is graded 3 and d2 is graded 1, but d2 was ranked first.
        row = score_retrieval_query(["d2", "d1"], ["d1:3", "d2:1"], k=2)

        # Gains [1, 3] against the ideal [3, 1].
        assert row["ndcg_at_k"] == pytest.approx(
            (1 + 3 * DISCOUNT_2) / (3 + DISCOUNT_2)
        )
        assert row["precision_at_k"] == 1.0
        assert row["recall_at_k"] == 1.0

    def test_numeric_namespaced_id_with_a_spelled_out_grade_is_a_hit(self):
        # "policy:2024" is one document id; "policy:2024:1" labels it relevant at grade 1.
        row = score_retrieval_query(["policy:2024", "faq:hours"], ["policy:2024:1"], k=2)

        assert row["relevant"] == 1
        assert row["relevant_in_top_k"] == 1
        assert row["precision_at_k"] == pytest.approx(1 / 2)
        assert row["recall_at_k"] == 1.0
        assert row["reciprocal_rank"] == 1.0
        assert row["first_relevant_rank"] == 1
        # Gains [1, 0] against the ideal [1], so the ranking is already ideal.
        assert row["ndcg_at_k"] == pytest.approx(1.0)

    def test_the_same_label_scores_the_same_whatever_was_retrieved(self):
        # Ground truth cannot depend on the system being measured, so an ambiguous
        # "policy:2024" is read as document "policy" graded 2024 either way instead of
        # changing meaning when the retriever happens to return it verbatim.
        returned = score_retrieval_query(["policy:2024"], ["policy:2024"], k=1)
        not_returned = score_retrieval_query(["other-doc"], ["policy:2024"], k=1)

        assert returned["relevant"] == not_returned["relevant"] == 1
        assert returned["relevant_in_top_k"] == not_returned["relevant_in_top_k"] == 0
        assert returned["recall_at_k"] == not_returned["recall_at_k"] == 0.0
        assert returned["ndcg_at_k"] == not_returned["ndcg_at_k"] == 0.0

    def test_recall_counts_relevant_documents_ranked_below_k(self):
        row = score_retrieval_query(["d1", "d2", "d3", "d4"], ["d1", "d4"], k=3)

        assert row["recall_at_k"] == pytest.approx(1 / 2)
        assert row["relevant"] == 2

    def test_short_ranking_is_not_penalized_for_empty_slots(self):
        row = score_retrieval_query(["d1"], ["d1"], k=5)

        assert row["retrieved_in_top_k"] == 1
        assert row["precision_at_k"] == 1.0  # 1 hit in 1 retrieved, not 1 of 5 slots

    def test_repeated_document_is_counted_once_at_its_best_position(self):
        row = score_retrieval_query(["d1", "d1", "d2"], ["d1"], k=3)

        assert row["duplicate_retrieved"] == 1
        assert row["retrieved"] == 2
        assert row["precision_at_k"] == pytest.approx(1 / 2)  # not 2 hits in 3 slots
        assert row["reciprocal_rank"] == 1.0

    def test_query_without_relevant_ids_is_left_unscored(self):
        row = score_retrieval_query(["d1", "d2"], [], k=3)

        assert row["scored"] is False
        assert row["precision_at_k"] is None
        assert row["recall_at_k"] is None
        assert row["reciprocal_rank"] is None
        assert row["ndcg_at_k"] is None

    def test_empty_ranking_scores_zero(self):
        row = score_retrieval_query(None, ["d1"], k=3)

        assert row["retrieved"] == 0
        assert row["precision_at_k"] == 0.0
        assert row["recall_at_k"] == 0.0
        assert row["reciprocal_rank"] == 0.0
        assert row["ndcg_at_k"] == 0.0

    @pytest.mark.parametrize("cutoff", [0, -1, 2.5, True])
    def test_k_must_be_a_positive_integer(self, cutoff):
        with pytest.raises(ValueError, match="k must be an integer"):
            score_retrieval_query(["d1"], ["d1"], k=cutoff)


class TestScoreRetrievalRecords:
    """Tests for scoring a loaded dataset of queries."""

    def test_rows_keep_dataset_order_and_carry_their_query_id(self):
        records = [
            {"query_id": "q1", "retrieved": ["d1"], "relevant": ["d1"]},
            {"query_id": "q2", "retrieved": ["d1"], "relevant": ["d2"]},
        ]

        rows = score_retrieval_records(
            records, retrieved_field="retrieved", relevant_field="relevant", k=1, id_field="query_id"
        )

        assert [row["index"] for row in rows] == [0, 1]
        assert [row["id"] for row in rows] == ["q1", "q2"]
        assert [row["precision_at_k"] for row in rows] == [1.0, 0.0]

    def test_missing_column_names_the_available_columns(self):
        with pytest.raises(ValueError, match="available columns: relevant_ids, retrieved"):
            score_retrieval_records([{"retrieved": ["d1"], "relevant_ids": ["d1"]}])


class TestAggregateRetrievalScores:
    """Tests for the dataset-level rollup."""

    def test_means_cover_only_the_queries_with_a_ground_truth(self):
        scores = [
            score_retrieval_query(["d1", "d2"], ["d1"], k=2),  # p 1/2, r 1, rr 1
            score_retrieval_query(["d1", "d2"], ["d2"], k=2),  # p 1/2, r 1, rr 1/2
            score_retrieval_query(["d1", "d2"], ["d9"], k=2),  # all zero, no hit in top k
            score_retrieval_query(["d1", "d2"], [], k=2),  # unscored
        ]

        report = aggregate_retrieval_scores(scores)

        assert report["queries"] == 4
        assert report["scored_queries"] == 3
        assert report["unscored_queries"] == 1
        assert report["queries_without_relevant_in_top_k"] == 1
        assert report["queries_without_retrieved_ids"] == 0
        assert report["mean_precision_at_k"] == pytest.approx((0.5 + 0.5 + 0.0) / 3)
        assert report["mean_recall_at_k"] == pytest.approx((1.0 + 1.0 + 0.0) / 3)
        assert report["mrr"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)
        assert report["k"] == 2

    def test_dataset_without_any_relevant_ids_reports_no_means(self):
        report = aggregate_retrieval_scores([score_retrieval_query(["d1"], [], k=3)])

        assert report["scored_queries"] == 0
        assert report["mean_precision_at_k"] is None
        assert report["mrr"] is None

    def test_mixing_cutoffs_is_refused(self):
        scores = [
            score_retrieval_query(["d1"], ["d1"], k=1),
            score_retrieval_query(["d1"], ["d1"], k=2),
        ]

        with pytest.raises(ValueError, match="must share one k"):
            aggregate_retrieval_scores(scores)


class TestRagCommand:
    """Tests for the `vectory rag` command."""

    def test_scores_the_example_dataset_at_k_three(self, tmp_path, capsys):
        report_path = tmp_path / "rag-report.json"
        scores_path = tmp_path / "rag-scores.jsonl"

        exit_code = main(
            [
                "rag",
                str(EXAMPLE_QUERIES),
                "-k",
                "3",
                "--out",
                str(report_path),
                "--scores-out",
                str(scores_path),
            ]
        )

        assert exit_code == 0
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["queries"] == 5
        assert report["scored_queries"] == 4
        assert report["unscored_queries"] == 1
        assert report["queries_without_relevant_in_top_k"] == 1
        # Per-query precision@3: 2/3, 1/3, 2/3, 0. Recall@3: 1, 1, 1, 0.
        assert report["mean_precision_at_k"] == pytest.approx((2 / 3 + 1 / 3 + 2 / 3) / 4)
        assert report["mean_recall_at_k"] == pytest.approx(0.75)
        # Reciprocal ranks: 1 (rank 1), 1/3 (rank 3), 1 (rank 1), 0 (no hit).
        assert report["mrr"] == pytest.approx((1 + 1 / 3 + 1) / 4)
        # NDCG@3 gains per query: [1, 0, 1], [0, 0, 1], [1, 0, 3], [0, 0, 0].
        assert report["mean_ndcg_at_k"] == pytest.approx(
            (
                (1 + DISCOUNT_3) / (1 + DISCOUNT_2)
                + DISCOUNT_3 / 1
                + (1 + 3 * DISCOUNT_3) / (3 + DISCOUNT_2)
            )
            / 4
        )

        rows = [json.loads(line) for line in scores_path.read_text(encoding="utf-8").splitlines()]
        assert [row["id"] for row in rows] == ["q1", "q2", "q3", "q4", "q5"]
        assert rows[3]["first_relevant_rank"] is None
        assert rows[4]["scored"] is False

        output = capsys.readouterr().out
        assert "Queries: 4 scored of 5 (k=3)" in output
        assert "Precision@3: 0.417" in output
        assert "Recall@3: 0.750" in output
        assert "MRR: 0.583" in output
        assert "Queries with no relevant document in the top 3: 1" in output

    def test_scores_comma_separated_csv_columns(self, tmp_path, capsys):
        dataset = tmp_path / "queries.csv"
        dataset.write_text(
            "query_id,retrieved_ids,relevant_ids\n"
            'q1,"d1,d2,d3","d2"\n'
            'q2,"d4,d5","d4,d5"\n',
            encoding="utf-8",
        )

        assert main(["rag", str(dataset), "-k", "2"]) == 0

        output = capsys.readouterr().out
        # q1: 1 hit in the top 2 at rank 2; q2: both hits. Precision (1/2 + 1) / 2 = 0.750.
        assert "Precision@2: 0.750" in output
        assert "MRR: 0.750" in output

    def test_scores_json_list_csv_columns_like_the_jsonl_export(self, tmp_path, capsys):
        # The same two queries as the comma-separated CSV above, exported as JSON lists.
        dataset = tmp_path / "queries.csv"
        dataset.write_text(
            "query_id,retrieved_ids,relevant_ids\n"
            'q1,"[""d1"", ""d2"", ""d3""]","[""d2""]"\n'
            'q2,"[""d4"", ""d5""]","[""d4"", ""d5""]"\n',
            encoding="utf-8",
        )
        scores_path = tmp_path / "scores.jsonl"

        assert main(["rag", str(dataset), "-k", "2", "--scores-out", str(scores_path)]) == 0

        rows = [json.loads(line) for line in scores_path.read_text(encoding="utf-8").splitlines()]
        assert [row["first_relevant_rank"] for row in rows] == [2, 1]
        output = capsys.readouterr().out
        assert "Precision@2: 0.750" in output
        assert "MRR: 0.750" in output

    def test_unscored_dataset_reports_no_means_instead_of_zero(self, tmp_path, capsys):
        dataset = tmp_path / "queries.jsonl"
        dataset.write_text(
            '{"retrieved_ids": ["d1"], "relevant_ids": []}\n'
            '{"retrieved_ids": ["d2"], "relevant_ids": []}\n',
            encoding="utf-8",
        )

        assert main(["rag", str(dataset)]) == 0

        output = capsys.readouterr().out
        assert "Unscored queries with no relevant ids: 2" in output
        assert "Precision@5: n/a" in output
        assert "MRR: n/a" in output

    def test_missing_column_fails_with_a_usage_error(self, tmp_path):
        dataset = tmp_path / "queries.jsonl"
        dataset.write_text('{"retrieved_ids": ["d1"]}\n', encoding="utf-8")

        with pytest.raises(SystemExit) as error:
            main(["rag", str(dataset)])

        assert error.value.code == 2

    def test_non_scalar_id_fails_with_a_usage_error(self, tmp_path, capsys):
        # A nested entry would otherwise be scored as an id nothing can match.
        dataset = tmp_path / "queries.jsonl"
        dataset.write_text(
            '{"retrieved_ids": [{"id": "d1"}], "relevant_ids": ["d1"]}\n', encoding="utf-8"
        )

        with pytest.raises(SystemExit) as error:
            main(["rag", str(dataset)])

        assert error.value.code == 2
        assert "names no document" in capsys.readouterr().err


class TestMetricsPageSection:
    """Tests for the retrieval section on the Metrics page."""

    def test_page_parses_and_scores_through_the_shared_helpers(self):
        source = METRICS_PAGE.read_text(encoding="utf-8")

        compile(source, str(METRICS_PAGE), "exec")
        assert "score_retrieval_records(" in source
        assert "aggregate_retrieval_scores(" in source

    @staticmethod
    def scored_app(dataset=None):
        """Run the page over a dataset and click Score Retrieval once."""
        app_test = pytest.importorskip("streamlit.testing.v1").AppTest
        app = app_test.from_file(str(METRICS_PAGE), default_timeout=60)
        app.session_state["dataset"] = (
            dataset
            if dataset is not None
            else pd.DataFrame(
                {
                    "retrieved_ids": ["d1,d2", "d3,d1"],
                    "relevant_ids": ["d1", "d9"],
                }
            )
        )
        app.run()
        app.button(key="rag_run").click().run()
        assert not app.exception
        return app

    @staticmethod
    def shows_scores(app):
        return bool(app.dataframe) and any(
            "Retrieval Scores" in button.label for button in app.download_button
        )

    def test_scores_survive_the_next_rerun(self):
        # Streamlit reruns the whole script on every interaction, so results rendered
        # inside the button branch vanish on the next click. Score once, then interact
        # with something else and require the table and its download button to still be
        # there.
        app = self.scored_app()

        assert self.shows_scores(app)
        saved = app.session_state["evaluation_results"]["rag_retrieval"]
        assert saved["report"]["scored_queries"] == 2

        app.checkbox[0].check().run()  # a rule-based metric, not a retrieval input

        assert not app.exception
        assert app.button(key="rag_run").value is False  # this rerun was not a rescore
        assert self.shows_scores(app)

    def test_a_new_cutoff_drops_the_scores_it_did_not_produce(self):
        # The saved report was computed at one k. Moving the cutoff without rescoring
        # must not leave the old means on screen as this selection's results.
        app = self.scored_app()

        app.number_input(key="rag_k").set_value(2).run()

        assert not app.exception
        assert "rag_retrieval" not in app.session_state["evaluation_results"]
        assert not self.shows_scores(app)
        assert any("changed since the last run" in message.value for message in app.info)

    def test_changing_the_id_columns_drops_the_scores(self):
        app = self.scored_app(
            pd.DataFrame(
                {
                    "retrieved_ids": ["d1,d2"],
                    "other_retrieved_ids": ["d2,d1"],
                    "relevant_ids": ["d1"],
                }
            )
        )

        app.selectbox(key="rag_retrieved_col").set_value("other_retrieved_ids").run()

        assert not app.exception
        assert "rag_retrieval" not in app.session_state["evaluation_results"]
        assert not self.shows_scores(app)

    def test_a_new_dataset_drops_the_scores_of_the_old_one(self):
        # Session state outlives an upload, so scores of the replaced dataset must go
        # with it rather than be read as the new dataset's.
        app = self.scored_app()

        app.session_state["dataset"] = pd.DataFrame(
            {
                "retrieved_ids": ["d4,d5", "d6,d7"],
                "relevant_ids": ["d4", "d6"],
            }
        )
        app.run()

        assert not app.exception
        assert "rag_retrieval" not in app.session_state["evaluation_results"]
        assert not self.shows_scores(app)


class TestRetrievalInputsFingerprint:
    """Tests for recognizing the inputs a saved report describes."""

    RECORDS = [
        {"query_id": "q1", "retrieved_ids": ["d1", "d2"], "relevant_ids": ["d1"]},
        {"query_id": "q2", "retrieved_ids": ["d3"], "relevant_ids": ["d3"]},
    ]

    def fingerprint(self, records=None, **options):
        return retrieval_inputs_fingerprint(
            self.RECORDS if records is None else records, k=3, **options
        )

    def test_same_inputs_fingerprint_the_same(self):
        assert self.fingerprint() == self.fingerprint([dict(r) for r in self.RECORDS])

    def test_unused_columns_do_not_change_the_fingerprint(self):
        extra = [{**record, "query": "ignored"} for record in self.RECORDS]

        assert self.fingerprint(extra) == self.fingerprint()

    def test_a_different_cutoff_fingerprints_differently(self):
        assert retrieval_inputs_fingerprint(self.RECORDS, k=5) != self.fingerprint()

    def test_different_rows_fingerprint_differently(self):
        changed = [dict(self.RECORDS[0], relevant_ids=["d2"]), self.RECORDS[1]]
        dropped = self.RECORDS[:1]

        assert self.fingerprint(changed) != self.fingerprint()
        assert self.fingerprint(dropped) != self.fingerprint()

    def test_different_columns_fingerprint_differently(self):
        records = [{"a": ["d1"], "b": ["d1"], "relevant_ids": ["d1"]}]

        assert self.fingerprint(records, retrieved_field="a") != self.fingerprint(
            records, retrieved_field="b"
        )
        assert self.fingerprint() != self.fingerprint(id_field="query_id")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
