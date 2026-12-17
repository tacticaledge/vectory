"""Tests for the per-pair lines `vectory agreement` prints for three or more annotators."""

from pathlib import Path

from vectory_cli.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "data" / "agreement" / "example_annotations.jsonl"


def test_every_annotator_pair_is_printed_with_its_own_kappa(capsys):
    assert (
        main(
            [
                "agreement",
                str(EXAMPLE),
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
