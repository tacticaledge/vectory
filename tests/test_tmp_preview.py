from pathlib import Path

from vectory_cli.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "data" / "agreement" / "example_annotations.jsonl"


def test_preview(capsys):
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
    captured = capsys.readouterr().out
    print(captured)
    assert captured
