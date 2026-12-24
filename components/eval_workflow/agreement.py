"""Inter-annotator agreement for human review with two or more annotators.

Percent agreement alone rewards annotators who share a habit rather than a rubric, so
every report pairs it with a chance-corrected kappa: Cohen's kappa for exactly two
annotators and Fleiss' kappa for three or more. The records the annotators disagree on
are listed beside the statistic, because those are the rows a rubric revision has to
resolve before the labels are treated as ground truth.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any


# Landis and Koch (1977) interpretation bands, as inclusive upper bounds on kappa. A
# negative kappa is "poor": the annotators agreed less often than chance alone predicts.
LANDIS_KOCH_BANDS: tuple[tuple[float, str], ...] = (
    (0.20, "slight"),
    (0.40, "fair"),
    (0.60, "moderate"),
    (0.80, "substantial"),
    (1.00, "almost perfect"),
)

# Below this kappa the annotators are not applying one shared standard, so the rubric
# needs revision before its labels are used to build or validate a judge.
RUBRIC_REVISION_KAPPA = 0.6

KAPPA_NAMES = {"cohen": "Cohen's kappa", "fleiss": "Fleiss' kappa"}

# A kappa that works out to exactly a band edge or the revision threshold can land a
# rounding error above it, so comparisons against those edges allow one.
_EDGE_TOLERANCE = 1e-9


def normalize_annotation_label(value: Any) -> str | None:
    """Return one annotator's label as a comparable category, or None when missing.

    Labels are compared after trimming whitespace and casefolding, so "Pass" and "pass"
    are one category instead of a disagreement. A float holding a whole number becomes
    that integer, because a tabular round trip turns the rating ``3`` into ``3.0``.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            # A missing cell arrives as NaN from a tabular export.
            return None
        if value.is_integer():
            return str(int(value))
    text = str(value).strip().casefold()
    return text or None


def interpret_kappa(value: float | None) -> str:
    """Name the Landis-Koch band a kappa falls in."""
    if value is None:
        return "undefined"
    if value < 0:
        return "poor"
    for upper, label in LANDIS_KOCH_BANDS:
        if value <= upper + _EDGE_TOLERANCE:
            return label
    return "almost perfect"


def _rating_matrix(ratings: Sequence[Sequence[Any]]) -> list[list[str]]:
    """Validate per-item annotations and normalize every label.

    Both kappas are defined for a fixed number of ratings per item, so a ragged input is
    refused rather than scored against whichever annotators happened to answer.
    """
    rows = [list(labels) for labels in ratings]
    if not rows:
        raise ValueError("At least one annotated item is required")
    raters = len(rows[0])
    if raters < 2:
        raise ValueError("Agreement needs at least two annotators per item")
    if any(len(row) != raters for row in rows):
        raise ValueError("Every item needs the same number of annotations")
    matrix = []
    for index, row in enumerate(rows):
        labels = [normalize_annotation_label(value) for value in row]
        if any(label is None for label in labels):
            raise ValueError(f"Item {index} is missing at least one annotator's label")
        matrix.append([str(label) for label in labels])
    return matrix


def _chance_corrected(observed: float, expected: float) -> float | None:
    """Return ``(observed - expected) / (1 - expected)``, or None when it is undefined.

    Expected agreement reaches 1 only when every rating fell in one category. Kappa is
    then 0/0: no amount of observed agreement is evidence of a shared standard, so the
    statistic is reported as undefined instead of as a number.
    """
    if expected >= 1.0 or math.isclose(expected, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return None
    # Both kappas are bounded by [-1, 1]; clamping absorbs the float error that could
    # otherwise push a unanimous table just outside the range the report declares.
    return min(1.0, max(-1.0, (observed - expected) / (1.0 - expected)))


def percent_agreement(ratings: Sequence[Sequence[Any]]) -> float:
    """Mean proportion of annotator pairs that gave one item the same label.

    With two annotators this is the plain fraction of items they agreed on; with more it
    averages over the pairs, so one dissenting annotator costs less than total disorder.
    """
    matrix = _rating_matrix(ratings)
    raters = len(matrix[0])
    pairs = raters * (raters - 1) / 2
    agreeing = 0.0
    for labels in matrix:
        counts = Counter(labels)
        agreeing += sum(count * (count - 1) / 2 for count in counts.values()) / pairs
    return agreeing / len(matrix)


def unanimous_rate(ratings: Sequence[Sequence[Any]]) -> float:
    """Fraction of items on which every annotator chose the same label."""
    matrix = _rating_matrix(ratings)
    return sum(1 for labels in matrix if len(set(labels)) == 1) / len(matrix)


def cohens_kappa(first: Sequence[Any], second: Sequence[Any]) -> float | None:
    """Chance-corrected agreement between exactly two annotators.

    Expected agreement is the chance that the two coincide given each one's own label
    distribution, so an annotator who marks almost everything "pass" earns little credit
    for agreeing with another who does the same.
    """
    if len(first) != len(second):
        raise ValueError("Both annotators must label the same items")
    matrix = _rating_matrix([list(pair) for pair in zip(first, second)])
    items = len(matrix)
    observed = sum(1 for pair in matrix if pair[0] == pair[1]) / items
    first_counts = Counter(pair[0] for pair in matrix)
    second_counts = Counter(pair[1] for pair in matrix)
    expected = sum(
        (first_counts[label] / items) * (second_counts[label] / items)
        for label in set(first_counts) | set(second_counts)
    )
    return _chance_corrected(observed, expected)


def fleiss_kappa(ratings: Sequence[Sequence[Any]]) -> float | None:
    """Chance-corrected agreement among a fixed number of annotators per item.

    Observed agreement is the mean proportion of agreeing annotator pairs per item, and
    expected agreement uses the label distribution pooled over all annotators, which is
    why Fleiss' kappa does not reduce to Cohen's when there are two of them.
    """
    matrix = _rating_matrix(ratings)
    items = len(matrix)
    raters = len(matrix[0])
    observed = percent_agreement(matrix)
    totals = Counter(label for labels in matrix for label in labels)
    expected = sum((count / (items * raters)) ** 2 for count in totals.values())
    return _chance_corrected(observed, expected)


def _annotator_columns(
    records: Sequence[Mapping[str, Any]], annotator_columns: Sequence[str]
) -> list[str]:
    columns = list(annotator_columns)
    if len(columns) < 2:
        raise ValueError("Agreement needs at least two annotator label columns")
    if len(set(columns)) != len(columns):
        raise ValueError("Annotator label columns must be distinct")
    missing = [column for column in columns if not any(column in record for record in records)]
    if missing:
        # A column no record carries is a naming mistake, not an absent annotator.
        raise ValueError(f"Missing annotator label columns: {', '.join(missing)}")
    return columns


def _validate_minimum_kappa(minimum_kappa: float) -> None:
    if not math.isfinite(minimum_kappa) or not 0 <= minimum_kappa <= 1:
        raise ValueError("Minimum kappa must be between 0 and 1")


def recommends_rubric_revision(
    value: float | None, minimum_kappa: float = RUBRIC_REVISION_KAPPA
) -> bool:
    """Whether a kappa asks for a rubric revision before the labels are trusted.

    An undefined kappa counts as below the threshold: the annotators produced no
    evidence of a shared standard, which is the same problem a low kappa reports.
    """
    _validate_minimum_kappa(minimum_kappa)
    return value is None or value < minimum_kappa - _EDGE_TOLERANCE


def _recommendation(
    statistic: str,
    value: float | None,
    interpretation: str,
    minimum_kappa: float,
    disagreeing: int,
    labels: Sequence[str],
) -> str:
    """Say what the measured agreement asks the team to do next."""
    name = KAPPA_NAMES[statistic]
    if value is None:
        return (
            f"{name} is undefined because every annotation used the single label "
            f"'{labels[0]}'. Revise the rubric and annotate records it should separate "
            "before quoting agreement."
        )
    if recommends_rubric_revision(value, minimum_kappa):
        return (
            f"{name} {value:.3f} ({interpretation}) is below {minimum_kappa:.2f}: revise the "
            f"rubric with the annotators, starting with the {disagreeing} disagreeing "
            "record(s), then re-annotate before using these labels as ground truth."
        )
    return (
        f"{name} {value:.3f} ({interpretation}) reaches {minimum_kappa:.2f}. Review the "
        f"{disagreeing} disagreeing record(s) for the rubric gaps that remain."
    )


def summarize_agreement(
    records: Sequence[Mapping[str, Any]],
    annotator_columns: Sequence[str],
    *,
    id_column: str | None = None,
    minimum_kappa: float = RUBRIC_REVISION_KAPPA,
) -> dict[str, Any]:
    """Report agreement, kappa, and the records the annotators disagree on.

    A row missing any annotator's label cannot enter a kappa defined for a fixed number
    of raters, so it is counted as incomplete and left out of every statistic instead of
    being scored against the annotators who did answer. The report carries no timestamp,
    so two runs over the same annotations are byte-identical.
    """
    _validate_minimum_kappa(minimum_kappa)
    rows = list(records)
    if not rows:
        raise ValueError("At least one annotated record is required")
    columns = _annotator_columns(rows, annotator_columns)
    if id_column is not None and not any(id_column in record for record in rows):
        # A column no record carries names nothing, so accepting it would declare that
        # column in the report while every disagreement was identified only by its index.
        raise ValueError(f"Missing ID column: {id_column}")

    scored: list[tuple[int, Any, list[str]]] = []
    for index, record in enumerate(rows):
        labels = [normalize_annotation_label(record.get(column)) for column in columns]
        if any(label is None for label in labels):
            continue
        scored.append(
            (index, record.get(id_column) if id_column else None, [str(label) for label in labels])
        )
    if not scored:
        raise ValueError("No record carries a label from every annotator")

    matrix = [labels for _, _, labels in scored]
    statistic = "cohen" if len(columns) == 2 else "fleiss"
    value = (
        cohens_kappa([labels[0] for labels in matrix], [labels[1] for labels in matrix])
        if statistic == "cohen"
        else fleiss_kappa(matrix)
    )
    label_counts = Counter(label for labels in matrix for label in labels)

    disagreements = []
    for index, identifier, labels in scored:
        if len(set(labels)) == 1:
            continue
        ranked = Counter(labels).most_common()
        # A tie has no majority label; naming one would invent a consensus. Its count is
        # withheld too, because the size of a tied plurality is not a majority's size.
        majority = ranked[0][0] if len(ranked) == 1 or ranked[0][1] > ranked[1][1] else None
        disagreements.append(
            {
                "index": index,
                "id": None if identifier is None else str(identifier),
                "labels": dict(zip(columns, labels)),
                "distinct_labels": len(set(labels)),
                "majority_label": majority,
                "majority_count": None if majority is None else ranked[0][1],
            }
        )

    pairwise = []
    if len(columns) > 2:
        # One deviating annotator is invisible in a pooled kappa, so the pairs are
        # reported too: they say whether disagreement is shared or concentrated on one.
        for position, first in enumerate(columns):
            for offset, second in enumerate(columns[position + 1 :], start=position + 1):
                first_labels = [labels[position] for labels in matrix]
                second_labels = [labels[offset] for labels in matrix]
                pair_kappa = cohens_kappa(first_labels, second_labels)
                pairwise.append(
                    {
                        "annotators": [first, second],
                        "percent_agreement": percent_agreement(
                            list(zip(first_labels, second_labels))
                        ),
                        "cohens_kappa": pair_kappa,
                        "interpretation": interpret_kappa(pair_kappa),
                    }
                )

    interpretation = interpret_kappa(value)
    return {
        "schema_version": "1.0",
        "dataset": None,
        "annotator_columns": columns,
        "id_column": id_column,
        "records": len(rows),
        "scored_records": len(scored),
        "incomplete_records": len(rows) - len(scored),
        "labels": sorted(label_counts),
        "label_counts": dict(sorted(label_counts.items())),
        "percent_agreement": percent_agreement(matrix),
        "unanimous_rate": unanimous_rate(matrix),
        "kappa": {
            "statistic": statistic,
            "value": value,
            "interpretation": interpretation,
            "annotators": len(columns),
            "items": len(scored),
        },
        "pairwise": pairwise,
        "disagreements": disagreements,
        "minimum_kappa": minimum_kappa,
        "rubric_revision_recommended": recommends_rubric_revision(value, minimum_kappa),
        "recommendation": _recommendation(
            statistic,
            value,
            interpretation,
            minimum_kappa,
            len(disagreements),
            sorted(label_counts),
        ),
    }
