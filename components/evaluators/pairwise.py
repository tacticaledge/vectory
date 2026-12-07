"""Length-controlled win rates for recorded pairwise judge preferences.

A pairwise judge that prefers the longer of two answers inflates the win rate of a
verbose system even when both answers are equally good. Verbosity is the best
documented confound in judge preference data, and a raw win rate cannot separate
"better" from "longer".

This module fits a small logistic model to recorded preferences, following the
length-controlled win rate of AlpacaEval 2.0 (https://arxiv.org/abs/2404.04475):

    logit P(candidate preferred) = intercept[system] + length_bias * z

One intercept per candidate system, and one shared `length_bias` coefficient on
`z`, the log length ratio of the two responses divided by the root mean square of
those ratios over the dataset. The scale carries no offset, so `z = 0` means two
responses of the same length. The length-controlled win rate of a system is the
counterfactual `logistic(intercept[system])`: the preference the model expects once
the length term is switched off. `length_bias` is reported on its own with a Wald
interval, so a dataset whose margins are mostly verbosity is visible rather than
implied, together with the controlled-minus-raw delta per system.

Every comparison is expected to run against one fixed baseline system, as AlpacaEval
does. Nothing in a recorded verdict names the baseline, so a dataset that compared
different systems against different baselines cannot be detected here, and its
per-system rates would each carry the strength of whichever baseline that system met.

Intervals cluster on the judged item when `item_id` is recorded: repeated verdicts on
one item are correlated, so counting them as separate rows would report bounds that
are too narrow. Those intervals report `method = "wald-clustered"` over the number of
items. When fewer items are recorded than the fit has coefficients, the clustered
covariance has too little rank and the bounds stay model-based: they then report
`method = "wald"` over the rows they actually rest on, rather than an item count they
do not. Each interval carries the units and comparisons behind it either way.

Fitting is Newton/IRLS on this tiny design matrix with a ridge penalty, using only
the standard library, so two runs over the same verdicts produce identical numbers.
Preferences that separate perfectly along length would send the coefficients to
infinity; the penalty keeps the fit finite and the iteration cap reports
`converged = False` instead of returning a diverged fit as if it were an estimate.

A tie counts as half a win on both sides, as it does in a raw win rate.

The result is a model-based adjustment, not a measurement: it answers what the same
judge would have preferred between equal-length responses, and it cannot repair a
judge that is wrong for reasons other than length.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import exp, isfinite, log, log1p, sqrt
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from components.intervals import DEFAULT_CONFIDENCE, ConfidenceInterval, wald_interval


# Ridge penalty on every coefficient, including the intercepts. It shrinks toward an
# even match rather than toward any system, and keeps a separable fit finite.
DEFAULT_RIDGE = 1e-3
DEFAULT_MAX_ITERATIONS = 50
# Newton stops when no coefficient moves by more than this, or earlier when no step
# along the direction still raises the penalized likelihood.
CONVERGENCE_TOLERANCE = 1e-9
# The design matrix is inverted densely, so the system count stays bounded.
MAX_SYSTEMS = 100
# Smallest within-system spread of the log length ratio, relative to the length scale,
# that still separates a system's intercept from the shared length coefficient. Below
# it the two explain the same thing and the fit would report the ridge penalty's split.
MIN_WITHIN_SYSTEM_VARIATION = 1e-8

_MAX_HALVINGS = 20
_MIN_WEIGHT = 1e-12
_EXP_LIMIT = 500.0

_CANDIDATE_LABELS = {"candidate", "system", "model", "a", "left", "win", "won", "1", "yes"}
_BASELINE_LABELS = {"baseline", "reference", "b", "right", "loss", "lost", "0", "no"}
_TIE_LABELS = {"tie", "draw", "equal", "both", "neither", "0.5"}


def normalize_preference(value: Any) -> float:
    """Return 1.0 when the candidate was preferred, 0.0 for the baseline, 0.5 for a tie.

    Recorded verdicts name the winning side in many ways, and a tie is a verdict
    rather than a missing one, so it stays as half a win instead of being dropped.
    """

    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and float(value) in {0.0, 0.5, 1.0}:
        return float(value)
    normalized = str(value).strip().casefold()
    if normalized in _CANDIDATE_LABELS:
        return 1.0
    if normalized in _BASELINE_LABELS:
        return 0.0
    if normalized in _TIE_LABELS:
        return 0.5
    raise ValueError(f"Unsupported pairwise preference: {value!r}")


class PairwiseComparison(BaseModel):
    """One recorded verdict: a candidate system against the baseline on one item."""

    model_config = ConfigDict(extra="forbid")

    system: str = Field(min_length=1)
    preference: float = Field(ge=0.0, le=1.0)
    candidate_length: float = Field(gt=0.0)
    baseline_length: float = Field(gt=0.0)
    item_id: str | None = None

    @field_validator("system", mode="before")
    @classmethod
    def recorded_system(cls, value: Any) -> Any:
        # `" gpt-4 "` and `"gpt-4"` name one system. Storing the padded form would
        # give it a second intercept and a second report row, and a whitespace-only
        # name would pass `min_length` as an identifier nothing can be keyed on.
        return value.strip() if isinstance(value, str) else value

    @field_validator("item_id", mode="before")
    @classmethod
    def recorded_item(cls, value: Any) -> Any:
        # Items are clustered on this id, so padding must not split one item in two,
        # and a blank cell is a missing id rather than an item named "".
        if not isinstance(value, str):
            return value
        return value.strip() or None

    @field_validator("preference", mode="before")
    @classmethod
    def recorded_preference(cls, value: Any) -> Any:
        return normalize_preference(value)

    @field_validator("candidate_length", "baseline_length", mode="before")
    @classmethod
    def measured_length(cls, value: Any) -> Any:
        # A length is a count. A string or boolean here means the wrong column was
        # named, which would otherwise coerce into a silently different length.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("response lengths must be numbers")
        if not isfinite(float(value)):
            raise ValueError("response lengths must be finite")
        return value


class SystemWinRate(BaseModel):
    """Raw and length-controlled win rates for one candidate system."""

    model_config = ConfigDict(extra="forbid")

    system: str
    comparisons: int = Field(ge=1)
    ties: int = Field(ge=0)
    raw_win_rate: float = Field(ge=0.0, le=1.0)
    length_controlled_win_rate: float = Field(ge=0.0, le=1.0)
    length_controlled_delta: float
    length_controlled_interval: ConfidenceInterval
    intercept: float
    mean_log_length_ratio: float


class LengthControlledReport(BaseModel):
    """Win rates, the fitted length bias, and the state of the fit behind them."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    comparisons: int = Field(ge=2)
    items: int | None = None
    ties: int = Field(ge=0)
    raw_win_rate: float = Field(ge=0.0, le=1.0)
    length_controlled_win_rate: float = Field(ge=0.0, le=1.0)
    length_controlled_delta: float
    length_bias: ConfidenceInterval
    log_length_scale: float = Field(gt=0.0)
    systems: list[SystemWinRate] = Field(min_length=1)
    ridge: float = Field(gt=0.0)
    iterations: int = Field(ge=1)
    converged: bool


def _text_length(record: Mapping[str, Any], column: str, row: int) -> int:
    value = record.get(column)
    if value is None or not str(value).strip():
        raise ValueError(f"Row {row} has no recorded response in column {column!r}")
    return len(str(value))


def parse_comparisons(
    records: Sequence[Mapping[str, Any]],
    *,
    system_column: str = "system",
    preference_column: str = "preference",
    candidate_column: str = "candidate_response",
    baseline_column: str = "baseline_response",
    candidate_length_column: str | None = None,
    baseline_length_column: str | None = None,
    item_column: str | None = None,
) -> list[PairwiseComparison]:
    """Validate recorded pairwise verdicts and measure both response lengths once.

    Lengths are character counts of the recorded responses, or the values of the
    length columns when the export kept only the lengths. Characters need no
    tokenizer and stay comparable across providers.
    """

    comparisons: list[PairwiseComparison] = []
    for row, record in enumerate(records):
        for column in (system_column, preference_column):
            if record.get(column) is None or not str(record[column]).strip():
                raise ValueError(f"Row {row} has no value in required column {column!r}")
        if candidate_length_column or baseline_length_column:
            if not (candidate_length_column and baseline_length_column):
                raise ValueError("Length columns must be named for both sides or neither")
            lengths = (record.get(candidate_length_column), record.get(baseline_length_column))
        else:
            lengths = (
                _text_length(record, candidate_column, row),
                _text_length(record, baseline_column, row),
            )
        item_id = record.get(item_column) if item_column else None
        try:
            comparisons.append(
                PairwiseComparison(
                    system=str(record[system_column]),
                    preference=record[preference_column],
                    candidate_length=lengths[0],
                    baseline_length=lengths[1],
                    item_id=None if item_id is None else str(item_id),
                )
            )
        except ValueError as error:
            raise ValueError(f"Row {row} is not a usable pairwise comparison: {error}") from error
    return comparisons


def _clusters(records: Sequence[PairwiseComparison], rows: Sequence[int]) -> list[list[int]]:
    """Group row positions by judged item; a row with no item id stands on its own.

    Verdicts that share an item are one cluster, as everywhere else in the toolkit.
    Without a recorded item id there is nothing to group on, so each row is its own
    cluster and the estimates fall back to treating rows as independent.
    """

    groups: dict[tuple[str, Any], list[int]] = {}
    for row in rows:
        item_id = records[row].item_id
        key = ("row", row) if item_id is None else ("item", item_id)
        groups.setdefault(key, []).append(row)
    return list(groups.values())


def _logistic(value: float) -> float:
    clamped = max(-_EXP_LIMIT, min(_EXP_LIMIT, value))
    return 1.0 / (1.0 + exp(-clamped))


def _log1pexp(value: float) -> float:
    """`log(1 + exp(value))` without overflowing on a large linear predictor."""

    if value > _EXP_LIMIT:
        return value
    if value > 0.0:
        return value + log1p(exp(-value))
    return log1p(exp(value))


def _inverse(matrix: list[list[float]]) -> list[list[float]]:
    """Inverse of a small positive-definite matrix by Gauss-Jordan elimination."""

    size = len(matrix)
    work = [
        row[:] + [1.0 if column == index else 0.0 for column in range(size)]
        for index, row in enumerate(matrix)
    ]
    for column in range(size):
        pivot = column
        for row in range(column + 1, size):
            if abs(work[row][column]) > abs(work[pivot][column]):
                pivot = row
        if abs(work[pivot][column]) < _MIN_WEIGHT:
            raise ValueError("Length-controlled fit produced a singular design matrix")
        work[column], work[pivot] = work[pivot], work[column]
        divisor = work[column][column]
        work[column] = [value / divisor for value in work[column]]
        for row in range(size):
            if row == column or work[row][column] == 0.0:
                continue
            factor = work[row][column]
            work[row] = [value - factor * other for value, other in zip(work[row], work[column])]
    return [row[size:] for row in work]


class _Fit:
    """Penalized logistic fit of per-system intercepts plus one length coefficient.

    The design matrix is one-hot in the system plus the scaled log length ratio, so
    the gradient and Hessian are accumulated from that structure instead of from
    dense rows: one pass over the comparisons per Newton step.
    """

    def __init__(
        self,
        indices: Sequence[int],
        features: Sequence[float],
        targets: Sequence[float],
        *,
        system_count: int,
        ridge: float,
    ) -> None:
        self.indices = indices
        self.features = features
        self.targets = targets
        self.size = system_count + 1
        self.ridge = ridge

    def objective(self, coefficients: Sequence[float]) -> float:
        """Ridge-penalized log likelihood, the quantity each Newton step must raise."""

        total = 0.0
        for index, feature, target in zip(self.indices, self.features, self.targets):
            predictor = coefficients[index] + coefficients[-1] * feature
            total += target * predictor - _log1pexp(predictor)
        penalty = sum(value * value for value in coefficients)
        return total - 0.5 * self.ridge * penalty

    def derivatives(self, coefficients: Sequence[float]) -> tuple[list[float], list[list[float]]]:
        gradient = [-self.ridge * value for value in coefficients]
        hessian = [[0.0] * self.size for _ in range(self.size)]
        for position in range(self.size):
            hessian[position][position] = self.ridge
        for index, feature, target in zip(self.indices, self.features, self.targets):
            mean = _logistic(coefficients[index] + coefficients[-1] * feature)
            residual = target - mean
            weight = max(mean * (1.0 - mean), _MIN_WEIGHT)
            gradient[index] += residual
            gradient[-1] += feature * residual
            hessian[index][index] += weight
            hessian[index][-1] += weight * feature
            hessian[-1][index] += weight * feature
            hessian[-1][-1] += weight * feature * feature
        return gradient, hessian

    def run(self, max_iterations: int) -> tuple[list[float], list[list[float]], int, bool]:
        coefficients = [0.0] * self.size
        converged = False
        iterations = 0
        for iterations in range(1, max_iterations + 1):
            gradient, hessian = self.derivatives(coefficients)
            step = [
                sum(row[column] * gradient[column] for column in range(self.size))
                for row in _inverse(hessian)
            ]
            if max(abs(value) for value in step) <= CONVERGENCE_TOLERANCE:
                converged = True
                break
            updated = self._damped(coefficients, step)
            if updated is None:
                # The penalized objective is strictly concave, so a Newton direction
                # that raises it at no step length has reached numerical precision.
                converged = True
                break
            coefficients = updated
        # The reported standard errors have to come from the coefficients returned.
        _, hessian = self.derivatives(coefficients)
        return coefficients, _inverse(hessian), iterations, converged

    def clustered_covariance(
        self,
        coefficients: Sequence[float],
        bread: Sequence[Sequence[float]],
        clusters: Sequence[Sequence[int]],
    ) -> list[list[float]]:
        """Sandwich covariance whose unit is the judged item, not the single verdict.

        Repeated verdicts on one item are correlated, so a covariance that counts them
        as independent rows reports standard errors that are too small. The meat sums
        each item's score before squaring it, so the within-item correlation is carried
        rather than discarded, with the usual `G / (G - 1)` small-sample correction.
        """

        meat = [[0.0] * self.size for _ in range(self.size)]
        for rows in clusters:
            score = [0.0] * self.size
            for row in rows:
                index = self.indices[row]
                feature = self.features[row]
                residual = self.targets[row] - _logistic(
                    coefficients[index] + coefficients[-1] * feature
                )
                score[index] += residual
                score[-1] += residual * feature
            for left in range(self.size):
                if score[left] == 0.0:
                    continue
                for right in range(self.size):
                    meat[left][right] += score[left] * score[right]
        correction = len(clusters) / (len(clusters) - 1)
        middle = [
            [
                sum(bread[row][inner] * meat[inner][column] for inner in range(self.size))
                for column in range(self.size)
            ]
            for row in range(self.size)
        ]
        return [
            [
                correction
                * sum(middle[row][inner] * bread[inner][column] for inner in range(self.size))
                for column in range(self.size)
            ]
            for row in range(self.size)
        ]

    def _damped(self, coefficients: Sequence[float], step: Sequence[float]) -> list[float] | None:
        """Halve the Newton step until it raises the penalized likelihood."""

        current = self.objective(coefficients)
        scale = 1.0
        for _ in range(_MAX_HALVINGS):
            candidate = [value + scale * move for value, move in zip(coefficients, step)]
            if all(isfinite(value) for value in candidate) and self.objective(candidate) >= current:
                return candidate
            scale /= 2.0
        return None


def length_controlled_win_rate(
    comparisons: Sequence[Mapping[str, Any] | PairwiseComparison],
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    ridge: float = DEFAULT_RIDGE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> LengthControlledReport:
    """Report raw and length-controlled win rates per system, plus the length bias.

    Every comparison names the candidate system, the recorded preference, and the
    length of both responses. The fit gives each candidate system one intercept and
    pools every verdict recorded for it, so the comparisons have to share one fixed
    baseline system for the reported rates to be comparable across systems; verdicts
    against different baselines would rank the baselines as much as the candidates.
    The controlled win rate of a system is the fitted preference at equal response
    lengths, and `length_controlled_delta` is how much of the raw margin the length
    term accounts for.

    The fit needs pairs that differ in length, and it needs that difference to vary
    within a system: when every recorded pair compares equally long responses there is
    nothing to attribute to length, and when every system answers at one fixed length
    ratio the length term and the intercepts explain the same thing, so the ridge
    penalty rather than the verdicts would set the controlled rates. Both inputs are
    refused instead of returning a penalty-determined rate under a controlled name.
    A single system whose ratio is fixed while another system's varies is still fitted:
    the shared coefficient is identified by the other system, so that system's rate is
    extrapolated to equal length rather than estimated from its own verdicts.

    `item_id` is the clustering unit of the reported intervals, so an item judged
    several times widens them instead of counting as several independent verdicts.
    Interval `method` says which standard error was reported: `wald-clustered` when
    the bounds cluster on the item, and `wald` when too few items were recorded to
    estimate the clustered covariance and the bounds stay model-based over rows.
    """

    if ridge <= 0.0:
        raise ValueError("Ridge penalty must be positive so a separable fit stays finite")
    if max_iterations < 1:
        raise ValueError("Newton iterations must be positive")
    records = [
        value if isinstance(value, PairwiseComparison) else PairwiseComparison.model_validate(value)
        for value in comparisons
    ]
    if len(records) < 2:
        raise ValueError("Length control requires at least two recorded comparisons")
    systems = sorted({record.system for record in records})
    if len(systems) > MAX_SYSTEMS:
        raise ValueError(f"Length control supports at most {MAX_SYSTEMS} systems")

    ratios = [log(record.candidate_length) - log(record.baseline_length) for record in records]
    # Scaled but not centered: a zero feature has to mean two responses of equal
    # length, or the counterfactual would sit at the dataset's average length gap.
    scale = sqrt(sum(ratio * ratio for ratio in ratios) / len(ratios))
    if scale <= 0.0:
        raise ValueError(
            "Length control requires recorded pairs whose responses differ in length; "
            "every recorded pair compares responses of the same length"
        )
    # The length feature also has to vary within a system. When every system answers
    # at one fixed ratio to the baseline, the feature column is a per-system constant:
    # it lies in the span of the intercepts, so no split between "this system is
    # better" and "this system is longer" fits the verdicts better than another and
    # only the ridge penalty would pick one. The equal-length counterfactual is then
    # the penalty's, not the data's, so the input is refused here too. Variation is
    # measured against the length scale, since ratios recorded on different lengths
    # of the same pair, such as 400/200 and 200/100, differ only by rounding.
    grouped: dict[str, list[float]] = {}
    for record, ratio in zip(records, ratios):
        grouped.setdefault(record.system, []).append(ratio)
    averages = {system: sum(group) / len(group) for system, group in grouped.items()}
    deviations = [ratio - averages[record.system] for record, ratio in zip(records, ratios)]
    within = sqrt(sum(value * value for value in deviations) / len(deviations))
    if within <= MIN_WITHIN_SYSTEM_VARIATION * scale:
        raise ValueError(
            "Length control requires a system judged at more than one length ratio; "
            "every system answered at one fixed ratio to the baseline, so length and "
            "system identity cannot be separated"
        )
    position = {system: index for index, system in enumerate(systems)}
    indices = [position[record.system] for record in records]
    features = [ratio / scale for ratio in ratios]
    targets = [record.preference for record in records]

    fit = _Fit(indices, features, targets, system_count=len(systems), ridge=ridge)
    coefficients, covariance, iterations, converged = fit.run(max_iterations)

    rows = len(records)
    clusters = _clusters(records, range(rows))
    # Items judged more than once make the item the unit of the standard errors. Below
    # one cluster per coefficient the sandwich has too little rank to invert the
    # correlation, so the model-based covariance is kept instead; those bounds rest on
    # rows, and reporting them as `wald` over rows keeps them from being read as
    # item-clustered. `items` still records how many items were judged.
    item_clustered = rows > len(clusters) > fit.size
    if item_clustered:
        covariance = fit.clustered_covariance(coefficients, covariance, clusters)
    method = "wald-clustered" if item_clustered else "wald"
    controlled_total = 0.0
    reports: list[SystemWinRate] = []
    for system, index in position.items():
        group = [row for row in range(rows) if indices[row] == index]
        raw = sum(targets[row] for row in group) / len(group)
        intercept = coefficients[index]
        controlled = _logistic(intercept)
        controlled_total += controlled * len(group)
        # Delta method on the logistic transform of this system's intercept.
        standard_error = sqrt(covariance[index][index]) * controlled * (1.0 - controlled)
        interval = wald_interval(
            controlled,
            standard_error,
            confidence=confidence,
            method=method,
            clusters=len(_clusters(records, group)) if item_clustered else len(group),
            observations=len(group),
        )
        reports.append(
            SystemWinRate(
                system=system,
                comparisons=len(group),
                ties=sum(1 for row in group if targets[row] == 0.5),
                raw_win_rate=raw,
                length_controlled_win_rate=controlled,
                length_controlled_delta=controlled - raw,
                # A win rate cannot leave [0, 1], while a Wald bound can.
                length_controlled_interval=interval.model_copy(
                    update={"low": max(0.0, interval.low), "high": min(1.0, interval.high)}
                ),
                intercept=intercept,
                mean_log_length_ratio=sum(ratios[row] for row in group) / len(group),
            )
        )
    reports.sort(key=lambda report: (-report.length_controlled_win_rate, report.system))

    raw_win_rate = sum(targets) / rows
    controlled_win_rate = controlled_total / rows
    items = {record.item_id for record in records if record.item_id is not None}
    return LengthControlledReport(
        comparisons=rows,
        items=len(items) or None,
        ties=sum(1 for target in targets if target == 0.5),
        raw_win_rate=raw_win_rate,
        length_controlled_win_rate=controlled_win_rate,
        length_controlled_delta=controlled_win_rate - raw_win_rate,
        length_bias=wald_interval(
            coefficients[-1],
            sqrt(covariance[-1][-1]),
            confidence=confidence,
            method=method,
            clusters=len(clusters) if item_clustered else rows,
            observations=rows,
        ),
        log_length_scale=scale,
        systems=reports,
        ridge=ridge,
        iterations=iterations,
        converged=converged,
    )
