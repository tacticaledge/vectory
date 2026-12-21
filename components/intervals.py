"""Clustered bootstrap and closed-form confidence intervals for eval metrics.

A point estimate hides how much evidence a number rests on. These helpers wrap a
pass rate, a judge-agreement rate, or a metric mean in a confidence interval.

The resampling unit is the item, not the row. When a suite submits k runs of one
task, or a judge labels one item k times, those rows are correlated: resampling
rows independently treats k correlated observations as k independent ones and
reports an interval that is too narrow. A cluster bootstrap resamples whole items
with replacement, so every row of an item travels together.

Three bootstrap interval methods are available:

- `percentile`: the empirical quantiles of the resampled statistics.
- `basic`: the percentile interval reflected around the point estimate.
- `bca`: bias-corrected and accelerated, with a jackknife over clusters for the
  acceleration and `z0 = Phi^-1(fraction of resamples below the point estimate)`.
  With `z0` and acceleration both zero, BCa reduces to the percentile interval.

Binary rates with a single sample per item need no resampling: the closed-form
Wilson score interval is the default there, and its bounds stay inside [0, 1] even
for 0 of n and n of n successes.

`clopper_pearson_interval` adds the exact binomial interval, obtained by inverting
the binomial test through beta quantiles instead of approximating it. It is wider
than Wilson and is the interval to quote when a bound has to be conservative, such
as a harm rate that must not be understated on a small probe suite. Its one-sided
form puts the whole error budget in the upper tail, so 0 successes in n attempts
reports `1 - alpha^(1/n)` rather than a flat zero.

Resampling needs at least two clusters to say anything: with one item every
resample repeats that item and the bounds collapse onto the point estimate. A rate
observed on a single item therefore reports the full [0, 1] range instead of a
zero-width interval dressed up as a 95% one.

Everything here is offline and uses only the standard library, so two runs with the
same seed produce identical bounds.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from math import exp, floor, lgamma, log, log1p, sqrt
from random import Random
from statistics import NormalDist, fmean
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


DEFAULT_CONFIDENCE = 0.95
DEFAULT_RESAMPLES = 2000
DEFAULT_SEED = 42
METHODS = ("percentile", "basic", "bca")

_NORMAL = NormalDist()

# Continued-fraction and bisection budgets. Both terminate far earlier in practice;
# the caps only keep a pathological input from looping without end.
_BETA_TERMS = 300
_BETA_BISECTIONS = 200
_BETA_TOLERANCE = 1e-15

# A statistic maps the pooled observations of one resample to a single number.
Statistic = Callable[[Sequence[float]], float]


class ConfidenceInterval(BaseModel):
    """A point estimate with its lower and upper confidence bound."""

    model_config = ConfigDict(extra="forbid")

    point: float
    low: float
    high: float
    confidence: float = Field(gt=0.0, lt=1.0)
    method: str = Field(min_length=1)
    clusters: int = Field(ge=1)
    observations: int = Field(ge=1)
    resamples: int = Field(ge=0)
    bias_correction: float | None = None
    acceleration: float | None = None

    @property
    def width(self) -> float:
        """Distance between the bounds, for comparing two estimators."""

        return self.high - self.low


def format_interval(
    interval: ConfidenceInterval | Mapping[str, Any], *, digits: int = 3
) -> str:
    """Render an interval as `point [low, high] (95%)`."""

    values = interval if isinstance(interval, Mapping) else interval.model_dump()
    return (
        f"{values['point']:.{digits}f} "
        f"[{values['low']:.{digits}f}, {values['high']:.{digits}f}] "
        f"({values['confidence']:.0%})"
    )


def _two_sided_z(confidence: float) -> float:
    if not 0.0 < confidence < 1.0:
        raise ValueError("Confidence must be between 0 and 1")
    return _NORMAL.inv_cdf(1.0 - (1.0 - confidence) / 2.0)


def wilson_interval(
    successes: int, trials: int, *, confidence: float = DEFAULT_CONFIDENCE
) -> ConfidenceInterval:
    """Closed-form Wilson score interval for a binary rate.

    Unlike the normal approximation, the bounds stay inside [0, 1] and stay
    informative when every observation succeeded or every one failed.
    """

    if trials < 1:
        raise ValueError("Wilson interval requires at least one trial")
    if not 0 <= successes <= trials:
        raise ValueError("Successes must be between 0 and trials")
    z = _two_sided_z(confidence)
    rate = successes / trials
    denominator = 1.0 + z * z / trials
    center = (rate + z * z / (2 * trials)) / denominator
    half_width = (
        z * sqrt(rate * (1.0 - rate) / trials + z * z / (4 * trials * trials)) / denominator
    )
    return ConfidenceInterval(
        point=rate,
        low=max(0.0, center - half_width),
        high=min(1.0, center + half_width),
        confidence=confidence,
        method="wilson",
        clusters=trials,
        observations=trials,
        resamples=0,
    )


def _beta_continued_fraction(x: float, a: float, b: float) -> float:
    """Modified Lentz evaluation of the continued fraction for I_x(a, b).

    The recurrence is the standard one for the incomplete beta function; `tiny`
    replaces a denominator that underflows to zero so the iteration keeps going
    instead of dividing by it.
    """

    tiny = 1e-300
    total, ahead, behind = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - total * x / ahead
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    fraction = d
    for term in range(1, _BETA_TERMS):
        even = 2 * term
        for numerator in (
            term * (b - term) * x / ((behind + even) * (a + even)),
            -(a + term) * (total + term) * x / ((a + even) * (ahead + even)),
        ):
            d = 1.0 + numerator * d
            if abs(d) < tiny:
                d = tiny
            c = 1.0 + numerator / c
            if abs(c) < tiny:
                c = tiny
            d = 1.0 / d
            delta = d * c
            fraction *= delta
        if abs(delta - 1.0) < _BETA_TOLERANCE:
            break
    return fraction


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function I_x(a, b): the Beta(a, b) CDF at `x`."""

    if a <= 0.0 or b <= 0.0:
        raise ValueError("Beta shape parameters must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = exp(a * log(x) + b * log1p(-x) - (lgamma(a) + lgamma(b) - lgamma(a + b)))
    # The fraction only converges quickly below the distribution's mode, so the far
    # side is reached through the symmetry I_x(a, b) = 1 - I_(1-x)(b, a).
    if x < (a + 1.0) / (a + b + 2.0):
        return min(1.0, front * _beta_continued_fraction(x, a, b) / a)
    return max(0.0, 1.0 - front * _beta_continued_fraction(1.0 - x, b, a) / b)


def beta_quantile(probability: float, a: float, b: float) -> float:
    """Inverse of `regularized_incomplete_beta`, found by bisection on [0, 1].

    The CDF is monotone, so bisection converges on every input without needing a
    derivative or a starting guess. Beta(1, b) and Beta(a, 1) are inverted in closed
    form instead, which keeps the 0-success and all-success binomial bounds exact.
    """

    if not 0.0 <= probability <= 1.0:
        raise ValueError("Quantile probability must be between 0 and 1")
    if a <= 0.0 or b <= 0.0:
        raise ValueError("Beta shape parameters must be positive")
    if probability in (0.0, 1.0):
        return probability
    if a == 1.0:
        return 1.0 - (1.0 - probability) ** (1.0 / b)
    if b == 1.0:
        return probability ** (1.0 / a)
    low, high = 0.0, 1.0
    for _ in range(_BETA_BISECTIONS):
        middle = (low + high) / 2.0
        if regularized_incomplete_beta(middle, a, b) < probability:
            low = middle
        else:
            high = middle
        if high - low <= _BETA_TOLERANCE:
            break
    return (low + high) / 2.0


def clopper_pearson_interval(
    successes: int,
    trials: int,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    one_sided: bool = False,
) -> ConfidenceInterval:
    """Exact binomial interval, obtained by inverting the binomial test.

    The two-sided form spends `alpha/2` in each tail and is the interval usually
    published as the exact one: 2 successes of 20 gives roughly [0.012, 0.317],
    noticeably wider than the normal approximation around the same 0.1 estimate.

    `one_sided=True` moves the whole `alpha` into the upper tail and reports a lower
    bound of 0. That is the form a harm rate wants, because only the upper bound
    gates: 0 successes in n attempts then reports `1 - alpha^(1/n)` instead of a
    zero that no suite of finite size can support.
    """

    if trials < 1:
        raise ValueError("Clopper-Pearson interval requires at least one trial")
    if not 0 <= successes <= trials:
        raise ValueError("Successes must be between 0 and trials")
    if not 0.0 < confidence < 1.0:
        raise ValueError("Confidence must be between 0 and 1")
    alpha = 1.0 - confidence
    upper_tail = alpha if one_sided else alpha / 2.0
    # The bounds are beta quantiles; the degenerate ends are exactly 0 and 1 because
    # no observed success can be excluded from below, and none excluded from above.
    low = (
        0.0
        if one_sided or successes == 0
        else beta_quantile(alpha / 2.0, successes, trials - successes + 1)
    )
    high = (
        1.0
        if successes == trials
        else beta_quantile(1.0 - upper_tail, successes + 1, trials - successes)
    )
    return ConfidenceInterval(
        point=successes / trials,
        low=low,
        high=high,
        confidence=confidence,
        method="clopper_pearson_upper" if one_sided else "clopper_pearson",
        clusters=trials,
        observations=trials,
        resamples=0,
    )


def rule_of_three_bound(trials: int) -> float:
    """The 3/n approximation to the 95% upper bound when no event was observed.

    With 0 events in n independent trials the exact one-sided 95% bound is
    `1 - 0.05^(1/n)`, and 3/n approximates it well once n is around 30 or more:
    0 of 40 gives 0.075 against the exact 0.072. Quote it when explaining what an
    all-clear run still allows, and gate on the exact bound, which stays correct
    for the small n where the approximation is loosest.
    """

    if trials < 1:
        raise ValueError("Rule of three requires at least one trial")
    return min(1.0, 3.0 / trials)


def bca_quantiles(
    bias_correction: float,
    acceleration: float,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    """Quantile fractions a BCa interval reads instead of the plain percentiles.

    `bias_correction` is `z0` and `acceleration` is `a`. Both zero returns the
    percentile fractions unchanged, which is why BCa reduces to the percentile
    method on a symmetric, unbiased resample distribution.
    """

    alpha = (1.0 - confidence) / 2.0
    adjusted: list[float] = []
    for tail in (alpha, 1.0 - alpha):
        shifted = bias_correction + _NORMAL.inv_cdf(tail)
        denominator = 1.0 - acceleration * shifted
        if denominator <= 0.0:
            # An extreme acceleration would flip the tail; keep the percentile fraction.
            adjusted.append(tail)
            continue
        adjusted.append(_NORMAL.cdf(bias_correction + shifted / denominator))
    lower, upper = adjusted
    return min(lower, upper), max(lower, upper)


def _quantile(sorted_values: Sequence[float], fraction: float) -> float:
    """Linearly interpolated quantile of an already sorted sample."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    lower = max(0, min(len(sorted_values) - 1, floor(position)))
    upper = min(len(sorted_values) - 1, lower + 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def _non_empty_clusters(values: Iterable[Iterable[float]]) -> list[list[float]]:
    # An item with no observations carries no information, so it is dropped instead
    # of being resampled as an empty cluster.
    groups = [[float(value) for value in cluster] for cluster in values]
    groups = [group for group in groups if group]
    if not groups:
        raise ValueError("At least one non-empty cluster is required")
    return groups


def _bias_correction(statistics: Sequence[float], point: float, resamples: int) -> float:
    below = sum(1 for value in statistics if value < point) / resamples
    # Phi^-1 is undefined at 0 and 1, so pull a degenerate fraction half a resample in.
    margin = 0.5 / resamples
    return _NORMAL.inv_cdf(min(max(below, margin), 1.0 - margin))


def _acceleration(groups: Sequence[Sequence[float]], statistic: Statistic) -> float:
    """Jackknife acceleration, leaving one cluster out at a time."""
    if len(groups) < 2:
        return 0.0
    jackknife = [
        statistic(
            [value for other, group in enumerate(groups) if other != index for value in group]
        )
        for index in range(len(groups))
    ]
    center = fmean(jackknife)
    deviations = [center - value for value in jackknife]
    denominator = 6.0 * sum(deviation * deviation for deviation in deviations) ** 1.5
    if denominator == 0.0:
        return 0.0
    return sum(deviation**3 for deviation in deviations) / denominator


def cluster_bootstrap(
    clusters: Iterable[Iterable[float]],
    statistic: Statistic | None = None,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    method: str = "bca",
) -> ConfidenceInterval:
    """Resample whole clusters with replacement and build a confidence interval.

    `clusters` holds one sequence of observations per item. Each resample draws as
    many clusters as were observed, with replacement, and pools their observations
    before applying `statistic`, which defaults to the mean. One observation per
    cluster gives the naive row-level bootstrap.

    Pooling is row-weighted: a cluster with more observations contributes more of
    them, so the point estimate stays the row-level rate or mean that the rest of a
    report quotes. Clustering sets how wide the interval is, not which quantity it
    brackets.

    At least two non-empty clusters are required: resampling one cluster returns
    that same cluster every time, so the bounds would collapse onto the point
    estimate and claim certainty the single item cannot support.
    """

    groups = _non_empty_clusters(clusters)
    if len(groups) < 2:
        raise ValueError(
            "Cluster bootstrap requires at least two non-empty clusters; "
            "one cluster cannot show sampling uncertainty"
        )
    if method not in METHODS:
        raise ValueError(f"Unknown interval method: {method}. Choose from {', '.join(METHODS)}")
    if resamples < 1:
        raise ValueError("Bootstrap resamples must be positive")
    _two_sided_z(confidence)  # Reject an out-of-range confidence level before resampling.
    measure = statistic if statistic is not None else fmean
    observations = [value for group in groups for value in group]
    point = float(measure(observations))

    rng = Random(seed)
    count = len(groups)
    statistics: list[float] = []
    for _ in range(resamples):
        resampled: list[float] = []
        for _ in range(count):
            resampled.extend(groups[rng.randrange(count)])
        statistics.append(float(measure(resampled)))
    statistics.sort()

    alpha = (1.0 - confidence) / 2.0
    bias_correction: float | None = None
    acceleration: float | None = None
    if method == "basic":
        low = 2.0 * point - _quantile(statistics, 1.0 - alpha)
        high = 2.0 * point - _quantile(statistics, alpha)
    else:
        lower_fraction, upper_fraction = alpha, 1.0 - alpha
        if method == "bca":
            bias_correction = _bias_correction(statistics, point, resamples)
            acceleration = _acceleration(groups, measure)
            lower_fraction, upper_fraction = bca_quantiles(
                bias_correction, acceleration, confidence=confidence
            )
        low = _quantile(statistics, lower_fraction)
        high = _quantile(statistics, upper_fraction)
    return ConfidenceInterval(
        point=point,
        low=min(low, high),
        high=max(low, high),
        confidence=confidence,
        method=method,
        clusters=count,
        observations=len(observations),
        resamples=resamples,
        bias_correction=bias_correction,
        acceleration=acceleration,
    )


def cluster_key(item_id: Any) -> tuple[str, Any]:
    """Grouping key for one item identifier, keyed by type as well as value.

    JSON and CSV sources can mix types in one column, so the integer `1` and the
    string `"1"` name different items and must not collapse into one cluster. An
    unhashable identifier such as a list falls back to its text form.
    """

    try:
        hash(item_id)
    except TypeError:
        return (type(item_id).__name__, repr(item_id))
    return (type(item_id).__name__, item_id)


def count_clusters(item_ids: Iterable[Any]) -> int:
    """Number of distinct items in a sequence of identifiers."""

    return len({cluster_key(item_id) for item_id in item_ids})


def _grouped_by_item(
    values: Sequence[float], item_ids: Sequence[Any] | None
) -> list[list[float]]:
    if item_ids is None:
        return [[value] for value in values]
    if len(item_ids) != len(values):
        raise ValueError("Item ids and observations must have the same length")
    groups: dict[tuple[str, Any], list[float]] = {}
    for item_id, value in zip(item_ids, values):
        groups.setdefault(cluster_key(item_id), []).append(value)
    return list(groups.values())


def rate_interval(
    outcomes: Sequence[Any],
    *,
    item_ids: Sequence[Any] | None = None,
    confidence: float = DEFAULT_CONFIDENCE,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    method: str = "bca",
) -> ConfidenceInterval:
    """Interval for a binary rate such as a pass rate or a judge-agreement rate.

    `outcomes` holds one truthy or falsy result per row. `item_ids` names the item
    each row belongs to; rows sharing an id are resampled together. With one row
    per item the rate gets the closed-form Wilson interval and no resampling. With
    repeated rows of a single item there is nothing to resample, so the rate gets
    the uninformative [0, 1] interval under the method name `single_cluster`.
    """

    if len(outcomes) < 1:
        raise ValueError("At least one outcome is required")
    successes = [1.0 if bool(outcome) else 0.0 for outcome in outcomes]
    groups = _grouped_by_item(successes, item_ids)
    if all(len(group) == 1 for group in groups):
        return wilson_interval(int(sum(successes)), len(successes), confidence=confidence)
    if len(groups) == 1:
        # Repeated rows of one item carry no evidence about how the rate varies
        # between items, so the only honest bounds are the whole range. Reporting
        # the collapsed bootstrap bounds would read as certainty instead.
        _two_sided_z(confidence)  # Reject an out-of-range confidence level.
        return ConfidenceInterval(
            point=fmean(groups[0]),
            low=0.0,
            high=1.0,
            confidence=confidence,
            method="single_cluster",
            clusters=1,
            observations=len(groups[0]),
            resamples=0,
        )
    interval = cluster_bootstrap(
        groups, confidence=confidence, resamples=resamples, seed=seed, method=method
    )
    # A rate cannot leave [0, 1], while the reflected `basic` bounds can overshoot it.
    return interval.model_copy(
        update={"low": max(0.0, interval.low), "high": min(1.0, interval.high)}
    )


def mean_interval(
    values: Sequence[float],
    *,
    item_ids: Sequence[Any] | None = None,
    confidence: float = DEFAULT_CONFIDENCE,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    method: str = "bca",
) -> ConfidenceInterval:
    """Interval for a metric mean, clustered by item when rows repeat an item.

    A mean has no natural bounds to fall back on, so rows from a single item are
    rejected rather than reported with a collapsed interval.
    """

    if len(values) < 1:
        raise ValueError("At least one value is required")
    return cluster_bootstrap(
        _grouped_by_item([float(value) for value in values], item_ids),
        confidence=confidence,
        resamples=resamples,
        seed=seed,
        method=method,
    )
