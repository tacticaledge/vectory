"""
Tests for clustered bootstrap and closed-form confidence intervals.
"""

import json
from math import comb, sqrt
from statistics import NormalDist, fmean

import pytest

from components.intervals import (
    bca_quantiles,
    beta_quantile,
    clopper_pearson_interval,
    cluster_bootstrap,
    cluster_key,
    count_clusters,
    format_interval,
    mean_interval,
    rate_interval,
    regularized_incomplete_beta,
    rule_of_three_bound,
    wald_interval,
    wilson_interval,
)


# Ten items, three perfectly correlated runs each: eight items always pass, two
# always fail. Row-level resampling would read this as 30 independent runs.
CORRELATED_ITEMS = [[1.0, 1.0, 1.0]] * 8 + [[0.0, 0.0, 0.0]] * 2

# Symmetric around its mean, so the jackknife acceleration is zero and the
# resampled means are centered on the point estimate.
SYMMETRIC_VALUES = [-4.1, -3.2, -2.05, -1.07, 0.0, 1.07, 2.05, 3.2, 4.1]


def test_wilson_interval_matches_the_closed_form():
    successes, trials = 8, 10
    z = NormalDist().inv_cdf(0.975)
    rate = successes / trials
    denominator = 1 + z * z / trials
    center = (rate + z * z / (2 * trials)) / denominator
    half_width = z * sqrt(rate * (1 - rate) / trials + z * z / (4 * trials * trials)) / denominator

    interval = wilson_interval(successes, trials)

    assert interval.point == pytest.approx(0.8)
    assert interval.low == pytest.approx(center - half_width, abs=1e-9)
    assert interval.high == pytest.approx(center + half_width, abs=1e-9)
    assert interval.method == "wilson"
    assert interval.resamples == 0


def test_wilson_interval_stays_inside_zero_and_one_at_the_edges():
    none_passed = wilson_interval(0, 12)
    all_passed = wilson_interval(12, 12)

    assert none_passed.low == 0.0
    assert 0.0 < none_passed.high < 1.0
    assert 0.0 < all_passed.low < 1.0
    assert all_passed.high == 1.0


# Exact (Clopper-Pearson) 95% bounds for 2 successes in 20 trials, which agree with
# the (0.0123, 0.3170) pair usually tabulated for this case.
PUBLISHED_EXACT_2_OF_20 = (0.01234853, 0.31698271)


def _binomial_tail(successes, trials, probability, *, at_most):
    """Exact binomial tail probability, summed term by term from the pmf."""
    indices = range(successes + 1) if at_most else range(successes, trials + 1)
    return sum(
        comb(trials, i) * probability**i * (1.0 - probability) ** (trials - i) for i in indices
    )


def test_clopper_pearson_matches_published_exact_bounds():
    interval = clopper_pearson_interval(2, 20)

    assert interval.point == pytest.approx(0.1)
    assert interval.low == pytest.approx(PUBLISHED_EXACT_2_OF_20[0], abs=1e-6)
    assert interval.high == pytest.approx(PUBLISHED_EXACT_2_OF_20[1], abs=1e-6)
    assert interval.method == "clopper_pearson"
    assert interval.resamples == 0


@pytest.mark.parametrize("successes,trials", [(2, 20), (7, 13), (1, 100), (45, 90)])
def test_clopper_pearson_bounds_invert_the_binomial_test(successes, trials):
    interval = clopper_pearson_interval(successes, trials)

    # Each bound is the proportion that puts exactly alpha/2 in the tail beyond the
    # observation, which is the definition the beta quantiles stand in for.
    assert _binomial_tail(successes, trials, interval.low, at_most=False) == pytest.approx(
        0.025, abs=1e-9
    )
    assert _binomial_tail(successes, trials, interval.high, at_most=True) == pytest.approx(
        0.025, abs=1e-9
    )


@pytest.mark.parametrize("trials", [5, 40, 300])
def test_zero_successes_reports_the_exact_one_sided_bound(trials):
    interval = clopper_pearson_interval(0, trials, one_sided=True)

    assert interval.point == 0.0
    assert interval.low == 0.0
    assert interval.high == pytest.approx(1.0 - 0.05 ** (1.0 / trials), abs=1e-12)
    assert interval.method == "clopper_pearson_upper"
    # The one-sided bound spends the whole error budget upward, so it sits below the
    # two-sided bound while still refusing to call an unobserved rate zero.
    assert 0.0 < interval.high < clopper_pearson_interval(0, trials).high


def test_rule_of_three_tracks_the_exact_zero_success_bound():
    assert rule_of_three_bound(40) == pytest.approx(0.075)
    assert rule_of_three_bound(2) == 1.0

    exact = clopper_pearson_interval(0, 40, one_sided=True).high
    assert exact == pytest.approx(0.0722, abs=1e-4)
    # Close enough to quote, loose enough that the gate uses the exact bound.
    assert rule_of_three_bound(40) > exact
    assert rule_of_three_bound(40) - exact < 0.005


def test_exact_bounds_contain_the_wilson_interval_and_the_degenerate_ends():
    exact = clopper_pearson_interval(2, 20)
    wilson = wilson_interval(2, 20)

    assert exact.low < wilson.low and exact.high > wilson.high
    assert clopper_pearson_interval(0, 12).low == 0.0
    assert clopper_pearson_interval(12, 12).high == 1.0
    assert 0.0 < clopper_pearson_interval(12, 12).low < 1.0


def test_incomplete_beta_and_its_inverse_agree_with_the_closed_forms():
    # I_x(1, b) = 1 - (1 - x)^b and I_x(a, 1) = x^a have closed forms to check against.
    assert regularized_incomplete_beta(0.3, 1.0, 5.0) == pytest.approx(1.0 - 0.7**5, abs=1e-12)
    assert regularized_incomplete_beta(0.3, 4.0, 1.0) == pytest.approx(0.3**4, abs=1e-12)
    assert regularized_incomplete_beta(0.0, 2.0, 3.0) == 0.0
    assert regularized_incomplete_beta(1.0, 2.0, 3.0) == 1.0
    # Beta(a, b) with integer shapes is symmetric under swapping both at 1 - x.
    assert regularized_incomplete_beta(0.4, 3.0, 7.0) == pytest.approx(
        1.0 - regularized_incomplete_beta(0.6, 7.0, 3.0), abs=1e-12
    )

    for probability in (0.025, 0.5, 0.975):
        quantile = beta_quantile(probability, 3.0, 7.0)
        assert regularized_incomplete_beta(quantile, 3.0, 7.0) == pytest.approx(
            probability, abs=1e-12
        )


def test_exact_bounds_keep_their_precision_deep_in_the_tail():
    # A large suite pushes the bounds down to the 1e-4 range, where a bound is only
    # useful if it is accurate relatively and not merely to some absolute step size.
    # Beta(1, b) and Beta(a, 1) invert in closed form, and the 0-success and
    # all-success binomial bounds land exactly on those two shapes.
    assert beta_quantile(0.025, 1.0, 10_000.0) == pytest.approx(
        1.0 - 0.975 ** (1 / 10_000), rel=1e-12
    )
    assert beta_quantile(0.975, 10_000.0, 1.0) == pytest.approx(
        0.975 ** (1 / 10_000), rel=1e-12
    )

    clean = clopper_pearson_interval(0, 10_000, one_sided=True).high
    assert clean == pytest.approx(1.0 - 0.05 ** (1 / 10_000), rel=1e-12)
    assert 0.0 < clean < 1e-3

    # The general shapes have no closed form, so the bound is checked by putting it
    # back through the CDF it inverts, which must return the requested 95% there.
    upper = clopper_pearson_interval(1, 10_000, one_sided=True).high
    assert regularized_incomplete_beta(upper, 2.0, 9_999.0) == pytest.approx(0.95, rel=1e-9)
    assert 0.0 < upper < 1e-3


def test_invalid_exact_interval_inputs_are_rejected():
    with pytest.raises(ValueError):
        clopper_pearson_interval(1, 0)
    with pytest.raises(ValueError):
        clopper_pearson_interval(3, 2)
    with pytest.raises(ValueError):
        clopper_pearson_interval(1, 2, confidence=0.0)
    with pytest.raises(ValueError):
        rule_of_three_bound(0)
    with pytest.raises(ValueError):
        beta_quantile(1.5, 2.0, 3.0)
    with pytest.raises(ValueError):
        beta_quantile(0.5, 0.0, 3.0)
    with pytest.raises(ValueError):
        regularized_incomplete_beta(0.5, 2.0, -1.0)


def test_cluster_bootstrap_is_wider_than_row_level_bootstrap():
    clustered = cluster_bootstrap(CORRELATED_ITEMS, resamples=2000, seed=11)
    rows = [[value] for item in CORRELATED_ITEMS for value in item]
    naive = cluster_bootstrap(rows, resamples=2000, seed=11)

    assert clustered.clusters == 10
    assert clustered.observations == 30
    assert naive.clusters == 30
    assert clustered.point == pytest.approx(naive.point)
    # Correlated runs carry less evidence than the row count suggests.
    assert clustered.width > naive.width
    assert clustered.low < naive.low
    assert clustered.high >= naive.high


def test_bca_quantiles_reduce_to_the_percentile_fractions():
    assert bca_quantiles(0.0, 0.0) == pytest.approx((0.025, 0.975), abs=1e-12)
    assert bca_quantiles(0.0, 0.0, confidence=0.9) == pytest.approx((0.05, 0.95), abs=1e-12)
    # A positive bias correction shifts both fractions up.
    lower, upper = bca_quantiles(0.2, 0.0)
    assert lower > 0.025 and upper > 0.975


def test_bca_matches_the_percentile_interval_on_a_symmetric_fixture():
    bca = cluster_bootstrap(
        [[value] for value in SYMMETRIC_VALUES], resamples=2000, seed=5, method="bca"
    )
    percentile = cluster_bootstrap(
        [[value] for value in SYMMETRIC_VALUES], resamples=2000, seed=5, method="percentile"
    )

    assert bca.acceleration == pytest.approx(0.0, abs=1e-9)
    assert bca.bias_correction == pytest.approx(0.0, abs=0.01)
    assert percentile.bias_correction is None
    # A finite resample leaves z0 near zero rather than exactly zero, so the bounds
    # land within a fraction of a percent of the percentile bounds.
    assert bca.low == pytest.approx(percentile.low, abs=0.02)
    assert bca.high == pytest.approx(percentile.high, abs=0.02)


def test_basic_interval_reflects_the_percentile_interval():
    basic = cluster_bootstrap(CORRELATED_ITEMS, resamples=500, seed=3, method="basic")
    percentile = cluster_bootstrap(CORRELATED_ITEMS, resamples=500, seed=3, method="percentile")

    assert basic.point == pytest.approx(percentile.point)
    assert basic.low == pytest.approx(2 * percentile.point - percentile.high)
    assert basic.high == pytest.approx(2 * percentile.point - percentile.low)


def test_same_seed_reproduces_identical_bounds():
    first = cluster_bootstrap(CORRELATED_ITEMS, resamples=2000, seed=1234)
    second = cluster_bootstrap(CORRELATED_ITEMS, resamples=2000, seed=1234)
    other_seed = cluster_bootstrap(CORRELATED_ITEMS, resamples=2000, seed=99)

    assert json.dumps(first.model_dump()) == json.dumps(second.model_dump())
    assert (other_seed.low, other_seed.high) != (first.low, first.high)


def test_rate_interval_uses_wilson_for_one_sample_per_item():
    outcomes = [True] * 8 + [False] * 2

    without_items = rate_interval(outcomes)
    with_unique_items = rate_interval(outcomes, item_ids=list(range(10)))

    assert without_items.method == "wilson"
    assert with_unique_items.method == "wilson"
    assert without_items.model_dump() == with_unique_items.model_dump()
    assert without_items.low == pytest.approx(wilson_interval(8, 10).low)


def test_rate_interval_clusters_repeated_samples_of_one_item():
    outcomes = [bool(value) for item in CORRELATED_ITEMS for value in item]
    item_ids = [index // 3 for index in range(30)]

    clustered = rate_interval(outcomes, item_ids=item_ids, resamples=2000, seed=11)
    pooled = rate_interval(outcomes)

    assert clustered.method == "bca"
    assert clustered.clusters == 10
    assert clustered.point == pytest.approx(pooled.point)
    # Treating 30 correlated rows as independent understates the uncertainty.
    assert clustered.width > pooled.width


def test_rate_interval_keeps_the_row_level_rate_when_items_repeat_unevenly():
    # One item ran twenty times and passed, another ran once and failed. The
    # estimand is the fraction of rows that pass, so the point estimate stays at
    # 20/21 rather than being re-weighted to one vote per item. Clustering changes
    # how wide the interval is, not which quantity it brackets.
    outcomes = [True] * 20 + [False]
    item_ids = ["a"] * 20 + ["b"]

    clustered = rate_interval(outcomes, item_ids=item_ids, resamples=1000, seed=6)
    rows = rate_interval(outcomes)

    assert clustered.clusters == 2
    assert clustered.observations == 21
    assert clustered.point == pytest.approx(20 / 21)
    assert clustered.point == pytest.approx(rows.point)
    # Twenty correlated rows of one item carry less evidence than 21 independent ones.
    assert clustered.width > rows.width


def test_rate_interval_keeps_mixed_type_item_ids_in_separate_clusters():
    # A JSON column may hold the integer 1 in one row and the string "1" in
    # another; those name different items and must not collapse into one cluster.
    outcomes = [True, False, True, False]

    mixed = rate_interval(outcomes, item_ids=[1, "1", 2, "2"])
    unique = rate_interval(outcomes, item_ids=["a", "b", "c", "d"])

    assert count_clusters([1, "1", 2, "2"]) == 4
    assert mixed.clusters == 4
    assert mixed.method == "wilson"
    assert mixed.model_dump() == unique.model_dump()


def test_cluster_key_separates_types_and_accepts_unhashable_ids():
    assert cluster_key(1) != cluster_key("1")
    assert cluster_key(True) != cluster_key(1)
    assert cluster_key(["a", "b"]) == cluster_key(["a", "b"])
    assert count_clusters([["a"], ["a"], ["b"]]) == 2


def test_rate_interval_keeps_bounds_inside_zero_and_one():
    outcomes = [bool(value) for item in CORRELATED_ITEMS for value in item]
    item_ids = [index // 3 for index in range(30)]

    basic = rate_interval(
        outcomes, item_ids=item_ids, resamples=500, seed=2, method="basic"
    )

    assert 0.0 <= basic.low <= basic.point <= basic.high <= 1.0


def test_rate_interval_reports_the_full_range_for_a_single_item():
    # Four correlated rows of one item: every resample would return that same item,
    # so a bootstrap would report a zero-width 95% interval.
    single = rate_interval([True, True, True, False], item_ids=["a"] * 4)

    assert single.method == "single_cluster"
    assert single.point == pytest.approx(0.75)
    assert (single.low, single.high) == (0.0, 1.0)
    assert single.clusters == 1
    assert single.observations == 4
    assert single.resamples == 0


def test_single_cluster_bootstrap_is_rejected():
    with pytest.raises(ValueError):
        cluster_bootstrap([[1.0, 0.0, 1.0]])
    with pytest.raises(ValueError):
        mean_interval([0.2, 0.9, 0.5], item_ids=["a", "a", "a"])


def test_mean_interval_brackets_a_metric_mean():
    values = [0.2, 0.4, 0.6, 0.8, 0.9, 0.3, 0.5, 0.7]

    interval = mean_interval(values, resamples=500, seed=7)

    assert interval.point == pytest.approx(fmean(values))
    assert interval.low < interval.point < interval.high
    assert interval.clusters == len(values)


def test_mean_interval_widens_when_rows_repeat_an_item():
    values = [0.2, 0.2, 0.2, 0.9, 0.9, 0.9, 0.5, 0.5, 0.5]
    item_ids = ["a", "a", "a", "b", "b", "b", "c", "c", "c"]

    clustered = mean_interval(values, item_ids=item_ids, resamples=1000, seed=7)
    rows = mean_interval(values, resamples=1000, seed=7)

    assert clustered.clusters == 3
    assert clustered.width > rows.width


def test_wald_interval_is_symmetric_around_the_estimate():
    interval = wald_interval(2.0, 0.5, clusters=100, observations=100)

    assert interval.point == 2.0
    assert interval.low == pytest.approx(2.0 - NormalDist().inv_cdf(0.975) * 0.5)
    assert interval.high == pytest.approx(2.0 + NormalDist().inv_cdf(0.975) * 0.5)
    assert interval.method == "wald"
    assert interval.resamples == 0
    # A caller that can cluster its standard error only sometimes names which one
    # these bounds came from.
    assert (
        wald_interval(2.0, 0.5, method="wald-clustered", clusters=10, observations=100).method
        == "wald-clustered"
    )
    # A known standard error of zero is a point, not a missing interval.
    assert wald_interval(2.0, 0.0, clusters=1, observations=1).width == 0.0


def test_format_interval_renders_point_bounds_and_confidence():
    assert format_interval(wilson_interval(8, 10)) == "0.800 [0.490, 0.943] (95%)"
    assert format_interval(wilson_interval(8, 10).model_dump()) == "0.800 [0.490, 0.943] (95%)"
    assert format_interval(wilson_interval(1, 2), digits=2) == "0.50 [0.09, 0.91] (95%)"


def test_invalid_interval_inputs_are_rejected():
    with pytest.raises(ValueError):
        wilson_interval(3, 2)
    with pytest.raises(ValueError):
        wilson_interval(1, 0)
    with pytest.raises(ValueError):
        wilson_interval(1, 2, confidence=1.0)
    with pytest.raises(ValueError):
        cluster_bootstrap([])
    with pytest.raises(ValueError):
        cluster_bootstrap(CORRELATED_ITEMS, method="studentized")
    with pytest.raises(ValueError):
        cluster_bootstrap(CORRELATED_ITEMS, resamples=0)
    with pytest.raises(ValueError):
        rate_interval([])
    with pytest.raises(ValueError):
        rate_interval([True, False], item_ids=["a"])
    with pytest.raises(ValueError):
        wald_interval(1.0, -0.1, clusters=10, observations=10)
    with pytest.raises(ValueError):
        wald_interval(float("nan"), 0.1, clusters=10, observations=10)
