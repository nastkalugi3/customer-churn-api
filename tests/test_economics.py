"""Tests of the costs, the threshold and the statistics of the comparison."""
import numpy as np
import pytest

from economics import Costs, best_threshold, customer_profit


def test_threshold_is_the_break_even_point():
    costs = Costs(churner_gain=5, needless_offer=1)
    p = costs.threshold
    assert p == pytest.approx(1 / 6)
    assert p * costs.churner_gain == pytest.approx((1 - p) * costs.needless_offer)


@pytest.mark.parametrize("bad", [(0, 1), (5, 0), (-1, 1)])
def test_costs_must_be_positive(bad):
    with pytest.raises(ValueError):
        Costs(*bad)


def test_profit_counts_only_contacted_customers():
    profit = customer_profit(np.array([1, 1, 0, 0]), np.array([True, False, True, False]), Costs(5, 1))
    assert profit.tolist() == [5, 0, -1, 0]


def test_best_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    costs = Costs(3, 1)
    for _ in range(20):
        p = rng.random(60).round(1)  # many ties
        y = (rng.random(60) < p).astype(int)
        best = customer_profit(y, p >= best_threshold(y, p, costs), costs).sum()
        assert best == max(customer_profit(y, p >= t, costs).sum() for t in [*np.unique(p), 2])


def test_nobody_is_contacted_when_nobody_leaves():
    p = np.array([0.1, 0.9])
    assert not (p >= best_threshold(np.zeros(2), p, Costs())).any()


def test_calibration_slope_and_interval():
    compare = pytest.importorskip("evaluation.compare")
    rng = np.random.default_rng(0)
    logit = rng.normal(0, 1.5, 50_000)
    y = (rng.random(50_000) < 1 / (1 + np.exp(-logit))).astype(int)
    assert compare.calibration_slope(y, 1 / (1 + np.exp(-logit))) == pytest.approx(1, abs=0.05)
    assert compare.calibration_slope(y, 1 / (1 + np.exp(-2 * logit))) == pytest.approx(0.5, abs=0.03)
    mean, low, high = compare.corrected_interval(np.array([0.01, 0.02, 0.03]), 0.2)
    assert low < mean < high and mean == pytest.approx(0.02)
