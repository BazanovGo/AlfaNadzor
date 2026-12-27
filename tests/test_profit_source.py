"""Controls of the profit source on small hand-made arrays, no market data and no results."""

import numpy as np

from fw.regimes import economy, source


def test_own_holding_times_repeat_the_rule() -> None:
    rng = np.random.default_rng(5)
    n = 3000
    cross = rng.choice([-1.0, 0.0, 1.0], n, p=[0.1, 0.8, 0.1])
    adx, close, ones = rng.random(n), np.ones(n), np.ones(n)
    segment = np.arange(n) // 700
    rule = economy._managed(cross, close, ones, adx, ones, segment, 3, 0.0, 0.0, 0.0)
    _, bars = source.runs(rule, segment)
    assert np.array_equal(source.held_for(cross, segment, bars), rule)


def test_age_starts_at_the_fill_and_stops_at_a_break() -> None:
    open_ = np.array([100.0, 100.0, 110.0, 121.0, 121.0, 50.0])
    segment = np.array([0, 0, 0, 0, 1, 1])
    out = source.aged(np.array([0]), np.array([1.0]), np.array([0.1]), open_, segment, 4)
    assert np.allclose(out[0, :2], [1.0, 1.0])  # filled at the open of bar 1
    assert np.isnan(out[0, 2:]).all()


def test_holm_is_monotone() -> None:
    out = source.holm(dict(a=0.01, b=0.02, c=0.5))
    assert np.allclose([out["a"], out["b"], out["c"]], [0.03, 0.04, 0.5])
