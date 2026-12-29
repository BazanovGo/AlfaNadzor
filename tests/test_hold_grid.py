"""The holding time grid repeats the earlier rules at its ends. Hand-made arrays, no results."""

import numpy as np

from fw.regimes import economy, hold_grid, oos


def test_ends_of_the_grid_are_the_known_rules() -> None:
    rng = np.random.default_rng(8)
    n = 3000
    cross = rng.choice([-1.0, 0.0, 1.0], n, p=[0.1, 0.8, 0.1])
    adx, ones = rng.random(n), np.ones(n)
    segment = np.arange(n) // 700
    rule = economy._managed(cross, ones, ones, adx, ones, segment, 3, 0.0, 0.0, 0.0)
    assert np.array_equal(hold_grid.held_until(cross, adx, segment, 3, n), rule)
    for bars in (2, 14):
        timed = oos._timed(cross, segment, bars)
        assert np.array_equal(hold_grid.held_until(cross, adx, segment, 0, bars), timed)
