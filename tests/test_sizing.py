"""Trade size from past volatility on a small hand-made array, no market data and no results."""

import numpy as np

from fw.regimes import sizing


def test_size_uses_finished_days_only() -> None:
    rng = np.random.default_rng(2)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
    day = np.arange(400) // 4
    whole = sizing.size(close, day, 20, 0.15, 4)
    assert not whole[: 21 * 4].any() and whole[21 * 4 :].all()
    for n in (150, 201, 303):
        assert np.array_equal(sizing.size(close[:n], day[:n], 20, 0.15, 4), whole[:n])


def test_calmer_market_gets_a_larger_trade_up_to_the_cap() -> None:
    step = np.random.default_rng(4).normal(0, 0.01, 200)
    day = np.arange(200)
    rough, calm = (np.exp(np.cumsum(step * k)) for k in (1.0, 0.5))
    a, b = (sizing.size(x, day, 20, 0.15, 9) for x in (rough, calm))
    assert np.allclose(b[21:], 2 * a[21:])
    assert sizing.size(calm, day, 20, 0.15, 1).max() == 1
