"""Stage 5 mechanics: decisions use closed bars only and are filled at the next open."""

from pathlib import Path

import numpy as np
import yaml

from fw.regimes import economy, exit_grid
from fw.regimes.indicators import Bars
from fw.regimes.stage2 import Series

CONFIG = economy.settings(Path("configs/regimes_economy.yaml"))


def walk(n: int = 3000, stop: int | None = None) -> Series:
    """A random walk checks the arithmetic only. It is not market data."""
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    open_ = np.r_[100, close[:-1]] * np.exp(rng.normal(0, 0.001, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.002, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.002, n)))
    day, segment = np.arange(n) // 14, (np.arange(n) >= 1500).astype(int)
    x = [a[:stop] for a in (open_, high, low, close, np.ones(n), day)]
    return Series(Bars(*x), segment[:stop], day[:stop], day[:stop] * 0, day[:stop] * 0)


def test_decisions_do_not_read_the_future() -> None:
    whole = economy.decisions(walk(), CONFIG)
    assert set(whole) == set(economy.RULES)
    for stop in (700, 1400, 1501, 2222):
        for rule, x in economy.decisions(walk(stop=stop), CONFIG).items():
            assert np.array_equal(x, whole[rule][:stop]), rule
    assert all((x != 0).any() for x in whole.values())


def test_fills_at_the_next_open_and_trades_match_the_flow() -> None:
    s = walk()
    for rule, x in economy.decisions(s, CONFIG).items():
        p = economy.held(x, s.segment)
        assert p[1500] == p[1499] == p[-1] == 0  # nothing is held across a break in the data
        same = np.flatnonzero(p)
        assert np.array_equal(p[same], x[same - 1]), rule
        t = economy.trades(p, s.bars.open, s.bars.high, s.bars.low)
        points = economy.flow(p, s.bars.open) * s.bars.open
        starts, stops = t[:, 0].astype(int), t[:, 1].astype(int)
        by_hand = [points[a:b].sum() / s.bars.open[a] for a, b in zip(starts, stops, strict=True)]
        assert np.allclose(t[:, 3], by_hand), rule
        assert (t[:, 4] <= t[:, 3]).all() and (t[:, 5] >= t[:, 3]).all(), rule


def test_exits() -> None:
    n = 12
    cross = np.zeros(n)
    cross[1] = 1
    close = np.array([100, 101, 102, 104, 103, 101.5, 101, 100, 99, 98, 97, 96.0])
    seg, one = np.zeros(n, int), np.ones(n)
    adx = np.array([20, 21, 22, 23, 22, 21, 20, 19, 18, 17, 16, 15.0])
    fading = economy._managed(cross, close, one, adx, one, seg, 3, 0.0, 0.0, 0.0)
    assert np.flatnonzero(fading).tolist() == [1, 2, 3, 4, 5]
    risk = economy._managed(cross, close, one, adx, one * 2, seg, 0, 2.0, 3.0, 3.0)
    assert risk.tolist() == [0, 2, 2] + [0] * 9  # the target of 3 ATR is reached at bar 3
    top, low = np.full(n, 100.5), np.full(n, 98.0)
    faded = economy._fade(cross, np.r_[close[:2], 100, 100, 99, close[5:]], top, low, 3, seg)
    assert faded.tolist() == [0, 0, -1, -1] + [0] * 8


def test_grid_contains_the_stage5_rule_and_forward_choice_uses_the_past() -> None:
    cfg = exit_grid.Settings.model_validate(
        yaml.safe_load(Path("configs/regimes_exit_grid.yaml").read_text("utf-8"))
    )
    s = walk()
    found, plain = exit_grid.positions(s, cfg)
    known = economy.decisions(s, CONFIG)
    assert np.array_equal(found[cfg.variants.index((20, 14, 3))], known["fading_exit"])
    assert np.array_equal(plain[cfg.windows.index(20)], known["breakout"])
    years = np.repeat([2016, 2017, 2018, 2019], 50)
    x = np.random.default_rng(5).normal(0, 1, (4, 200))
    chosen, picks = exit_grid.forward(x, years, 2018)
    x[:, years == 2019] += 9
    assert exit_grid.forward(x, years, 2018)[1] == picks and len(chosen) == 100
