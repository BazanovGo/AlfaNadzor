"""Only cached AlgoPack observations are used in execution tests."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fw.backtest import execute
from fw.cli import parser
from fw.controls.points import ROOT, boundary, load_bars
from fw.core.config import Instrument
from fw.data.forts import Profile


def test_units_are_explicit() -> None:
    assert parser().parse_args(["controls", "--points"]).points
    assert not parser().parse_args(["controls"]).points


@pytest.mark.skipif(not (ROOT / "rolls.csv").exists(), reason="Нужен локальный кэш RFUD")
@pytest.mark.parametrize("ticker", ["TTF", "Si", "UCNY"])
def test_accounting_in_points(ticker: str) -> None:
    p = Profile.load(Path("configs/forts.yaml"))
    days = sorted(
        pd.read_parquet(ROOT / ticker / "M5.parquet", columns=["tradedate"]).tradedate.unique()
    )
    split = boundary(days, p)
    frame = load_bars(ROOT / ticker, "M15", split)
    assert frame.tradedate.max() < split
    idx = np.flatnonzero(frame.sequential if ticker == "TTF" else frame.roll)[0]
    bars = frame.iloc[idx - 4 : idx + 5]
    spec = Instrument(commission=0, slippage_ticks=1)
    target = pd.Series(1, index=bars.index)
    target.iloc[-2:] = 0
    flow, trades = execute(bars, target, spec, False, p.seed, points=True)
    expected = bars.old_open.iloc[4] - bars.open.iloc[1] + bars.open.iloc[-1] - bars.open.iloc[4]
    assert np.isclose(flow.sum(), expected)
    assert trades.slippage_ticks.sum() == 4
    assert trades.unit.eq("points").all() and not trades.costs_applied.any()
    assert trades.exit.iloc[0] == bars.old_begin.iloc[4]
    assert trades.entry.iloc[1] == bars.begin.iloc[4]
    if ticker == "TTF":
        assert trades.entry.iloc[1] - trades.exit.iloc[0] == pd.Timedelta(minutes=15)
    with pytest.raises(ValueError, match="MINSTEP"):
        execute(bars, target, spec, True, p.seed, points=True)
    # Reverse at a roll. The raw series gap must not enter either direction.
    target.iloc[3:-2] = -1
    reverse, legs = execute(bars, target, spec, False, p.seed, points=True)
    assert legs.side.tolist() == ["Long", "Short"]
    assert legs.slippage_ticks.sum() == 4
    assert np.isclose(
        reverse.sum(),
        bars.old_open.iloc[4] - bars.open.iloc[1] + bars.open.iloc[4] - bars.open.iloc[-1],
    )
