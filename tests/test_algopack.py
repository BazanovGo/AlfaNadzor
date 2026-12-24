"""No generated prices. All observations are from the locally verified AlgoPack IS cache."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fw.backtest import execute
from fw.controls import controls, statistical_checks
from fw.core import Query
from fw.core.config import Instrument
from fw.core.statistics import adjusted
from fw.data import read
from fw.data.forts import Profile
from fw.data.series import continuous, views
from fw.features import vbt_ma
from fw.strategies import LookAhead, checked

INDEX = Path("data/forts-index.json")
pytestmark = pytest.mark.skipif(not INDEX.exists(), reason="Нужен кэш AlgoPack IS")


@pytest.fixture(scope="module")
def sample() -> tuple[Query, date, pd.DataFrame, int]:
    row = next(i for i in json.loads(INDEX.read_text(encoding="utf-8")) if "query" in i)
    q = Query.model_validate(row["query"])
    cutoff = date.fromisoformat(row["oos_from"])
    assert q.source == "algopack"
    return q, cutoff, read(q, before=cutoff), row["seed"]


@settings(deadline=None, max_examples=8)
@given(st.integers(min_value=0, max_value=10))
def test_partition(sample: tuple, extra: int) -> None:
    q, cutoff, raw, _ = sample
    days = sorted(set(raw.tradedate))
    before = days[max(1, len(days) - 1 - extra)]
    assert before < cutoff
    with pytest.MonkeyPatch.context() as mp:
        original = Path.read_bytes

        def guarded(path: Path) -> bytes:
            if path.suffix == ".parquet":
                assert date.fromisoformat(path.stem) < before
            return original(path)

        mp.setattr(Path, "read_bytes", guarded)
        assert read(q, before=before).tradedate.max() < before


@settings(deadline=None, max_examples=8)
@given(st.integers(min_value=2, max_value=1000))
def test_more_trials_never_help(sample: tuple, n: int) -> None:
    q, _, raw, seed = sample
    r = continuous(q, raw, q.tickers[0]).signal_close.pct_change().dropna().to_numpy()[:2048]
    a, b = [adjusted(r, count, 0.0, 199, seed) for count in (n, n + 1)]
    assert a["dsr"] >= b["dsr"] and a["p_adjusted"] <= b["p_adjusted"]


@settings(deadline=None, max_examples=8)
@given(st.integers(min_value=1, max_value=25), st.sampled_from([-1, 1]))
def test_trade_at_next_open(sample: tuple, i: int, side: int) -> None:
    q, _, raw, seed = sample
    bars = continuous(q, raw, q.tickers[0]).iloc[:100]
    sig = pd.Series(0, index=bars.index)
    sig.iloc[i] = side
    spec = Instrument(commission=0, slippage_ticks=1)
    if bars.minstep.isna().all():
        # ISS has no archived tick size: points before costs work, RUB must stay closed.
        gross, orders = execute(bars, sig, spec, False, seed, points=True)
        assert orders.entry.iloc[0] == bars.begin.iloc[i + 1]
        assert gross.iloc[: i + 1].eq(0).all()
        for charge in (False, True):
            with pytest.raises(ValueError, match="спецификации"):
                execute(bars, sig, spec, charge, seed)
        return
    gross, orders = execute(bars, sig, spec, False, seed)
    net, _ = execute(bars, sig, spec, True, seed)
    assert orders.entry.iloc[0] == bars.begin.iloc[i + 1]
    assert gross.iloc[: i + 1].eq(0).all() and net.sum() < gross.sum()


@settings(deadline=None, max_examples=8)
@given(st.integers(min_value=50, max_value=120))
def test_no_future(sample: tuple, n: int) -> None:
    q, _, raw, _ = sample
    ticker = q.tickers[0]
    tf = tuple(str(v) + "min" for v in Profile.load(Path("configs/forts.yaml")).timeframes.values())
    x = raw.iloc[: 2 * n]
    a = views(q, x.iloc[:n], tf)[ticker]
    b = views(q, x, tf)[ticker].loc[a.index]
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_series_equal(vbt_ma(a.close, 5), vbt_ma(b.close, 5))

    def bad(view: dict, params: dict) -> dict[str, Any]:
        return {k: np.sign(v.close.shift(-1) - v.close).fillna(0) for k, v in view.items()}

    with pytest.raises(LookAhead):
        checked(bad, {ticker: b}, {})


def test_controls(sample: tuple) -> None:
    q, _, raw, seed = sample
    assert controls(q, raw, seed)["passed"]


def test_control_alarm_counts_the_series_checked_together(sample: tuple) -> None:
    q, _, raw, seed = sample
    ticker = q.tickers[0]
    close = continuous(q, raw, ticker).signal_close
    one, many = (statistical_checks(close, ticker, seed, False, n) for n in (1, 42))
    assert many["null_test"]["p_adjusted"] >= one["null_test"]["p_adjusted"]
    # The sensitivity test is not weakened.
    assert many["effect_test"] == one["effect_test"]
