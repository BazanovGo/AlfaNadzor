"""Accounting and causality of trade patterns. No simulated quotes."""

import pandas as pd
import pytest

from fw.agent import DEMO, PointStudy
from fw.backtest import execute
from fw.core import strategies
from fw.core.config import Instrument
from fw.data import ROOT, read
from fw.data.series import continuous, views
from fw.reporting.figures import VERDICTS
from fw.research.anatomy import FACTORS, features, positions, streaks, study_trades


def ledger(rows: list[tuple[str, float, bool, bool, bool]]) -> pd.DataFrame:
    clock = pd.date_range("2023-02-13 10:00", periods=len(rows) + 1, freq="h", tz="Europe/Moscow")
    return pd.DataFrame(
        [
            dict(ticker="BR", side=s, entry=clock[i], exit=clock[i + 1], closed=c, roll_in=a)
            | dict(roll_out=b, bars=1, hours=1.0, mae=min(x, 0), mfe=max(x, 0), cost=0.0, pnl=x)
            for i, (s, x, c, a, b) in enumerate(rows)
        ]
    ).assign(period="IS", mode="net")


def test_rolls_and_streaks() -> None:
    x = ledger(
        [
            ("Long", -1, True, False, True),
            ("Long", -2, True, True, False),
            ("Short", -3, True, False, False),
            ("Long", 4, True, False, False),
            ("Short", 9, False, False, False),
        ]
    )
    p = positions(x)
    assert p.pnl.tolist() == [-3, -3, 4] and p.id.tolist() == [0, 2, 3]
    assert p.mae.iloc[0] == -3
    run = streaks(p)[0]
    assert (run["n"], run["pnl"], run["first_id"], run["last_id"]) == (2, -6, 0, 2)


def test_oos_is_refused() -> None:
    x = ledger([("Long", 1, True, False, False)]).assign(period="OOS")
    with pytest.raises(ValueError, match="IS"):
        study_trades(x, {}, seed=1, draws=99, unit="RUB")


def test_features_are_causal_on_real_bars() -> None:
    import yaml

    q = PointStudy.model_validate(yaml.safe_load(DEMO)).data
    if not (ROOT / q.key).exists():
        pytest.skip("Run alfanadzor setup --quotes demo")
    raw = read(q)
    bars = continuous(q, raw, "BR")
    signal = strategies.get("ma_cross")(views(q, raw, ()), {"fast": 10, "slow": 60})["BR"]
    signal.iloc[-2:] = 0
    spec = Instrument(commission=0, slippage_ticks=1)
    _, trades = execute(bars, signal, spec, False, 1, points=True)
    p = positions(trades)
    full = features(p, {"BR": bars})
    raw_columns = ["previous", "streak", "trend"]
    for i in (5, 20, 40):
        # Nothing after the signal bar may change what a filter would have seen.
        seen = bars.loc[bars.index < p.entry[i]]
        part = features(p.iloc[: i + 1], {"BR": seen})
        assert part.loc[i, raw_columns].equals(full.loc[i, raw_columns])
        # Always in the market: the previous exit shares this open and is still unknown.
        known = p.loc[p.exit <= seen.index[-1], "pnl"]
        assert full.previous[i] == ("прибыль" if known.iloc[-1] > 0 else "убыток")
    report = study_trades(
        trades.assign(period="IS", mode="gross"), {"BR": bars}, seed=1, draws=99, unit="пункты"
    )
    total = p.pnl.sum()
    assert report["factors"] and report["questions"][-1]["topic"] == "Следующий шаг"
    for f in report["factors"]:
        assert f["key"] in FACTORS and f["p"] <= f["p_holm"] <= 1
        for g in f["groups"]:
            assert g["pnl"] + g["rest"] == pytest.approx(total)
    text = str(report["questions"])
    assert not any(VERDICTS[k][0] in text for k in ("REJECT", "WEAK", "STRONG"))
