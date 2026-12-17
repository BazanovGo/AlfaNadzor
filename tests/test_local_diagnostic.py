"""Regression checks using the local MOEX cache only. Never substitutes for fw controls."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fw.data.forts import Profile

ROOT = Path("data/group1/session_diagnostic")
PROFILE = Profile.load(Path("configs/forts.yaml"))
pytestmark = pytest.mark.skipif(
    not (ROOT / "rolls.csv").exists(), reason="Local diagnostic series unavailable"
)


def test_actual_roll_exceptions() -> None:
    log = pd.read_csv(ROOT / "rolls.csv")
    si = log[(log.old == "SiZ7_2017") & (log.new == "SiH8_2018")].iloc[0]
    assert si.candidate == "2017-12-18"
    assert si.shared_minutes > 0 and si.old_time == si.new_time
    assert si.missing_daily_pairs == 0
    br = log.loc[log.old == "BRZ7_2017"].iloc[0]
    assert br.new == "BRF8_2018" and br.expiry == "2017-12-01"
    ttf = log[(log.old == "FFZ5") & (log.new == "FFF6")].iloc[0]
    assert ttf.shared_minutes == 0 and ttf["mode"] == "sequential_scenario"
    assert pd.Timestamp(ttf.new_time) - pd.Timestamp(ttf.old_time) == pd.Timedelta(minutes=15)
    assert pd.Timestamp(ttf.old_time).date().isoformat() == "2025-12-24"
    for symbol, amount in [(ttf.old, ttf.old_minute_volume), (ttf.new, ttf.new_minute_volume)]:
        history = pd.read_parquet(ROOT.parent / "TTF" / symbol / "daily.parquet")
        assert history.loc[history.tradedate == ttf.candidate, "volume"].item() == amount
    assert log.source.eq("card_conflict").sum() == 4
    assert (log.loc[log["mode"] == "common_minute", "shared_minutes"] > 0).all()
    assert (
        log.loc[log["mode"] == "common_minute", "old_time"]
        == log.loc[log["mode"] == "common_minute", "new_time"]
    ).all()
    assert not log.source.eq("listed_till").any()
    assert (
        log.loc[log.old.isin(["SiU0", "GDU0", "MMU0"]), "candidate"].tolist() == ["2020-09-14"] * 3
    )
    assert not log.duplicated(["asset", "candidate"]).any()


@pytest.mark.parametrize("asset", PROFILE.assets)
def test_session_bars_and_ratio_links(asset: str) -> None:
    folder = ROOT / asset
    rolls = pd.read_csv(folder / "rolls.csv")
    assert rolls.old.iloc[1:].tolist() == rolls.new.iloc[:-1].tolist()
    factors = (rolls.old_open / rolls.new_open).cumprod()
    np.testing.assert_allclose(factors, rolls.factor_after, rtol=1e-12)
    volume = None
    for tf in PROFILE.timeframes:
        d = pd.read_parquet(folder / f"{tf}.parquet")
        assert not d.empty and not d.isna().any().any()
        assert d.status.eq("diagnostic_standard_sessions").all()
        assert (d.anchor <= d.begin).all()
        assert d.tradedate.is_monotonic_increasing
        assert d.tradedate.between(str(PROFILE.start), str(PROFILE.end)).all()
        assert not ((d.begin >= "2019-03-08") & (d.begin < "2019-03-09")).any()
        if asset in {"BR", "Si", "MXI", "GOLD"}:
            assert {"2018-04-28", "2018-06-09", "2018-12-29"} <= set(d.tradedate)
        assert d.begin.is_monotonic_increasing and not d.begin.duplicated().any()
        assert (d.end >= d.begin).all() and not (d.begin <= d.end.shift()).any()
        first = d.loc[d.secid.ne(d.secid.shift())]
        assert first.tradedate.tolist()[1:] == rolls.candidate.tolist()
        assert first.secid.tolist() == [rolls.old.iloc[0], *rolls.new]
        np.testing.assert_allclose(first.factor, [1.0, *factors], rtol=1e-12)
        np.testing.assert_allclose(first.open.iloc[1:], rolls.new_open)
        assert first.begin.iloc[1:].tolist() == pd.to_datetime(rolls.new_time).tolist()
        for field in ("open", "high", "low", "close"):
            np.testing.assert_allclose(d[field] * d.factor, d["adjusted_" + field])
        current = d.groupby("secid").volume.sum()
        if volume is None:
            volume = current
        else:
            pd.testing.assert_series_equal(current, volume, check_dtype=False)
