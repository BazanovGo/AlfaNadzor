"""Clock and configuration checks use dates only. Label checks need the AlgoPack IS cache."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fw.core import Query
from fw.data.forts import (
    Profile,
    aggregate,
    assign_sessions,
    quarantine,
    restore_sessions,
    session_minutes,
    synchronize,
    without_broken,
)
from fw.regimes import labels
from fw.regimes.stage1 import Settings, prices

INDEX = Path("data/forts-index.json")
FRI, MON, TUE = date(2024, 6, 7), date(2024, 6, 10), date(2024, 6, 11)


def clock(tz: str = "Europe/Moscow") -> pd.DataFrame:
    """Minute stamps of three trading days. Constant placeholders instead of quotes."""
    spans = [("06-07 08:59", "06-07 18:50"), ("06-07 19:05", "06-07 23:50")]
    spans += [("06-10 08:59", "06-10 18:50"), ("06-10 19:05", "06-10 23:50")]
    spans += [("06-11 08:59", "06-11 18:50")]
    begin = pd.DatetimeIndex([], tz=tz)
    for a, b in spans:
        begin = begin.append(
            pd.date_range("2024-" + a, "2024-" + b, freq="1min", inclusive="left", tz=tz)
        )
    x = pd.DataFrame({"begin": begin, "end": begin + pd.Timedelta(seconds=59)})
    x[["open", "high", "low", "close", "volume"]] = 1
    x = assign_sessions(x, restore_sessions([FRI, MON, TUE]), tz)
    return x.assign(ticker="X", secid="A")


def test_evening_belongs_to_next_trading_day() -> None:
    x = clock().set_index("begin").tradedate
    assert x[pd.Timestamp("2024-06-07 18:49", tz="Europe/Moscow")] == FRI
    assert x[pd.Timestamp("2024-06-07 19:05", tz="Europe/Moscow")] == MON
    assert x[pd.Timestamp("2024-06-10 23:49", tz="Europe/Moscow")] == TUE


def test_daily_bar_joins_sessions() -> None:
    x = clock()
    base = aggregate(x, 5)
    for source in (x, base):
        d = aggregate(source, 1440)
        assert d.tradedate.tolist() == [FRI, MON, TUE]
        assert d.volume.sum() == len(x)
        assert (d.begin > d.end.shift()).iloc[1:].all()
        # A day is available only after its last session.
        assert (d.end >= x.groupby("tradedate").begin.max().to_numpy()).all()
    assert len(aggregate(x, 10)) > len(aggregate(x, 60)) > len(aggregate(x, 240)) > 3


def test_clock_changes() -> None:
    assert session_minutes(date(2018, 5, 10)) == (590, 1140)
    assert session_minutes(date(2021, 3, 1)) == (420, 1140)
    assert session_minutes(date(2022, 7, 12)) == (420, 1145)
    assert session_minutes(date(2023, 7, 10)) == (530, 1145)
    assert session_minutes(date(2025, 6, 2)) == (530, 1145)
    assert session_minutes(date(2026, 3, 23)) == (530, 1140)
    assert session_minutes(date(2026, 7, 14)) == (410, 1140)
    with pytest.raises(ValueError):
        restore_sessions([date(2026, 12, 16)])


def test_evening_and_weekend_belong_to_the_official_day() -> None:
    def owner(days: list[date], *moments: str) -> list[date]:
        x = pd.DataFrame({"begin": pd.to_datetime(list(moments)).tz_localize("Europe/Moscow")})
        return list(assign_sessions(x, restore_sessions(days), "Europe/Moscow").tradedate)

    old = [date(2025, 6, 6), date(2025, 6, 9)]
    assert owner(old, "2025-06-06 18:00", "2025-06-06 20:00", "2025-06-09 10:00") == [
        old[0], old[1], old[1],
    ]  # fmt: skip
    new = [date(2026, 11, 3), date(2026, 11, 5), date(2026, 11, 6), date(2026, 11, 9)]
    found = owner(
        new, "2026-11-03 07:00", "2026-11-03 20:00", "2026-11-04 20:00", "2026-11-06 23:00",
        "2026-11-07 10:00", "2026-11-08 18:59", "2026-11-09 19:00",
    )  # fmt: skip
    assert found == [new[0], new[0], new[1], new[2], new[3], new[3], new[3]]
    with pytest.raises(ValueError, match="вне"):  # weekends before the change stay closed
        owner(old, "2025-06-07 12:00")
    weekend = [date(2025, 8, 15), date(2025, 8, 18)]
    assert owner(weekend, "2025-08-15 20:00", "2025-08-16 12:00") == [weekend[1]] * 2


def test_roll_starts_at_common_minute() -> None:
    old = clock()
    new = old.assign(secid="B")
    late = pd.Timestamp("2024-06-07 19:30", tz="Europe/Moscow")
    both = pd.concat([old, new[new.begin >= late]], ignore_index=True)
    plan = pd.Series({FRI: "A", MON: "B", TUE: "B"})
    x = synchronize(both, plan)
    monday = x[x.tradedate == MON]
    assert monday.groupby("secid").begin.min().eq(late).all()
    assert (x.tradedate == FRI).sum() == (old.tradedate == FRI).sum()
    with pytest.raises(ValueError):
        synchronize(both[both.secid.eq("A")], plan)


def test_copy_of_last_trading_day_is_dropped() -> None:
    """Friday evening repeated by ISS on a closed Monday, as on 2017-05-01."""
    x = clock().drop(columns=["tradedate", "time_from", "time_till"])
    evening = x[(x.begin.dt.date == FRI) & (x.begin.dt.hour >= 19)]
    copy = evening.assign(begin=evening.begin + pd.Timedelta(days=3))
    both = pd.concat([x[x.begin.dt.date == FRI], copy], ignore_index=True)
    assert len(quarantine(both, [FRI, TUE])) == len(both) - len(copy)
    with pytest.raises(ValueError):
        quarantine(both.assign(volume=range(len(both))), [FRI, TUE])


def test_only_contradictory_minutes_are_dropped() -> None:
    begin = pd.date_range("2024-03-01 10:00", periods=2, freq="min", tz="Europe/Moscow")
    x = pd.DataFrame(dict(begin=begin, open=[2, 2], high=[3, 3], low=[1, 1], close=[2, 4]))
    good, bad = (t.tz_localize(None).to_pydatetime() for t in begin)
    assert len(without_broken(x, ())) == 2
    assert list(without_broken(x, (bad,)).begin) == [begin[0]]
    with pytest.raises(ValueError):
        without_broken(x, (good,))


def test_research_profile_never_requests_oos() -> None:
    p = Profile.load(Path("configs/regimes.yaml"))
    assert p.is_only and p.last_day == date(2024, 12, 31) < p.oos_from == date(2025, 1, 1)
    assert not {"TTF", "COFFEE"} & set(p.research_assets)
    assert p.cutoff([date(2024, 1, 3), date(2024, 1, 4)]) == p.oos_from
    assert p.short([date(2024, 1, 3)])
    with pytest.raises(ValueError):
        p.cutoff([date(2025, 4, 8), date(2025, 4, 9)])
    assert p.excluded(pd.Series([date(2018, 5, 2), date(2018, 6, 18)])).tolist() == [True, False]
    assert p.oos_from == Profile.load(Path("configs/forts.yaml")).oos_from


@pytest.mark.skipif(not INDEX.exists(), reason="Нужен кэш AlgoPack IS")
def test_labels_on_cached_quotes() -> None:
    s = Settings.model_validate(
        yaml.safe_load(Path("configs/regimes_labels.yaml").read_text("utf-8"))
    )
    rows = [r for r in json.loads(INDEX.read_text("utf-8")) if r.get("tf") == "H1"]
    if not rows:
        pytest.skip("Нужен ряд H1 профиля configs/regimes.yaml")
    close, segment, _ = prices(
        Query.model_validate(rows[0]["query"]), date.fromisoformat(rows[0]["oos_from"])
    )
    close, segment = close[:3000], segment[:3000]
    r = labels.log_returns(close, segment)
    sigma = labels.trailing_sigma(r, s.sigma_window)
    # Normalization is causal and every forward label ignores bars before t.
    assert np.allclose(
        sigma[:1500], labels.trailing_sigma(r[:1500], s.sigma_window), equal_nan=True
    )
    t, h = 1500, 20
    z = labels.displacement(close, sigma, segment, h, "next")
    assert z[t] == pytest.approx(np.log(close[t + h] / close[t]) / (sigma[t] * h**0.5))
    full = labels.scan_score(close, segment, h, "next")[t]
    assert full == pytest.approx(labels.scan_score(close[t:], segment[t:], h, "next")[0])
    # Rising prices become falling ones: the classes swap, flat stays flat.
    a, b = (
        labels.classify(z, 0.75),
        labels.classify(labels.displacement(1 / close, sigma, segment, h, "next"), 0.75),
    )
    assert np.array_equal(a, -b, equal_nan=True)


def test_optimal_partition_is_exact() -> None:
    """PELT with pruning equals the full dynamic program. Arithmetic only, no market claim."""
    rng = np.random.default_rng(5)
    least, penalty = 5, 6.0
    for shift in (0.0, 1.5):
        u = rng.standard_normal(160)
        u[60:110] += shift
        c = np.r_[0.0, np.cumsum(u)]
        best = np.full(len(c), -np.inf)
        best[0] = 0.0
        for t in range(least, len(c)):
            a = np.arange(0, t - least + 1)
            best[t] = np.max(best[a] + (c[t] - c[a]) ** 2 / (t - a)) - penalty
        ids = labels._optimal(u, np.zeros(len(u), dtype=np.int64), least, penalty)
        size = np.bincount(ids)
        size, total = size[size > 0], np.bincount(ids, u)
        assert size.min() >= least
        assert np.isclose(np.sum(total**2 / size) - penalty * len(size), best[-1])
