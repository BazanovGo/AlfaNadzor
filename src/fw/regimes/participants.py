"""Causal features of FUTOI, open interest, trade delta and Super Candles.

Every row describes a finished five-minute interval. The archive does not keep the original
publication time, so a value is used only after a fixed delay from the end of its interval.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fw.regimes.indicators import deviation, lag, mean, ratio, total

Array = np.ndarray
ROOT = Path("data/participants")
DELAY = {"tradestats": 5, "orderstats": 5, "obstats": 5, "futoi": 10}  # minutes
SPANS = {"hour": 12, "day": 170, "week": 850}
MONTH = 3400


def stamps(x: pd.DataFrame) -> Array:
    """End of the interval in minutes since the epoch, Moscow clock."""
    t = pd.to_datetime(x.tradedate.astype(str) + " " + x.tradetime.astype(str))
    return (
        t.dt.tz_localize("Europe/Moscow").dt.as_unit("ns").astype("int64").to_numpy()
        // 60_000_000_000
    )


def table(asset: str, name: str) -> pd.DataFrame | None:
    path = ROOT / f"{asset}_{name}.parquet"
    if not path.exists():
        return None
    x = pd.read_parquet(path)
    return x.assign(stamp=stamps(x)).sort_values("stamp", kind="stable").reset_index(drop=True)


def zscore(x: Array) -> Array:
    clean = np.nan_to_num(x)
    return ratio(x - mean(clean, MONTH), deviation(clean, MONTH))


def active(x: pd.DataFrame, days: Array, contracts: Array) -> pd.DataFrame:
    """Rows of the contract that was active on the trading day of the row."""
    chosen = pd.Series(contracts, index=pd.Index(days))
    chosen = chosen[~chosen.index.duplicated()]
    day = pd.to_datetime(x.tradedate).dt.date
    return x[(x.secid.to_numpy() == day.map(chosen).to_numpy())].reset_index(drop=True)


def features(asset: str, days: Array, contracts: Array) -> dict[str, tuple[Array, Array]]:
    """Name to (first usable minute of every row, values)."""
    out: dict[str, tuple[Array, Array]] = {}

    def add(name: str, source: str, stamp: Array, x: Array) -> None:
        out[name] = (stamp + DELAY[source], np.where(np.isfinite(x), x, np.nan))

    x = table(asset, "tradestats")
    if x is not None:
        x = active(x, days, contracts)
        t = x.stamp.to_numpy()
        v = {
            c: x[c].astype(float).fillna(0).to_numpy() for c in ("vol", "vol_b", "vol_s", "trades")
        }
        delta = v["vol_b"] - v["vol_s"]
        oi = x.oi_close.astype(float).to_numpy()
        fresh = np.r_[False, x.secid.to_numpy()[1:] != x.secid.to_numpy()[:-1]]
        change = np.where(fresh, 0.0, np.nan_to_num(np.r_[0.0, np.diff(oi)]))
        level = np.where(oi > 0, oi, np.nan)
        price = np.log(x.pr_close.astype(float).to_numpy())
        move = np.where(fresh, 0.0, np.nan_to_num(np.r_[0.0, np.diff(price)]))
        size = ratio(v["vol"], v["trades"])
        for span, n in SPANS.items():
            add(f"delta_{span}", "tradestats", t, ratio(total(delta, n), total(v["vol"], n)))
            add(f"oi_change_{span}", "tradestats", t, total(change, n) / level)
            add(
                f"oi_with_price_{span}", "tradestats", t,
                total(change, n) / level * np.sign(total(move, n)),
            )  # fmt: skip
            add(f"trade_size_{span}", "tradestats", t, zscore(mean(np.nan_to_num(size), n)))
            # Buyers were active while the price fell, or the reverse.
            flow = ratio(total(delta, n), total(v["vol"], n))
            path = ratio(total(move, n), deviation(move, MONTH) * n**0.5)
            add(f"absorption_{span}", "tradestats", t, zscore(flow) - path)
    x = table(asset, "orderstats")
    if x is not None:
        x = active(x, days, contracts)
        t = x.stamp.to_numpy()
        c = {
            k: x[k].astype(float).fillna(0).to_numpy()
            for k in ("put_vol_b", "put_vol_s", "cancel_vol_b", "cancel_vol_s")
        }
        put, cancel = c["put_vol_b"] + c["put_vol_s"], c["cancel_vol_b"] + c["cancel_vol_s"]
        net = c["put_vol_b"] - c["cancel_vol_b"] - c["put_vol_s"] + c["cancel_vol_s"]
        for span, n in SPANS.items():
            add(
                f"orders_side_{span}", "orderstats", t,
                ratio(total(c["put_vol_b"] - c["put_vol_s"], n), total(put, n)),
            )  # fmt: skip
            add(f"orders_net_{span}", "orderstats", t, ratio(total(net, n), total(put, n)))
            add(f"cancel_{span}", "orderstats", t, zscore(ratio(total(cancel, n), total(put, n))))
    x = table(asset, "obstats")
    if x is not None:
        x = active(x, days, contracts)
        t = x.stamp.to_numpy()
        spread = x.spread_l1.astype(float).to_numpy()
        for depth in (5, 20):
            b, a = (x[f"vol_{side}_l{depth}"].astype(float).to_numpy() for side in "bs")
            side = np.nan_to_num(ratio(b - a, b + a))
            for span, n in SPANS.items():
                add(f"book_l{depth}_{span}", "obstats", t, mean(side, n))
        for span, n in SPANS.items():
            add(f"spread_{span}", "obstats", t, zscore(mean(np.nan_to_num(spread), n)))
    x = table(asset, "futoi")
    if x is not None:
        wide = x.drop_duplicates(["stamp", "clgroup"], keep="last").pivot(
            index="stamp", columns="clgroup", values=["pos", "pos_long", "pos_short", "pos_long_num", "pos_short_num"]
        ).dropna()  # fmt: skip
        t = wide.index.to_numpy()
        w = wide.astype(float)
        people, firms = "FIZ", "YUR"
        whole = (w["pos_long", people] + w["pos_long", firms]).to_numpy()
        net = w["pos", people].to_numpy() / whole
        gross = (w["pos_long", people] - w["pos_short", people]).to_numpy() / whole
        crowd = np.log(
            (w["pos_long_num", people] + 1) / (w["pos_short_num", people] + 1)
        ).to_numpy()
        firm = np.log((w["pos_long_num", firms] + 1) / (w["pos_short_num", firms] + 1)).to_numpy()
        add("people_net", "futoi", t, net)
        for name, y in (
            ("people_net", net),
            ("people_share", gross),
            ("crowd", crowd),
            ("firms", firm),
        ):
            add(f"{name}_zscore", "futoi", t, zscore(y))
            for span, n in SPANS.items():
                add(f"{name}_change_{span}", "futoi", t, y - lag(y, n))
        for span, n in SPANS.items():
            add(f"all_oi_change_{span}", "futoi", t, np.log(whole) - np.log(lag(whole, n)))
    return out


def align(found: dict[str, tuple[Array, Array]], end: Array, stale: int = 6000) -> dict[str, Array]:
    """Last value usable at the end of every bar. Older than about four days is unknown."""
    out = {}
    for name, (usable, x) in found.items():
        place = np.searchsorted(usable, end, side="right") - 1
        ok = place >= 0
        place = np.maximum(place, 0)
        ok &= end - usable[place] <= stale
        out[name] = np.where(ok, x[place], np.nan)
    return out
