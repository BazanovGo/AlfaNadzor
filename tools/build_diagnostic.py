"""Forward-adjusted price diagnostics. No portfolio, settlement or controls manifest."""

from __future__ import annotations

from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from fw.data.forts import Profile

ROOT = Path("data/group1")
OUT = ROOT / "session_diagnostic"
ALIASES = {"SiH8_2018": "SiH8", "BRF8_2018": "BRF8"}
OHLC = ["open", "high", "low", "close"]
AGG = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
    "begin": "first",
    "end": "last",
}


def history(p: Profile) -> tuple[pd.DataFrame, list[str]]:
    cards = pd.concat(pd.read_parquet(f) for f in (ROOT / "cards").glob("*.parquet")).set_index(
        "secid", verify_integrity=True
    )
    records = []
    for marker in sorted(ROOT.glob("*/*/done.json")):
        d = pd.read_parquet(marker.parent / "daily.parquet")
        if set(d.secid) != {marker.parent.name}:
            raise ValueError(marker)
        if "origin" not in d:
            d["origin"] = "LSTTRADE"
        records.append(d.assign(asset=marker.parent.parent.name))
    for secid, alias in ALIASES.items():
        card = cards.loc[secid]
        d = pd.read_parquet(ROOT / "alias_fragments" / alias / "daily.parquet")
        if (
            card.alias != alias
            or set(d.secid) != {alias}
            or not d.tradedate.between(card["first"], card["last"]).all()
        ):
            raise ValueError(secid)
        records.append(
            d[["tradedate", "volume"]].assign(
                asset=card.code.split("-")[0], secid=secid, last=card["last"], origin="card"
            )
        )
    daily = pd.concat(records, ignore_index=True)
    if daily.duplicated(["secid", "tradedate"]).any():
        raise ValueError("Overlapping aliases")
    daily["original_last"] = daily["last"]
    for secid, card in cards.iterrows():
        if pd.notna(card.get("catalog_expiry")) and card["expiry"] != card["catalog_expiry"]:
            # Preserve conflicting sources. A shift across non-trading days can
            # leave the same T-3 candidate but does not confirm the expiry.
            source = "card_conflict"
        else:
            source = "card"
        daily.loc[daily.secid == secid, ["last", "origin"]] = [card["last"], source]
    if (daily.origin == "listed_till").any():
        raise ValueError("Missing card")
    cal = pd.concat(pd.read_parquet(f) for f in ROOT.glob("days-*.parquet"))
    cal = (
        cal[cal.tradedate >= str(p.start)]
        .set_index("tradedate", verify_integrity=True)
        .sort_index()
    )
    expected = pd.date_range(p.start, str(p.end.year) + "-12-31").strftime("%Y-%m-%d")
    if not cal.index.equals(pd.Index(expected)):
        raise ValueError("Calendar coverage")
    observed = set(daily.tradedate)
    regular = cal.is_traded.eq(1) & cal.trade_session_date.isna()
    cal["daily_present"] = cal.index.isin(observed)
    cal["use_for_count"] = cal.daily_present | (regular & (cal.index > str(p.end)))
    # Confirm active calendar dates without RFUD history using positive minute volume.
    for contract in (ROOT / "Si").glob("*/M5.parquet"):
        frame = pd.read_parquet(contract, columns=["volume"])
        dates = frame.index[frame.volume > 0].normalize().unique().strftime("%Y-%m-%d")
        cal.loc[regular & cal.index.isin(dates), "use_for_count"] = True
    cal.to_csv(OUT / "calendar.csv")
    return daily, cal.index[cal.use_for_count].tolist()


def plan(group: pd.DataFrame, days: list[str], p: Profile) -> list[dict[str, Any]]:
    contracts = group.sort_values("last").drop_duplicates("secid")
    if contracts["last"].duplicated().any():
        raise ValueError("Ambiguous expiry")
    vols = group.pivot(index="tradedate", columns="secid", values="volume").reindex(days)
    active = group.tradedate.min()
    events = []
    for i in range(len(contracts) - 1):
        a, b = contracts.iloc[i], contracts.iloc[i + 1]
        j = bisect_left(days, a["last"])
        if j < p.roll.days_before_last_trade:
            raise ValueError(a.secid)
        limit = days[j - p.roll.days_before_last_trade] if j < len(days) else None
        pair = vols[[a.secid, b.secid]].loc[active : str(p.end)]
        wins = pair[b.secid] > pair[a.secid]
        n = p.roll.confirm_days
        signals = pair.index[wins.rolling(n).sum().shift().eq(n)]
        dates = [d for d in [limit, signals[0] if len(signals) else None] if d and d <= str(p.end)]
        if not dates:
            break
        day = min(dates)
        if day <= active:
            raise ValueError(a.secid)
        events.append(
            dict(
                asset=a.asset,
                old=a.secid,
                new=b.secid,
                candidate=day,
                expiry=a["last"],
                original_last=a.original_last,
                source=a.origin,
                reason="deadline" if day == limit else "volume",
                missing_daily_pairs=int(pair.loc[:day].iloc[:-1].isna().any(axis=1).sum()),
            )
        )
        active = day
    return events


def raw(asset: str, secid: str, p: Profile) -> pd.DataFrame:
    folder = ROOT / asset / secid
    files = list(folder.glob("part*.parquet"))
    if secid in ALIASES:
        files.extend((ROOT / "alias_fragments" / ALIASES[secid]).glob("20??-??.parquet"))
    if not files:
        raise ValueError(secid)
    # Part schemas can legitimately differ (integer and fractional prices).
    schema = pa.schema(
        [(k, pa.float64()) for k in OHLC]
        + [("volume", pa.int64()), ("begin", pa.string()), ("end", pa.string())]
    )
    bars = (
        ds.dataset([str(f) for f in files], format="parquet", schema=schema)
        .to_table()
        .to_pandas()
        .sort_values("begin")
    )
    if bars.begin.duplicated().any() or bars[list(AGG)].isna().any().any():
        raise ValueError(secid)
    for col in ("begin", "end"):
        bars[col] = pd.to_datetime(bars[col]).dt.tz_localize(p.tz)
    if secid in ALIASES:
        card = pd.read_parquet(ROOT / "cards" / f"{secid}.parquet").iloc[0]
        if not bars.begin.dt.strftime("%Y-%m-%d").between(card["first"], card["last"]).all():
            raise ValueError(secid)
    return bars.set_index("begin", drop=False)


def cut(
    old: pd.DataFrame, new: pd.DataFrame, event: dict[str, Any]
) -> tuple[pd.Timestamp, pd.Timestamp]:
    day = event["candidate"]

    def eligible(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[
            (frame.index >= event["window_from"])
            & (frame.index < event["window_until"])
            & (frame.volume > 0)
        ]

    a, b = eligible(old), eligible(new)
    event.update(old_minute_volume=a.volume.sum(), new_minute_volume=b.volume.sum())
    both = a.index.intersection(b.index)
    event["shared_minutes"] = len(both)
    if len(both):
        stop = start = both.min()
        event["mode"] = "common_minute"
    elif not a.empty:
        # Explicit sensitivity case only. No synchronized fill or P&L is asserted.
        stop = a.index[0]
        start = b.index[b.index > stop].min()
        if pd.isna(start):
            raise ValueError(day)
        event["mode"] = "sequential_scenario"
    else:
        raise ValueError(f"No common minute {event}")
    event.update(
        old_time=stop, new_time=start, old_open=a.at[stop, "open"], new_open=b.at[start, "open"]
    )
    return stop, start


def bars(frame: pd.DataFrame, n: int) -> pd.DataFrame:
    delta = pd.Timedelta(minutes=n)
    group = frame.anchor + ((frame.begin - frame.anchor) // delta) * delta
    agg = {**AGG, "anchor": "first", "tradedate": "first", "calendar_conflict": "max"}
    return frame.groupby(group, sort=True).agg(agg).reset_index(drop=True)


def quarantine(frame: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Keep raw data untouched. Exclude only exact copies on closed days."""
    dates = frame.begin.dt.normalize()
    closed = dates.map(cal.is_traded).eq(0) & ~dates.map(cal.daily_present)
    if not closed.any():
        return frame
    for day in dates[closed].unique():
        suspect = frame.loc[dates == day]
        prior = frame.reindex(suspect.index - pd.Timedelta(days=1))
        if not (prior[OHLC + ["volume"]].to_numpy() == suspect[OHLC + ["volume"]].to_numpy()).all():
            raise ValueError(f"Unresolved off-day observations {day}")
    return frame.loc[~closed].copy()


def partition(frame: pd.DataFrame, cal: pd.DataFrame) -> None:
    # Calendar overrides for weekends, historical evening attribution and
    # standard session anchors only. Exceptional intraday halts remain unverified.
    dates = frame.begin.dt.normalize()
    mins = frame.begin.dt.hour * 60 + frame.begin.dt.minute
    eve = mins >= 19 * 60
    day = dates.map(cal["session_day"])
    evening = dates.map(cal["evening_day"])
    frame["tradedate"] = day.where(~eve, evening)
    extra = dates.map(cal["evening_offset"])
    morning = dates.map(cal["morning_offset"])
    anchor = np.where(eve, extra, np.where(mins >= 600, 600, morning))
    frame["anchor"] = dates + pd.to_timedelta(anchor, unit="min")
    frame["calendar_conflict"] = dates.map(cal.is_traded).eq(0) | (frame.anchor > frame.begin)
    if frame.tradedate.isna().any() or (frame.anchor > frame.begin).any():
        raise ValueError("Unmapped timestamp")


def windows(days: list[str], p: Profile, plans: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    cal = pd.read_csv(OUT / "calendar.csv", index_col="tradedate")
    idx = pd.to_datetime(cal.index).tz_localize(p.tz)
    cal["session_day"] = cal.trade_session_date.fillna(pd.Series(cal.index, index=cal.index))
    following = pd.Series(days, index=days).shift(-1)
    cal["evening_day"] = cal.session_day.where(
        cal.index >= "2026-03-23", following.reindex(cal.index, method="ffill")
    )
    delayed = ["2018-12-" + s for s in ("06", "13", "14", "19", "20", "21", "27")]
    later = ((cal.index >= "2022-07-12") & (cal.index < "2026-03-23")) | cal.index.isin(delayed)
    cal["evening_offset"] = np.where(later, 1145, 1140)
    cal["morning_offset"] = np.select(
        [
            cal.trade_session_date.notna(),
            cal.index >= "2026-07-14",
            cal.index >= "2023-07-10",
            cal.index >= "2022-09-12",
            cal.index >= "2021-03-01",
        ],
        [590, 410, 530, 540, 420],
        default=590,
    )
    for events in plans.values():
        for event in events:
            day = event["candidate"]
            date = pd.Timestamp(day, tz=p.tz)
            if day < "2026-03-23":
                previous = days[bisect_left(days, day) - 1]
                start = pd.Timestamp(previous, tz=p.tz) + pd.Timedelta(hours=19)
                end = date + pd.Timedelta(hours=19)
            else:
                start = idx[cal.session_day.eq(day)].min()
                end = date + pd.Timedelta(days=1)
            event.update(window_from=start, window_until=end)
    cal.index = idx
    return cal


def build(asset: str, events: list[dict[str, Any]], p: Profile, cal: pd.DataFrame) -> None:
    output: dict[str, list[pd.DataFrame]] = {label: [] for label in p.timeframes}
    symbol = events[0]["old"]
    active = raw(asset, symbol, p)
    start = active.index.min()
    factor = 1.0
    for i in range(len(events) + 1):
        if i < len(events):
            event = events[i]
            if symbol != event["old"]:
                raise ValueError(symbol)
            nxt = raw(asset, event["new"], p)
            stop, new_start = cut(active, nxt, event)
        else:
            stop = pd.Timestamp(p.end, tz=p.tz) + pd.Timedelta(days=1)
        part = active.loc[(active.index >= start) & (active.index < stop)].copy()
        if part.empty:
            raise ValueError(symbol)
        part = quarantine(part, cal)
        partition(part, cal)
        part = part.loc[part.tradedate.between(str(p.start), str(p.end))]
        base = bars(part, p.base_minutes)
        for label, n in p.timeframes.items():
            f = base.copy() if n == p.base_minutes else bars(base, n)
            if f.volume.sum() != part.volume.sum():
                raise ValueError(label)
            f["secid"] = symbol
            f["factor"] = factor
            for col in OHLC:
                f["adjusted_" + col] = f[col] * factor
            output[label].append(f)
        if i < len(events):
            factor *= event["old_open"] / event["new_open"]
            if not np.isfinite(factor) or factor <= 0:
                raise ValueError(symbol)
            event["factor_after"] = factor
            start, active, symbol = new_start, nxt, event["new"]
    folder = OUT / asset
    folder.mkdir(exist_ok=True)
    for label, parts in output.items():
        d = pd.concat(parts, ignore_index=True)
        if d.isna().any().any() or (d.begin <= d.end.shift()).any():
            raise ValueError(label)
        d["status"] = "diagnostic_standard_sessions"
        temp = folder / f"{label}.tmp"
        d.to_parquet(temp, index=False)
        temp.replace(folder / f"{label}.parquet")
    pd.DataFrame(events).to_csv(folder / "rolls.csv", index=False)
    print(asset, len(events), len(pd.concat(output["M5"])), flush=True)


def main() -> None:
    p = Profile.load(Path("configs/forts.yaml"))
    OUT.mkdir(exist_ok=True)
    data, days = history(p)
    plans = {a: plan(data[data.asset == a], days, p) for a in p.assets}
    pd.DataFrame([e for group in plans.values() for e in group]).to_csv(
        OUT / "candidates.csv", index=False
    )
    cal = windows(days, p, plans)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(build, asset, events, p, cal) for asset, events in plans.items()]
        for job in jobs:
            job.result()
    pd.DataFrame([e for group in plans.values() for e in group]).to_csv(
        OUT / "rolls.csv", index=False
    )


if __name__ == "__main__":
    main()
