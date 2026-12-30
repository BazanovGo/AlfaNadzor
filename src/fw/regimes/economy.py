"""Stage 5: do the regimes earn money? Fixed rules on IS, no parameter search.

A decision is made at the close of a bar and filled at the open of the next one. Results are
returns on constant notional. Prices are joined at rolls, so the gap between contracts earns
nothing. No costs are charged: the mean result of a trade is what is left to pay them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numba import njit
from pydantic import Field

from fw.core import Query
from fw.core.config import Model, digest
from fw.regimes import indicators, stage2
from fw.regimes.inference import Group, step_down
from fw.regimes.journal import Journal

Array = np.ndarray
FOLDER = stage2.ROOT / "stage5"
RULES = (
    "breakout", "reversion", "adx_filter", "switch", "after_squeeze", "false_breakout",
    "fading_exit", "adaptive_risk",
)  # fmt: skip
SIDES = {"long": 1, "short": -1, "both": 0}
COMPARED = ("adx_filter", "switch", "after_squeeze", "fading_exit", "adaptive_risk")


class Settings(Model):
    assets: tuple[str, ...]
    timeframes: tuple[str, ...]
    commission: float = Field(ge=0, le=0)  # the owner's decision: results before costs
    slippage_ticks: int = Field(ge=0, le=0)
    window: int = Field(ge=2)
    smoothing: int = Field(ge=2)
    trend: float
    flat: float
    squeeze_bars: int = Field(ge=1)
    return_bars: int = Field(ge=1)
    fading_bars: int = Field(ge=1)
    stop: float = Field(gt=0)
    take: float = Field(gt=0)
    trail: float = Field(gt=0)
    size_window: int = Field(ge=100)
    size_limits: tuple[float, float]
    block_days: int = Field(ge=7)
    nulls: int = Field(ge=20)
    draws: int = Field(ge=1000)
    alpha: float = Field(gt=0, lt=0.5)
    seed: int
    version: int


def settings(path: Path) -> Settings:
    return Settings.model_validate(yaml.safe_load(path.read_text("utf-8")))


@njit(cache=True)
def _follow(cross: Array, allow: Array, segment: Array) -> Array:
    """Enter with an allowed breakout. The opposite breakout always closes the position."""
    out, pos = np.zeros(len(cross)), 0.0
    for i in range(len(cross)):
        if i and segment[i] != segment[i - 1]:
            pos = 0.0
        if cross[i] and cross[i] != pos:
            pos = cross[i] if allow[i] else 0.0
        out[i] = pos
    return out


@njit(cache=True)
def _fade(cross: Array, close: Array, top: Array, low: Array, wait: int, segment: Array) -> Array:
    """Enter against a breakout that failed within `wait` bars. Leave at the middle of the
    broken range or when the breakout resumes."""
    out = np.zeros(len(cross))
    pos = side = up = down = 0.0
    age = wait + 1
    for i in range(len(cross)):
        if i and segment[i] != segment[i - 1]:
            pos, side = 0.0, 0.0
        if pos:
            if (close[i] - (up + down) / 2) * pos >= 0 or close[i] > up or close[i] < down:
                pos, side = 0.0, 0.0
        elif side:
            age += 1
            if age > wait:
                side = 0.0
            elif down <= close[i] <= up:
                middle = (up + down) / 2
                pos = -side if (close[i] - middle) * side > 0 else 0.0
                side = 0.0
        if not pos and not side and cross[i]:
            side, age, up, down = cross[i], 0, top[i], low[i]
        out[i] = pos
    return out


@njit(cache=True)
def _managed(
    cross: Array, close: Array, atr: Array, adx: Array, size: Array, segment: Array,
    fading: int, stop: float, take: float, trail: float,
) -> Array:  # fmt: skip
    """Breakout with an early exit: after `fading` bars of falling ADX, or by ATR distances."""
    out = np.zeros(len(cross))
    pos = entry = best = unit = amount = 0.0
    falling = 0
    for i in range(len(cross)):
        if i and segment[i] != segment[i - 1]:
            pos = 0.0
        if pos:
            falling = falling + 1 if adx[i] < adx[i - 1] else 0
            best = max(best, close[i] * pos)
            gain = (close[i] - entry) * pos
            if fading and falling >= fading:
                pos = 0.0
            elif stop and (
                gain <= -stop * unit or gain >= take * unit or best - close[i] * pos >= trail * unit
            ):
                pos = 0.0
            elif cross[i] == -pos:
                pos = 0.0
            if not pos and cross[i] != -np.sign(out[i - 1]):
                continue  # a closed trade is not reopened on the same bar in its direction
        if not pos and cross[i] and atr[i] > 0:
            pos, entry, unit, falling = cross[i], close[i], atr[i], 0
            best, amount = close[i] * pos, size[i]
        out[i] = pos * amount
    return out


def decisions(s: stage2.Series, cfg: Settings) -> dict[str, Array]:
    """Target position after every closed bar, in units of notional."""
    b, n, seg = s.bars, cfg.window, s.segment
    c = b.close
    top, low = (
        indicators.lag(indicators.top(b.high, n), 1),
        indicators.lag(indicators.low(b.low, n), 1),
    )
    cross = np.where(c > top, 1.0, np.where(c < low, -1.0, 0.0))
    adx = indicators.adx(b, cfg.smoothing)["level"] * 100
    atr = b.atr(cfg.smoothing)
    always = np.ones(len(c), dtype=bool)
    follow = _follow(cross, always, seg)
    z = indicators.ratio(c - indicators.mean(c, n), indicators.deviation(c, n))
    back = np.where(np.abs(z) >= 1, -np.sign(np.nan_to_num(z)), 0.0)
    narrow = indicators.squeeze(b, n)["level"] < 1
    recent = np.convolve(narrow, np.ones(cfg.squeeze_bars))[: len(c)] > 0
    relative = indicators.ratio(atr, c)
    usual = pd.Series(relative).rolling(cfg.size_window).median().to_numpy()
    size = np.nan_to_num(np.clip(indicators.ratio(usual, relative), *cfg.size_limits), nan=1.0)
    ones, zero = np.ones(len(c)), 0.0
    return {
        "breakout": follow,
        "reversion": back,
        "adx_filter": _follow(cross, adx > cfg.trend, seg),
        "switch": np.where(adx > cfg.trend, follow, np.where(adx < cfg.flat, back, 0.0)),
        "after_squeeze": _follow(cross, recent, seg),
        "false_breakout": _fade(cross, c, top, low, cfg.return_bars, seg),
        "fading_exit": _managed(cross, c, atr, adx, ones, seg, cfg.fading_bars, zero, zero, zero),
        "adaptive_risk": _managed(cross, c, atr, adx, size, seg, 0, cfg.stop, cfg.take, cfg.trail),
    }


def held(target: Array, segment: Array) -> Array:
    """Position from the open of every bar to the next open. Flat when the data breaks off."""
    out = np.r_[0.0, target[:-1]]
    broken = np.r_[True, segment[1:] != segment[:-1]]
    out[broken] = 0.0
    out[np.r_[broken[1:], True]] = 0.0  # the last bar has no next open
    return out


@njit(cache=True)
def trades(position: Array, open_: Array, high: Array, low: Array) -> Array:
    """Every trade: first bar, last bar, size, result, worst and best excursion, in returns."""
    rows, start = [], -1
    for i in range(len(position)):
        if start >= 0 and position[i] != position[start]:
            p, e = position[start], open_[start]
            hi, lo = high[start:i].max() / e - 1, low[start:i].min() / e - 1
            gain = open_[i] / e - 1  # the fill of the exit belongs to the trade
            worst, best = (lo, hi) if p > 0 else (-hi, -lo)
            gain = gain if p > 0 else -gain
            a = abs(p)
            row = (float(start), float(i), p, gain * a, min(worst, gain, 0.0) * a,
                   max(best, gain, 0.0) * a)  # fmt: skip
            rows.append(row)
            start = -1
        if start < 0 and position[i]:
            start = i
    out = np.zeros((len(rows), 6))
    for k in range(len(rows)):
        for j in range(6):
            out[k, j] = rows[k][j]
    return out


def flow(position: Array, open_: Array) -> Array:
    """Return of every bar, open to open."""
    return position * np.r_[open_[1:] / open_[:-1] - 1, 0.0]


def sharpe(daily: Array) -> float:
    sd = daily.std(ddof=1)
    return float(daily.mean() / sd * 252**0.5) if sd > 0 else 0.0


def sided(position: Array, side: int) -> Array:
    return position if not side else np.where(position * side > 0, position, 0.0)


def study(row: dict[str, Any], cfg: Settings) -> tuple[pd.DataFrame, dict[str, Array]]:
    asset, tf = row["asset"], row["tf"]
    config = digest(cfg.model_dump(mode="json"))
    journal = Journal(stage2.ROOT / "journal.db")
    journal.register(
        (("real", asset, tf, f"stage5_{r}", "trade", x, cfg.window, "is", "economy")
         for r in RULES for x in SIDES),
        config,
    )  # fmt: skip
    journal.db.close()
    s = stage2.load(row)
    day = np.unique(s.day, return_inverse=True)[1]
    days = np.unique(s.day)
    block = days // cfg.block_days
    known = np.arange(len(s.day)) >= cfg.size_window  # the same start for every rule
    years = 1970 + (days / 365.2425).astype(int)
    rows, streams = [], {}
    b = s.bars
    real = decisions(s, cfg)
    for rule in RULES:
        for name, side in SIDES.items():
            p = sided(held(real[rule], s.segment), side) * known
            r = flow(p, b.open)
            daily = np.bincount(day, r, len(days))
            t = trades(p, b.open, b.high, b.low)
            curve = np.cumsum(daily)
            win, lose = t[t[:, 3] > 0, 3].sum(), -t[t[:, 3] < 0, 3].sum()
            yearly = pd.Series(daily).groupby(years).sum()
            active = yearly[yearly != 0]
            rows.append(
                dict(
                    asset=asset, tf=tf, rule=rule, side=name, trades=len(t),
                    sharpe=sharpe(daily), total=float(curve[-1]),
                    drawdown=float((np.maximum.accumulate(np.r_[0, curve]) - np.r_[0, curve]).max()),
                    profit_factor=float(win / lose) if lose else np.nan,
                    trade_bps=float(t[:, 3].mean() * 1e4) if len(t) else np.nan,
                    mae_bps=float(t[:, 4].mean() * 1e4) if len(t) else np.nan,
                    mfe_bps=float(t[:, 5].mean() * 1e4) if len(t) else np.nan,
                    turnover=float(np.abs(np.diff(p, prepend=0)).sum() / (len(days) / 252)),
                    exposure=float((p != 0).mean()),
                    years_up=int((active > 0).sum()), years=len(active),
                )
            )  # fmt: skip
            streams[f"{rule}|{name}"] = np.bincount(block - block[0], daily)
            streams[f"{rule}|{name}|daily"] = daily
    rng = np.random.default_rng(cfg.seed)
    nulls = np.zeros((cfg.nulls, len(rows)))
    for i in range(cfg.nulls):
        x = stage2.shuffled(s, 1, rng)
        found, k = decisions(x, cfg), 0
        for rule in RULES:
            whole = held(found[rule], x.segment) * known
            for side in SIDES.values():
                nulls[i, k] = sharpe(np.bincount(day, flow(sided(whole, side), x.bars.open)))
                k += 1
    table = pd.DataFrame(rows)
    table["null_mean"], table["null_sd"] = nulls.mean(axis=0), nulls.std(axis=0, ddof=1)
    table["p_null"] = (1 + (nulls >= table.sharpe.to_numpy()).sum(axis=0)) / (1 + cfg.nulls)
    streams |= dict(block=np.unique(block), days=days, nulls=nulls)
    folder = FOLDER / config[:12]
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{asset}_{tf}.npz", **streams)  # type: ignore[arg-type]
    table.to_parquet(folder / f"{asset}_{tf}.parquet")
    return table, streams


def infer(cfg: Settings) -> pd.DataFrame:
    """One correction over every rule, side, market and timeframe, and over the differences
    between a regime rule and the unchanged breakout."""
    folder = FOLDER / digest(cfg.model_dump(mode="json"))[:12]
    tables, groups, offset, extra = [], [], 0, []
    files = [folder / f"{a}_{t}.parquet" for a in cfg.assets for t in cfg.timeframes]
    for path in files:  # a missing series is an error
        x, z = pd.read_parquet(path), np.load(path.with_suffix(".npz"))
        spans = np.unique(z["days"] // cfg.block_days)
        whole = np.arange(spans[0], spans[-1] + 1)
        use = np.isin(whole, spans)
        gains = np.array([z[f"{r.rule}|{r.side}"][use] for r in x.itertuples()])
        # Without trades in a block the result is zero, the block still counts.
        groups.append(Group(np.arange(len(x)) + offset, gains, spans))
        offset += len(x)
        tables.append(x)
        base = z["breakout|both"][use]
        for rule in COMPARED:
            extra.append((x.asset[0], x.tf[0], rule, z[f"{rule}|both"][use], base, spans))
    for i, (_, _, _, g, b, spans) in enumerate(extra):
        scale = g.std() / b.std() if b.std() > 0 and g.std() > 0 else 1.0
        groups.append(Group(np.array([offset + i]), (g / scale - b)[None], spans))
    z, p, critical = step_down(groups, offset + len(extra), cfg.draws, cfg.alpha, cfg.seed)
    out = pd.concat(tables, ignore_index=True).assign(z=z[:offset], p_adjusted=p[:offset])
    out.to_parquet(folder / "tested.parquet")
    versus = pd.DataFrame([dict(asset=a, tf=t, rule=r) for a, t, r, *_ in extra]).assign(
        z=z[offset:], p_adjusted=p[offset:]
    )
    versus.to_parquet(folder / "versus.parquet")
    print(
        json.dumps(
            dict(trials=len(out), critical=round(critical, 2),
                 discoveries=int((out.p_adjusted <= cfg.alpha).sum()),
                 compared=len(versus), better=int((versus.p_adjusted <= cfg.alpha).sum()))
        )
    )  # fmt: skip
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_economy.yaml"))
    parser.add_argument("--series", nargs="*", help="Например, NG:H1")
    parser.add_argument("--infer", action="store_true", help="Общая поправка готового прогона")
    args = parser.parse_args()
    cfg = settings(args.config)
    if args.infer:
        infer(cfg)
        return
    for row in json.loads(Path("data/forts-index.json").read_text("utf-8")):
        if f"{row['asset']}:{row['tf']}" in (args.series or []):
            Query.model_validate(row["query"])
            table, _ = study(row, cfg)
            print(json.dumps(dict(asset=row["asset"], tf=row["tf"], trials=len(table))), flush=True)


if __name__ == "__main__":
    main()
