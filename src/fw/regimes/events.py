"""Stage 2, second part: price targets, life cycle of trends and flats, breakouts, volatility.

Every question is a yes/no event measured from the next open. The base model is the best of the
past frequency, a logistic model of past returns, volatility, clock and regime age, and a coin
for questions about the side. An instrument is a step function added to that base, and it is
judged on later years only. FUTOI, open interest and Super Candles go through the same test.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numba import njit
from pydantic import Field

from fw.core.config import Model, digest
from fw.regimes import indicators, participants, stage2, stage3
from fw.regimes.duplicates import FOLDER as GROUPS
from fw.regimes.duplicates import Settings as Stage3
from fw.regimes.duplicates import settings as stage3_settings
from fw.regimes.inference import step_down
from fw.regimes.journal import Journal
from fw.regimes.stage3 import loss, merge, select, tally, thin

Array = np.ndarray
FOLDER = stage2.ROOT / "events"


class Settings(Model):
    stage3: Path
    horizon: int = Field(ge=5)
    reach: tuple[float, ...]
    first: tuple[float, ...]
    regimes: tuple[int, ...]
    state: int = Field(ge=5)
    channel: int = Field(ge=5)
    target: float = Field(gt=0)
    stop: float = Field(gt=0)
    version: int


def settings(path: Path) -> tuple[Settings, Stage3, stage2.Settings]:
    cfg = Settings.model_validate(yaml.safe_load(path.read_text("utf-8")))
    return cfg, *stage3_settings(cfg.stage3)


@njit(cache=True)
def touches(
    o: Array, h: Array, lo: Array, unit: Array, seg: Array, levels: Array, n: int
) -> tuple[Array, Array, Array, Array]:
    """From the next open: bars until +k and -k units (0 is never), best and worst excursion."""
    size, m = len(o), len(levels)
    up, down = np.zeros((m, size), np.int32), np.zeros((m, size), np.int32)
    best, worst = np.full(size, np.nan), np.full(size, np.nan)
    for i in range(size - n):
        if np.isnan(unit[i]) or seg[i] != seg[i + n]:
            continue
        a, u = o[i + 1], unit[i]
        top = bottom = 0.0
        for j in range(1, n + 1):
            top = max(top, (h[i + j] - a) / u)
            bottom = max(bottom, (a - lo[i + j]) / u)
            for k in range(m):
                if up[k, i] == 0 and top >= levels[k]:
                    up[k, i] = j
                if down[k, i] == 0 and bottom >= levels[k]:
                    down[k, i] = j
        best[i], worst[i] = top, bottom
    return up, down, best, worst


@dataclass(frozen=True)
class Event:
    y: Array  # 1 yes, 0 no, -1 not asked or unknown
    reach: int
    side: bool  # a question about the side of the move
    turn: Array | None = None  # signed features are turned by the direction of the regime


def earlier(a: Array, b: Array) -> Array:
    """1 when a is touched before b, 0 when after, -1 when neither or in the same bar."""
    a, b = (np.where(x > 0, x, 10**6) for x in (a, b))
    return np.where(a < b, 1, np.where(b < a, 0, -1)).astype(np.int8)


def past_age(state: Array) -> Array:
    age = np.zeros(len(state))
    for i in range(1, len(state)):
        age[i] = age[i - 1] + 1 if state[i] == state[i - 1] else 0
    return age


def events(
    s: stage2.Series, cfg: Settings, base: stage2.Settings, horizon: int
) -> dict[str, Event]:
    b = s.bars
    levels = np.array(sorted({*cfg.reach, *cfg.first, cfg.target, cfg.stop}))
    up, down, best, _ = touches(b.open, b.high, b.low, b.unit, s.segment, levels, horizon)
    place = {float(k): i for i, k in enumerate(levels)}
    known = ~np.isnan(best)
    out: dict[str, Event] = {}

    def ask(
        name: str, y: Array, ok: Array, reach: int, side: bool, turn: Array | None = None
    ) -> None:
        out[name] = Event(np.where(ok, y, -1).astype(np.int8), reach, side, turn)

    for k in cfg.reach:
        i = place[k]
        ask(f"reach_{k:g}", (up[i] > 0) | (down[i] > 0), known, horizon, False)
    for k in cfg.first:
        y = earlier(up[place[k]], down[place[k]])
        ask(f"first_{k:g}", y, known & (y >= 0), horizon, True)
    n = cfg.state
    state, _ = stage2.past_state(s, n, base.k)
    ahead_of = base.model_copy(
        update=dict(now_lengths=(), horizons=tuple({*cfg.regimes, n}), scan_from=10**6)
    )
    labels = stage2.targets(s, ahead_of, {})
    for h in cfg.regimes:
        y = labels[f"next_{h}_displacement"][0]
        ask(f"move_{h}", y != 1, y >= 0, h, False)
        ask(f"side_{h}", y == 2, (y >= 0) & (y != 1), h, True)
    later = labels[f"next_{n}_displacement"][0]
    turn = np.where(state == 2, 1, np.where(state == 0, -1, 0))
    trend, ok = turn != 0, later >= 0
    ask("trend_lasts", later == state, trend & ok, n, False, turn)
    ask("trend_reverses", later == 2 - state, trend & ok, n, False, turn)
    ask("flat_breaks", later != 1, (state == 1) & ok, n, False)
    ask("flat_side", later == 2, (state == 1) & ok & (later != 1), n, True)
    high = indicators.lag(indicators.top(b.high, cfg.channel), 1)
    low = indicators.lag(indicators.low(b.low, cfg.channel), 1)
    out_up, out_down = b.close > high, b.close < low
    side = np.where(out_up, 1, np.where(out_down, -1, 0))
    fresh = (side != 0) & (side != np.r_[0, side[:-1]])
    t, x = place[cfg.target], place[cfg.stop]
    good = np.where(side > 0, earlier(up[t], down[x]), earlier(down[t], up[x]))
    ask("breakout_true", good, fresh & known & (good >= 0), horizon, False, side)
    past = indicators.deviation(b.r, n)
    ahead = np.r_[past[n:], np.full(n, np.nan)]
    same = np.r_[s.segment[n:] == s.segment[:-n], np.zeros(n, dtype=bool)]
    fine = same & np.isfinite(past) & np.isfinite(ahead) & (past > 0)
    ask("volatility_grows", ahead > past, fine, n, False)
    return out


def base_odds(
    s: stage2.Series, f: stage2.Folds, e: Event, train: Array, x: Array, cfg: stage2.Settings
) -> tuple[Array, str]:
    """Log odds of the best base model for every bar of the test years."""
    from sklearn.linear_model import LogisticRegression

    models = {k: np.full(len(e.y), np.nan) for k in ("frequency", "logit")}
    if e.turn is not None:
        x = np.column_stack([x, x * e.turn[:, None]]).astype(np.float32)
    for year in np.unique(f.year[f.year > 0]):
        blocks = np.flatnonzero(f.year == year)
        stop = np.searchsorted(f.block, train[blocks[0]])
        rows = np.flatnonzero(e.y[:stop] >= 0)
        here = slice(*np.searchsorted(f.block, [blocks[0], blocks[-1] + 1]))
        share = (e.y[rows].sum() + 1) / (len(rows) + 2)
        for m in models.values():
            m[here] = np.log(share / (1 - share))
        rows = rows[:: max(1, len(rows) // cfg.logit_rows)]
        if len(rows) >= 200 and 20 <= e.y[rows].sum() <= len(rows) - 20:
            fitted = LogisticRegression(C=0.1, max_iter=300).fit(x[rows], e.y[rows])
            models["logit"][here] = np.clip(fitted.decision_function(x[here]), -9, 9)
    if e.side:
        models["coin"] = np.where(np.isnan(models["logit"]), np.nan, 0.0)
    ok = (e.y >= 0) & ~np.isnan(models["logit"])
    y = e.y[ok].astype(float)
    if not ok.any():
        return models["frequency"], "frequency"
    best = min(models, key=lambda k: float(loss(y, models[k][ok]).mean()))
    return models[best], best


@njit(cache=True)
def improve(codes: Array, block: Array, y: Array, f: Array, lift: Array, blocks: int) -> Array:
    """Loss of the base minus the loss with each feature alone, summed in blocks."""
    m, n = codes.shape
    out = np.zeros((m, blocks))
    old = np.empty(n)
    for i in range(n):
        old[i] = np.log1p(np.exp(f[i] if y[i] == 0 else -f[i]))
    for j in range(m):
        for i in range(n):
            g = f[i] + lift[j, codes[j, i]]
            out[j, block[i]] += old[i] - np.log1p(np.exp(g if y[i] == 0 else -g))
    return out


def extra_codes(
    s: stage2.Series, row: dict[str, Any], base: stage2.Settings
) -> tuple[list[tuple[str, str, str, int]], Array]:
    """Participants' features. Interval borders come from the first year of the archive."""
    from fw.sources.participants import schedule

    days = schedule(row)
    if not len(days):
        return [], np.zeros((0, len(s.day)), dtype=np.int8)
    found = participants.features(row["asset"], days.tradedate.to_numpy(), days["first"].to_numpy())
    start = int(np.searchsorted(s.day, np.datetime64("2021-01-01").astype(int)))
    names, codes = [], []
    for name, x in participants.align(found, s.stamp + 1).items():
        names.append((f"flow_{name}", "level", "level", 0))
        cuts = stage2.edges(x, start, base.bins)
        codes.append(stage2.encode(x, cuts, base.bins).astype(np.int8))
    if not codes:
        raise ValueError(f"Нет данных участников для {row['asset']}")
    return names, np.array(codes)


SIGNED_FLOW = ("delta", "oi_with", "absorption", "orders_side", "orders_net", "book", "people_net", "crowd", "firms")  # fmt: skip


def signed(name: tuple[str, str, str, int]) -> bool:
    """Features whose sign means a side: they are mirrored in a falling regime."""
    key, output = name[0], name[1]
    if key.startswith("flow_"):
        return key[5:].startswith(SIGNED_FLOW)
    if key.startswith("higher_"):
        return key[7:] in ("price_sma", "rsi", "donchian")
    if key in ("own_return",) or key.startswith("market_"):
        return True
    if key == "relative_volume":
        return output == "signed"
    return indicators.INSTRUMENTS[key][0] not in indicators.UNSIGNED and key not in ("hurst", "variance_ratio", "autocorrelation", "half_life")  # fmt: skip


@dataclass(frozen=True)
class Ready:
    """Everything a question needs before the first look at its answers."""

    s: stage2.Series
    f: stage2.Folds
    horizon: int
    names: list[tuple[str, str, str, int]]
    codes: Array
    asked: dict[str, Event]
    design: Array

    def oriented(self, e: Event, bins: int) -> Array:
        """Signed features are mirrored in a falling regime."""
        if e.turn is None:
            return self.codes
        out, falling = self.codes.copy(), e.turn < 0
        for j, k in enumerate(self.names):  # one row at a time: the table is large on M1
            if signed(k):
                flip = falling & (out[j] < bins)
                out[j, flip] = bins - 1 - out[j, flip]
        return out


def ready(row: dict[str, Any], leaders: list[dict[str, Any]], path: Path, run: str) -> Ready:
    cfg, _, base = settings(path)
    asset, tf = row["asset"], row["tf"]
    pool = [x["feature"] for x in json.loads((GROUPS / "pool.json").read_text("utf-8"))]
    s = stage2.load(row)
    others = {r["asset"]: stage2.load(r) for r in leaders if r["asset"] != asset}
    if run != "real":
        seed = [base.seed, int(digest([asset, tf, run])[:8], 16)]
        s = stage2.shuffled(s, 1, np.random.default_rng(seed))
    f = stage2.folds(s.day, base)
    horizon = min(cfg.horizon, int(f.bars))
    first = int(np.argmax(f.year[f.block] > 0))
    x = stage3.inputs(s, tf, others, pool, base, first)
    more, flows = extra_codes(s, row, base)
    names, codes = x.names + more, np.concatenate([x.codes, flows])
    asked = events(s, cfg, base, horizon)
    age = past_age(stage2.past_state(s, cfg.state, base.k)[0])
    design = np.column_stack([stage2.design(s), np.log1p(age).astype(np.float32)])
    return Ready(s, f, horizon, names, codes, asked, design)


def study(
    row: dict[str, Any], leaders: list[dict[str, Any]], path: Path, run: str
) -> dict[str, Any]:
    _, third, base = settings(path)
    asset, tf, config = row["asset"], row["tf"], identity(path)
    x = ready(row, leaders, path, run)
    s, f, names, asked = x.s, x.f, x.names, x.asked
    keys = [(n, "|".join(map(str, k))) for n in asked for k in names]
    methods = [(n, m) for n in asked for m in ("combination_single", "combination_set")]
    journal = Journal(stage2.ROOT / "journal.db")
    journal.register(
        ((run, asset, tf, k, "events", "added", 0, n, "events") for n, k in keys + methods), config
    )
    journal.db.close()
    rows, gains, picks = [], [], []
    for name, e in asked.items():
        train = f.train(e.reach)
        odds, best = base_odds(s, f, e, train, x.design, base)
        mine = x.oriented(e, base.bins)
        known = np.flatnonzero((e.y >= 0) & ~np.isnan(odds))
        y, block, start = e.y[known].astype(float), f.block[known], odds[known]
        gain = np.zeros((len(names) + 2, f.count))
        trivial, count = np.zeros(f.count), np.zeros(f.count)
        for year in np.unique(f.year[f.year > 0]):
            blocks = np.flatnonzero(f.year == year)
            past = np.flatnonzero(block < train[blocks[0]])
            here = np.flatnonzero(f.year[block] == year)
            if len(np.unique(block[past])) < base.least_blocks or not len(here):
                continue
            past, step = thin(past, third.rows)
            ridge = base.prior / 4 * max(1.0, e.reach / step)
            count += np.bincount(block[here], minlength=f.count)
            zero = np.zeros(len(past), dtype=np.int64)
            seen = mine[:, known[past]]
            left, info = tally(seen, zero, y[past], start[past], 1)
            lift = np.clip(left[:, 0] / (info[:, 0] + ridge), -2, 2)
            test = mine[:, known[here]]
            gain[: len(names)] += improve(test, block[here], y[here], start[here], lift, f.count)
            shift = np.clip((left[0].sum() / (info[0].sum() + ridge)), -2, 2)
            trivial += np.bincount(
                block[here],
                loss(y[here], start[here]) - loss(y[here], start[here] + shift),
                f.count,
            )
            chosen = select(
                seen, block[past], y[past], start[past],
                1 + int(np.ceil(e.reach / f.bars)), ridge, third,
            )  # fmt: skip
            now = start[here].copy()
            for k, (j, step_lift) in enumerate(chosen):
                now += step_lift[test[j]]
                if k == 0:
                    change = loss(y[here], start[here]) - loss(y[here], now)
                    gain[-2] += np.bincount(block[here], change, f.count)
                picks.append(
                    dict(event=name, year=int(year), step=k, feature="|".join(map(str, names[j])))
                )
            change = loss(y[here], start[here]) - loss(y[here], now)
            gain[-1] += np.bincount(block[here], change, f.count)
        if trivial.sum() > 0:
            gain -= trivial
        n = count.sum()
        share = float(y[f.year[block] > 0].mean()) if n else np.nan
        labels = [*("|".join(map(str, k)) for k in names), "single", "set"]
        for j, label in enumerate(labels):
            rows.append(
                dict(asset=asset, tf=tf, event=name, feature=label, base=best, share=share, n=int(n),
                     loss=float(loss(y, start).mean()) if n else np.nan,
                     gain=float(gain[j].sum() / max(1, n)))
            )  # fmt: skip
        gains.append(np.where(count > 0, gain, np.nan).astype(np.float32))
    folder = FOLDER / config[:12] / run
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(folder / f"{asset}_{tf}.parquet")
    pd.DataFrame(picks, columns=["event", "year", "step", "feature"]).to_parquet(
        folder / f"{asset}_{tf}.picks.parquet"
    )
    temporary = folder / f"{asset}_{tf}.tmp.npz"
    np.savez(temporary, gains=np.concatenate(gains), block=np.unique(s.day // base.block_days))
    os.replace(temporary, folder / f"{asset}_{tf}.npz")
    return dict(
        asset=asset, tf=tf, run=run, features=len(names), horizon=x.horizon, trials=len(rows)
    )


def identity(path: Path) -> str:
    cfg, third, base = settings(path)
    return digest([cfg.model_dump(mode="json"), stage3.identity(third, base)])


def infer(path: Path, run: str, reference: str) -> pd.DataFrame:
    """Common correction. Every gain must beat both the base model and the null run."""
    _, _, base = settings(path)
    folder = FOLDER / identity(path)[:12]
    tables, plain, over, offset = [], [], [], 0
    for file in sorted((folder / run).glob("*.npz")):
        x, z = (pd.read_parquet(folder / r / f"{file.stem}.parquet") for r in (run, reference))
        real, null = (np.load(folder / r / file.name) for r in (run, reference))
        if not (x.event.equals(z.event) and x.feature.equals(z.feature)):
            raise ValueError(f"Нулевой прогон не совпадает по составу: {file.stem}")
        x["null_gain"], x["blocks"] = z.gain, 0
        for i, (g, q) in enumerate(zip(real["gains"], null["gains"], strict=True)):
            use = ~np.isnan(g) & ~np.isnan(q)
            x.loc[i, "blocks"] = int(use.sum())
            if use.sum() >= base.least_test_blocks:
                plain.append((offset + i, g[use], real["block"][use]))
                over.append((offset + i, (g - q)[use], real["block"][use]))
        tables.append(x)
        offset += len(x)
    groups = merge(plain + [(i + offset, g, b) for i, g, b in over])
    z, p, critical = step_down(groups, 2 * offset, base.draws, base.alpha, base.seed)
    out = pd.concat(tables, ignore_index=True)
    out["z"] = np.minimum(z[:offset], z[offset:])
    out["p_adjusted"] = np.maximum(p[:offset], p[offset:])
    out.to_parquet(folder / f"tested-{run}.parquet")
    found = int((out.p_adjusted <= base.alpha).sum())
    print(json.dumps(dict(run=run, trials=offset, critical=round(critical, 2), discoveries=found)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_events.yaml"))
    parser.add_argument("--series", nargs="*", help="Например, NG:H1")
    parser.add_argument("--run", default="real", help="real, strict1, strict2")
    parser.add_argument("--infer", action="store_true", help="Общая поправка готового прогона")
    args = parser.parse_args()
    if args.infer:
        infer(args.config, args.run, "strict1")
        return
    index = json.loads(Path("data/forts-index.json").read_text("utf-8"))
    for row in index:
        if f"{row['asset']}:{row['tf']}" in (args.series or []):
            leaders = [r for r in index if r["tf"] == row["tf"] and r["asset"] in stage3.LEADERS]
            print(json.dumps(study(row, leaders, args.config, args.run)), flush=True)


if __name__ == "__main__":
    main()
