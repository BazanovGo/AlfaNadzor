"""Stage 3: combinations of instruments against the base model and the best single one.

The forecast is split into two questions: will the bar's regime be a move, and which side. Each
answer starts from the base model and adds step functions of single features one by one, every
next one fitted on what the previous ones left unexplained. For a test year the features are
chosen again from the past alone, by purged cross-validation, so the reported gain contains the
price of the search. Fixed schemes (vote, triples, timeframes, other markets) choose nothing.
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
from numba import njit
from scipy import stats

from fw.core import Query
from fw.core.config import digest
from fw.regimes import indicators, stage2
from fw.regimes.duplicates import FOLDER, Settings, settings
from fw.regimes.inference import Group, score, step_down, student
from fw.regimes.journal import Journal

Array = np.ndarray
PARTS = ("size", "side")
LEADERS = ("BR", "GOLD", "Si", "MXI")
FRAMES = {"M1": 10, "M10": 60, "H1": 1440, "D1": 0}
VOTERS = (
    ("price_sma", "distance"),
    ("ema_pair", "distance"),
    ("macd", "line"),
    ("di", "balance"),
    ("rsi", "level"),
    ("donchian", "place"),
    ("supertrend", "distance"),
    ("regression_slope", "t"),
)
SCHEMES = ("vote", "triple_sum", "triple_cells", "frames", "markets")
CODES = 19


def higher(s: stage2.Series, minutes: int) -> tuple[indicators.Bars, Array]:
    """Bars of the higher timeframe and, for every bar, the last one closed by its end."""
    if minutes == 0:
        key = (s.day + 3) // 7  # weeks from Monday
    elif minutes == 1440:
        key = s.day
    else:
        key = s.stamp // minutes
    fresh = np.r_[True, key[1:] != key[:-1]]
    group = np.cumsum(fresh) - 1
    start = np.flatnonzero(fresh)
    stop = np.r_[start[1:], len(key)] - 1
    b = s.bars
    bars = indicators.Bars(
        b.open[start],
        np.maximum.reduceat(b.high, start),
        np.minimum.reduceat(b.low, start),
        b.close[stop],
        np.add.reduceat(b.volume, start),
        b.day[start],
    )
    # The clock tells that an intraday group is over, a day or a week ends with the next one.
    done = (s.stamp + 1) % minutes == 0 if 0 < minutes < 1440 else np.zeros(len(key), dtype=bool)
    return bars, group - 1 + done


def spread(x: Array, last: Array) -> Array:
    return np.where(last >= 0, x[np.maximum(last, 0)], np.nan)


def scaled_return(b: indicators.Bars, n: int) -> Array:
    return indicators.ratio(b.c - indicators.lag(b.c, n), indicators.deviation(b.r, 250) * n**0.5)


def raw(b: indicators.Bars, name: str, output: str, p: int = 14) -> Array:
    x = indicators.INSTRUMENTS[name][1](b, p)[output]
    return np.where(np.isfinite(x), x, np.nan)


def side(x: Array) -> Array:
    return np.where(np.isnan(x), 0, np.sign(np.nan_to_num(x))).astype(np.int64)


@dataclass(frozen=True)
class Inputs:
    names: list[tuple[str, str, str, int]]
    codes: Array  # features x bars
    schemes: dict[str, Array]  # each scheme is one or several code series


def inputs(
    s: stage2.Series,
    tf: str,
    others: dict[str, stage2.Series],
    pool: list[tuple[str, int, str, str]],
    base: stage2.Settings,
    first: int,
) -> Inputs:
    b, bins = s.bars, base.bins

    def binned(x: Array) -> Array:
        x = np.where(np.isfinite(x), x, np.nan)
        return stage2.encode(x, stage2.edges(x, first, bins), bins).astype(np.int8)

    names: list[tuple[str, str, str, int]] = []
    codes: list[Array] = []
    wanted: set[tuple[str, int, str, str]] = {(a, k, c, d) for a, k, c, d in pool}
    for name, p in sorted({(n, p) for n, p, _, _ in wanted}):
        for output, derivative, x in indicators.features(b, name, p, base.window):
            if (name, p, output, derivative) in wanted:
                names.append((name, output, derivative, p))
                codes.append(binned(x))
    if len(names) != len(wanted):
        raise ValueError("Не все представители групп посчитаны")
    now = scaled_return(b, 1)
    for k in (0, 1, 2):
        names.append(("own_return", f"lag{k}", "level", 1))
        codes.append(binned(indicators.lag(now, k) if k else now))
    bars, last = higher(s, FRAMES[tf])
    above = {
        name: spread(raw(bars, name, output), last)
        for name, output in (
            ("price_sma", "distance"), ("rsi", "level"), ("adx", "level"),
            ("natr", "ratio"), ("donchian", "place"),
        )
    }  # fmt: skip
    for name, x in above.items():
        names.append((f"higher_{name}", "level", "level", 14))
        codes.append(binned(x))
    foreign = []
    for asset, o in others.items():
        place = np.searchsorted(o.stamp, s.stamp, side="right") - 1
        for n in (1, 5):
            names.append((f"market_{asset}", "return", "level", n))
            codes.append(binned(spread(scaled_return(o.bars, n), place)))
            foreign.append(codes[-1])
    trend, adx, rsi = (
        raw(b, "price_sma", "distance"),
        raw(b, "adx", "level"),
        raw(b, "rsi", "level"),
    )
    votes = np.sum([side(raw(b, *v)) for v in VOTERS], axis=0) + len(VOTERS)
    strength = np.digitize(np.nan_to_num(np.abs(rsi)), [0.2, 0.4])
    regime = np.digitize(np.nan_to_num(adx), [0.15, 0.25])
    cells = (side(trend) >= 0) * 9 + regime * 3 + strength
    agree = (side(trend) + 1) * 6 + (side(above["price_sma"]) + 1) * 2
    agree = agree + (np.nan_to_num(above["adx"]) > 0.25)
    schemes = dict(
        vote=votes[None],
        triple_sum=np.array([binned(trend), binned(adx), binned(rsi)]),
        triple_cells=cells[None],
        frames=agree[None],
        markets=np.array(foreign),
    )
    return Inputs(names, np.array(codes), {k: v.astype(np.int8) for k, v in schemes.items()})


@njit(cache=True)
def tally(codes: Array, block: Array, y: Array, f: Array, blocks: int) -> tuple[Array, Array]:
    """Residual and information of the current model by feature, block and code."""
    m, n = codes.shape
    left, info = np.zeros((m, blocks, CODES)), np.zeros((m, blocks, CODES))
    r, w = np.empty(n), np.empty(n)
    for i in range(n):
        q = 1 / (1 + np.exp(-f[i]))
        r[i], w[i] = y[i] - q, q * (1 - q)
    for j in range(m):
        for i in range(n):
            left[j, block[i], codes[j, i]] += r[i]
            info[j, block[i], codes[j, i]] += w[i]
    return left, info


def steps_of(left: Array, info: Array, ridge: float) -> Array:
    """One shrunk Newton step for every code."""
    return np.clip(left / (info + ridge), -2, 2)


@dataclass(frozen=True)
class Part:
    """One question with yes/no answers on its own bars."""

    rows: Array  # bars with a known answer
    y: Array
    f: Array  # log odds of the base model
    block: Array
    every: Array  # the same odds for all bars


def thin(rows: Array, limit: int) -> tuple[Array, int]:
    step = max(1, int(np.ceil(len(rows) / limit)))
    return rows[::step], step


def select(
    codes: Array, block: Array, y: Array, f: Array, purge: int, ridge: float, cfg: Settings
) -> list[tuple[int, Array]]:
    """Greedy choice inside the past. A step must gain in blocks it was not fitted on."""
    names, local = np.unique(block, return_inverse=True)
    n = len(names)
    fold = np.arange(n) * cfg.folds // n
    limit = stats.norm.ppf(1 - cfg.level / len(codes))
    inner = [f.copy() for _ in range(cfg.folds)]
    whole = f.copy()
    chosen: list[tuple[int, Array]] = []
    for _ in range(cfg.steps):
        gain = np.zeros((len(codes), n))
        lifts = []
        for k in range(cfg.folds):
            left, info = tally(codes, local, y, inner[k], n)
            held = fold == k
            near = np.abs(names[:, None] - names[held][None]).min(axis=1) <= purge
            lift = steps_of(left[:, ~near].sum(axis=1), info[:, ~near].sum(axis=1), ridge)
            step = lift[:, None]
            gain[:, held] = (step * left[:, held] - step**2 * info[:, held] / 2).sum(axis=2)
            lifts.append(lift)
        z = score(student(gain), n)
        z[[j for j, _ in chosen]] = -np.inf
        if not (z > limit).any():
            break
        j = int(np.where(z > limit, gain.sum(axis=1), -np.inf).argmax())
        left, info = tally(codes[j : j + 1], local, y, whole, n)
        lift = steps_of(left[0].sum(axis=0), info[0].sum(axis=0), ridge)
        chosen.append((j, lift))
        whole += lift[codes[j]]
        for k in range(cfg.folds):
            inner[k] += lifts[k][j][codes[j]]
    return chosen


def fit(codes: Array, y: Array, f: Array, ridge: float) -> list[tuple[int, Array]]:
    out = []
    f = f.copy()
    zero = np.zeros(len(y), dtype=np.int64)
    for j in range(len(codes)):
        left, info = tally(codes[j : j + 1], zero, y, f, 1)
        lift = steps_of(left[0, 0], info[0, 0], ridge)
        out.append((j, lift))
        f += lift[codes[j]]
    return out


def split(t: stage2.Target, block: Array) -> dict[str, Part]:
    known = (t.code >= 0) & ~np.isnan(t.p[:, 0])
    p = np.clip(t.p.astype(float), 1e-6, 1)
    out = {}
    for part, rows, y, odds in (
        ("size", np.flatnonzero(known), t.code != 1, np.log((p[:, 0] + p[:, 2]) / p[:, 1])),
        ("side", np.flatnonzero(known & (t.code != 1)), t.code == 2, np.log(p[:, 2] / p[:, 0])),
    ):
        odds = np.where(np.isnan(t.p[:, 0]), np.nan, odds)
        # The start must be the best base model too, for direction it can be a coin.
        if part == "side" and loss(y[rows].astype(float), odds[rows]).mean() > np.log(2):
            odds = np.where(np.isnan(odds), np.nan, 0.0)
        out[part] = Part(rows, y[rows].astype(float), odds[rows], block[rows], odds)
    return out


def loss(y: Array, f: Array) -> Array:
    return np.logaddexp(0, f) - y * f


def recognition(t: stage2.Target, f: stage2.Folds, move: Array, up: Array) -> dict[str, float]:
    """Quality of the three probabilities. Classes are called by the lift over the past rate."""
    rows = np.flatnonzero((t.code >= 0) & ~np.isnan(move) & ~np.isnan(up))
    y, a, b = t.code[rows].astype(int), 1 / (1 + np.exp(-move[rows])), 1 / (1 + np.exp(-up[rows]))
    p = np.column_stack([a * (1 - b), 1 - a, a * b])
    per = stage2._count(f.block, np.zeros(len(t.code), dtype=np.int64), t.code, f.count, 1)[:, 0]
    seen = np.concatenate([np.zeros((1, 3)), np.cumsum(per, axis=0)])[t.train] + 1
    prior = (seen / seen.sum(axis=1, keepdims=True))[f.block[rows]]
    call = (p / prior).argmax(axis=1)
    table = np.zeros((3, 3))
    np.add.at(table, (y, call), 1)
    recall = np.diag(table) / np.maximum(table.sum(axis=1), 1)
    precision = np.diag(table) / np.maximum(table.sum(axis=0), 1)
    f1 = 2 * recall * precision / np.maximum(recall + precision, 1e-12)
    error = 0.0
    for c in range(3):
        cell = np.minimum((p[:, c] * 20).astype(int), 19)
        diff = np.bincount(cell, p[:, c] - (y == c), 20)
        error += float(np.abs(diff).sum() / len(y) / 3)
    switches, delay, missed, _ = stage2._behaviour(call, y)
    return dict(
        balanced=float(recall.mean()), f1=float(f1.mean()),
        opposite=float((table[0, 2] + table[2, 0]) / max(table[[0, 2]].sum(), 1)),
        brier=float(((p - np.eye(3)[y]) ** 2).sum(axis=1).mean()), calibration=error,
        switches=switches, delay=delay, missed=missed,
    )  # fmt: skip


def evaluate(
    x: Inputs, t: stage2.Target, f: stage2.Folds, reach: int, cfg: Settings, base: stage2.Settings
) -> tuple[dict[tuple[str, str], Array], dict[str, Array], list[dict], dict[str, dict[str, float]]]:
    """Gains of every method by block, bars by block, chosen features and class quality."""
    gains: dict[tuple[str, str], Array] = {}
    number: dict[str, Array] = {}
    picks: list[dict] = []
    odds: dict[str, Array] = {}
    every: dict[str, Array] = {}
    purge = 1 + int(np.ceil(reach / f.bars))
    tests = ("trivial", "single", "set", *x.schemes)
    for part, d in split(t, f.block).items():
        out = {m: np.zeros(f.count) for m in tests}
        final = np.full(len(t.code), np.nan)
        used = np.zeros(f.count, dtype=bool)
        for year in np.unique(f.year[f.year > 0]):
            blocks = np.flatnonzero(f.year == year)
            past = np.flatnonzero(d.block < t.train[blocks[0]])
            here = np.flatnonzero(f.year[d.block] == year)
            if len(np.unique(d.block[past])) < base.least_blocks or not len(here):
                continue
            used[blocks] = True
            past, step = thin(past, cfg.rows)
            ridge = base.prior / 4 * max(1.0, reach / step)
            bars, y, start = d.rows[past], d.y[past], d.f[past]
            test, old = d.rows[here], loss(d.y[here], d.f[here])

            def add(name: str, now: Array, out=out, d=d, here=here, old=old) -> None:  # type: ignore[no-untyped-def]
                out[name] += np.bincount(d.block[here], old - loss(d.y[here], now), f.count)

            chosen = select(x.codes[:, bars], d.block[past], y, start, purge, ridge, cfg)
            now = d.f[here].copy()
            for k, (j, lift) in enumerate(chosen):
                now += lift[x.codes[j, test]]
                if k == 0:
                    add("single", now)
                picks.append(
                    dict(part=part, year=int(year), step=k, feature="|".join(map(str, x.names[j])))
                )
            bars_here = np.flatnonzero(np.isin(f.block, blocks))
            final[bars_here] = d.every[bars_here]
            for j, lift in chosen:
                final[bars_here] += lift[x.codes[j, bars_here]]
            add("set", now)
            zero = np.zeros((1, len(x.codes[0])), dtype=np.int8)
            for name, codes in {"trivial": zero, **x.schemes}.items():
                now = d.f[here].copy()
                for j, lift in fit(codes[:, bars], y, start, ridge):
                    now += lift[codes[j, test]]
                add(name, now)
        count = np.bincount(d.block, minlength=f.count) * used
        number[part] = count
        # A plain recalibration is not a merit of a combination.
        floor = out.pop("trivial")
        floor = floor if floor.sum() > 0 else np.zeros(f.count)
        gains[part, "beyond_single"] = out["set"] - out["single"]
        for m, g in out.items():
            gains[part, m] = g - floor
        odds[part] = final
        every[part] = np.where(np.isnan(final), np.nan, d.every)
    quality = dict(
        base=recognition(t, f, every["size"], every["side"]),
        set=recognition(t, f, odds["size"], odds["side"]),
    )
    return gains, number, picks, quality


def study(
    row: dict[str, Any],
    leaders: list[dict[str, Any]],
    cfg: Settings,
    base: stage2.Settings,
    run: str,
) -> dict[str, Any]:
    asset, tf = row["asset"], row["tf"]
    pool = [x["feature"] for x in json.loads((FOLDER / "pool.json").read_text("utf-8"))]
    config = identity(cfg, base)
    s = stage2.load(row)
    minutes = Query.model_validate(row["query"]).tf
    source = stage2.ROOT / "stage1" / f"{asset}_{minutes}.json"
    thresholds = json.loads(source.read_text("utf-8"))["thresholds"]
    others = {r["asset"]: stage2.load(r) for r in leaders if r["asset"] != asset}
    if run != "real":
        s = stage2.shuffled(
            s, 1, np.random.default_rng([base.seed, int(digest([asset, tf, run])[:8], 16)])
        )
    f = stage2.folds(s.day, base)
    found = {k: v for k, v in stage2.targets(s, base, thresholds).items() if k in cfg.labels}
    goals, _ = stage2.prepare(s, f, base, found)
    methods = ("single", "set", "beyond_single", *SCHEMES)
    journal = Journal(stage2.ROOT / "journal.db")
    journal.register(
        (
            (run, asset, tf, f"stage3_{m}", part, "combination", 0, label, part)
            for m in methods
            for part in PARTS
            for label in goals
        ),
        config,
    )
    journal.db.close()
    first = int(np.argmax(f.year[f.block] > 0))
    x = inputs(s, tf, others, pool, base, first)
    rows, gains, picks, quality = [], [], [], []
    for label, t in goals.items():
        g, number, chosen, q = evaluate(x, t, f, found[label][1], cfg, base)
        for (part, method), v in g.items():
            n = number[part]
            rows.append(
                dict(asset=asset, tf=tf, label=label, part=part, method=method, n=int(n.sum()),
                     gain=float(v.sum() / max(1, n.sum())))
            )  # fmt: skip
            gains.append(np.where(n > 0, v, np.nan))
        picks += [dict(asset=asset, tf=tf, label=label) | p for p in chosen]
        quality += [dict(asset=asset, tf=tf, label=label, model=m) | v for m, v in q.items()]
    folder = FOLDER / config[:12] / run
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        picks, columns=["asset", "tf", "label", "part", "year", "step", "feature"]
    ).to_parquet(folder / f"{asset}_{tf}.picks.parquet")
    pd.DataFrame(quality).to_parquet(folder / f"{asset}_{tf}.quality.parquet")
    temporary = folder / f"{asset}_{tf}.tmp.npz"
    names = np.unique(s.day // base.block_days)
    np.savez(temporary, gains=np.array(gains), block=names, table=json.dumps(rows))
    os.replace(temporary, folder / f"{asset}_{tf}.npz")
    return dict(
        asset=asset, tf=tf, run=run, bars=len(s.day), candidates=len(x.names), trials=len(rows)
    )


def identity(cfg: Settings, base: stage2.Settings) -> str:
    pool = (FOLDER / "pool.json").read_text("utf-8")
    return digest([cfg.model_dump(mode="json"), base.model_dump(mode="json"), pool])


def merge(items: list[tuple[int, Array, Array]]) -> list[Group]:
    """Trials with the same test blocks go through the correction together."""
    same: dict[bytes, list[tuple[int, Array, Array]]] = {}
    for item in items:
        same.setdefault(item[2].tobytes(), []).append(item)
    return [
        Group(np.array([i for i, _, _ in x]), np.array([g for _, g, _ in x]), x[0][2])
        for x in same.values()
    ]


def infer(cfg: Settings, base: stage2.Settings, run: str, reference: str) -> pd.DataFrame:
    """Common correction. Only next-window direction needs no comparison with the null run."""
    folder = FOLDER / identity(cfg, base)[:12]
    table: list[dict] = []
    plain: list[tuple[int, Array, Array]] = []
    double: list[tuple[int, Array, Array]] = []
    for path in sorted((folder / run).glob("*.npz")):
        real, null = np.load(path), np.load(folder / reference / path.name)
        rows, twins = (json.loads(str(x["table"])) for x in (real, null))
        keys = [[(r["label"], r["part"], r["method"]) for r in x] for x in (rows, twins)]
        if not np.array_equal(real["block"], null["block"]) or keys[0] != keys[1]:
            raise ValueError(f"Нулевой прогон не совпадает по составу: {path.stem}")
        for r, twin, g, z in zip(rows, twins, real["gains"], null["gains"], strict=True):
            r["null_gain"] = twin["gain"]
            use = ~np.isnan(g) & ~np.isnan(z)
            r["blocks"] = int(use.sum())
            i = len(table)
            table.append(r)
            if use.sum() < base.least_test_blocks:
                continue
            plain.append((i, g[use], real["block"][use]))
            if not (r["part"] == "side" and r["label"].startswith("next")):
                double.append((i, (g - z)[use], real["block"][use]))
    n = len(table)
    groups = merge(plain + [(i + n, g, b) for i, g, b in double])
    z, p, critical = step_down(groups, 2 * n, base.draws, base.alpha, base.seed)
    out = pd.DataFrame(table)
    second = np.zeros(n, dtype=bool)
    second[[i for i, _, _ in double]] = True
    out["z"] = np.where(second, np.minimum(z[:n], z[n:]), z[:n])
    out["p_adjusted"] = np.where(second, np.maximum(p[:n], p[n:]), p[:n])
    out.to_parquet(folder / f"tested-{run}.parquet")
    print(json.dumps(dict(run=run, trials=n, critical=round(critical, 2),
                          discoveries=int((out.p_adjusted <= base.alpha).sum()))))  # fmt: skip
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_stage3.yaml"))
    parser.add_argument("--series", nargs="*", help="Например, NG:H1")
    parser.add_argument("--run", default="real", help="real, strict1, strict2")
    parser.add_argument("--infer", action="store_true", help="Общая поправка готового прогона")
    args = parser.parse_args()
    cfg, base = settings(args.config)
    if args.infer:
        infer(cfg, base, args.run, "strict1")
        return
    index = json.loads(Path("data/forts-index.json").read_text("utf-8"))
    for row in index:
        if row["tf"] in base.timeframes and (
            not args.series or f"{row['asset']}:{row['tf']}" in args.series
        ):
            leaders = [r for r in index if r["tf"] == row["tf"] and r["asset"] in LEADERS]
            print(json.dumps(study(row, leaders, cfg, base, args.run)), flush=True)


if __name__ == "__main__":
    main()
