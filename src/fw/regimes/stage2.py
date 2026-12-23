"""Stage 2: every instrument alone against five base models, walk-forward inside IS.

A feature becomes probabilities through the regime frequencies of its value interval in the
past. Three trials per feature and label: `alone` compares it with the best base model, `added`
measures what it adds to that model, `direction` scores only up against down on the bars that
moved. Losses are summed in calendar blocks, which are the unit of all inference.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numba import njit
from pydantic import Field

from fw.core import Query
from fw.core.config import Model, digest
from fw.data import read
from fw.data.series import continuous
from fw.regimes import indicators, labels
from fw.regimes.journal import Journal

Array = np.ndarray
ROOT = Path("data/regimes")
BASES = ("frequencies", "persistence", "markov", "past_sign", "logit")


class Settings(Model):
    timeframes: tuple[str, ...]
    periods: tuple[int, ...]
    window: int = Field(ge=20)
    bins: int = Field(ge=3, le=50)
    now_lengths: tuple[int, ...]
    horizons: tuple[int, ...]
    scan_from: int = Field(ge=5)
    k: float = Field(gt=0)
    block_days: int = Field(ge=7)
    least_blocks: int = Field(ge=2)
    least_test_blocks: int = Field(ge=8)
    prior: float = Field(gt=0)
    logit_rows: int = Field(ge=1000)
    tests: tuple[str, ...]
    draws: int = Field(ge=1000)
    alpha: float = Field(gt=0, lt=0.5)
    seed: int
    version: int


@dataclass(frozen=True)
class Series:
    bars: indicators.Bars
    segment: Array
    day: Array  # days since the epoch of the bar's trading date
    hour: Array  # clock hour of the bar's end, 0 on daily bars
    stamp: Array  # last minute of the bar since the epoch


def load(row: dict[str, Any]) -> Series:
    q, boundary = Query.model_validate(row["query"]), date.fromisoformat(row["oos_from"])
    x = continuous(q, read(q, before=boundary), q.tickers[0])
    if x.tradedate.max() >= boundary:
        raise ValueError("В исследование попал период OOS")
    excluded = x.excluded.astype(bool)
    segment = excluded.ne(excluded.shift(fill_value=False)).cumsum()[~excluded].to_numpy(int)
    x = x[~excluded]
    o, h, lo, c = (x[f"signal_{c}"].to_numpy(float) for c in ("open", "high", "low", "close"))
    codes = pd.factorize(x.tradedate)[0]
    day = pd.to_datetime(x.tradedate).to_numpy().astype("datetime64[D]").astype(int)
    return Series(
        indicators.Bars(o, h, lo, c, x.volume.to_numpy(float), codes),
        segment,
        day.astype(np.int64),
        np.zeros(len(x), dtype=int) if q.tf == "1440min" else x.index.hour.to_numpy(),
        x.index.as_unit("ns").asi8 // 60_000_000_000,
    )


def shuffled(s: Series, block: int, rng: np.random.Generator) -> Series:
    """Null pipeline: real bars in shuffled blocks, calendar and volume shape kept in place."""
    b = s.bars
    previous = np.r_[b.open[0], b.close[:-1]]
    shape = np.column_stack([np.log(x / previous) for x in (b.open, b.high, b.low, b.close)])
    n = len(shape)
    order = np.concatenate(
        [np.arange(a, min(a + block, n)) for a in rng.permutation(np.arange(0, n, block))]
    )
    shape = shape[order]
    shape = shape - shape[:, 3].mean()
    close = np.cumsum(shape[:, 3])
    level = np.r_[0.0, close[:-1]]
    o, h, lo, c = (np.exp(level + shape[:, i]) for i in range(4))
    return Series(
        indicators.Bars(o, h, lo, c, b.volume[order], b.day),
        np.zeros(n, dtype=int),
        s.day,
        s.hour,
        s.stamp,
    )


def targets(s: Series, cfg: Settings, thresholds: dict[str, float]) -> dict[str, tuple[Array, int]]:
    """Reference labels as codes 0 down, 1 flat, 2 up, -1 unknown, with their future reach."""
    c, seg = s.bars.close, s.segment
    sigma = labels.trailing_sigma(labels.log_returns(c, seg), 250)
    out = {}
    for mode, lengths in (("now", cfg.now_lengths), ("next", cfg.horizons)):
        for n in lengths:
            reach = n - n // 2 if mode == "now" else n
            found = {
                "displacement": labels.classify(labels.displacement(c, sigma, seg, n, mode), cfg.k)
            }
            if n >= cfg.scan_from:
                scan = np.where(np.isfinite(sigma), labels.scan_score(c, seg, n, mode), np.nan)
                found["scan"] = labels.classify(scan, thresholds[f"{mode}_{n}_scan_matched"])
            for kind, x in found.items():
                code = np.where(np.isnan(x), -1, np.nan_to_num(x) + 1).astype(np.int8)
                out[f"{mode}_{n}_{kind}"] = (code, reach)
    return out


@dataclass(frozen=True)
class Folds:
    block: Array  # block number of every bar
    year: Array  # test year of every block, 0 before the first one
    bars: float  # median bars per block

    @property
    def count(self) -> int:
        return len(self.year)

    def train(self, reach: int) -> Array:
        """Number of blocks known before each block's test year, purged by the label reach."""
        first = {y: int(np.argmax(self.year == y)) for y in np.unique(self.year[self.year > 0])}
        purge = 1 + int(np.ceil(reach / self.bars))
        return np.array([max(0, first[y] - purge) if y else 0 for y in self.year])


def folds(day: Array, cfg: Settings) -> Folds:
    raw = day // cfg.block_days
    names, block = np.unique(raw, return_inverse=True)
    starts = pd.to_datetime(names * cfg.block_days, unit="D").year.to_numpy()
    year = np.zeros(len(names), dtype=int)
    for y in np.unique(starts):
        if np.sum(starts < y) >= cfg.least_blocks:
            year[starts == y] = y
    return Folds(block.astype(np.int64), year, float(np.median(np.bincount(block))))


@njit(cache=True)
def _count(block: Array, code: Array, label: Array, blocks: int, codes: int) -> Array:
    out = np.zeros((blocks, codes, 3))
    for i in range(len(code)):
        if label[i] >= 0:
            out[block[i], code[i], label[i]] += 1
    return out


def probabilities(counts: Array, train: Array, prior: float) -> Array:
    """Past-only class probabilities for every block and code, shrunk to the past base rate."""
    past = np.concatenate([np.zeros((1, *counts.shape[1:])), np.cumsum(counts, axis=0)])[train]
    base = past.sum(axis=1, keepdims=True) + 1
    base = base / base.sum(axis=2, keepdims=True)
    return (past + prior * base) / (past.sum(axis=2, keepdims=True) + prior)


def losses(counts: Array, p: Array, year: Array) -> Array:
    """Log loss summed in test blocks."""
    out = -(counts * np.log(p)).sum(axis=(1, 2))
    return np.where(year > 0, out, 0.0)


def sided(counts: Array, p: Array, year: Array) -> Array:
    """Loss of up against down on the bars that were not flat."""
    q = p[:, :, [0, 2]] / p[:, :, [0, 2]].sum(axis=2, keepdims=True)
    return losses(counts[:, :, [0, 2]], q, year)


def edges(x: Array, first: int, bins: int) -> Array:
    past = x[:first]
    past = past[~np.isnan(past)]
    if len(past) < 20 * bins:
        return np.array([])
    values = np.unique(past)
    if len(values) <= bins:
        return (values[1:] + values[:-1]) / 2
    return np.unique(np.quantile(past, np.arange(1, bins) / bins))


def encode(x: Array, cuts: Array, bins: int) -> Array:
    code = np.searchsorted(cuts, x, side="right")
    return np.where(np.isnan(x), bins, code).astype(np.int64)


def past_state(s: Series, n: int, k: float) -> tuple[Array, Array]:
    """Regime and sign of the displacement over the last n bars. Causal."""
    c = s.bars.c
    r = labels.log_returns(s.bars.close, s.segment)
    z = (c - indicators.lag(c, n)) / (indicators.lag(labels.trailing_sigma(r, 250), n) * n**0.5)
    state = np.where(np.isnan(z), 3, np.nan_to_num(labels.classify(z, k)) + 1)
    sign = np.where(np.isnan(z), 3, np.sign(np.nan_to_num(z)) + 1)
    return state.astype(np.int64), sign.astype(np.int64)


def design(s: Series) -> Array:
    """Inputs of the logistic base model: past returns, their sizes, volatility, clock hour."""
    c, r = s.bars.c, s.bars.r
    sigma = indicators.deviation(r, 250)
    columns = []
    for n in (1, 3, 10, 25, 50, 100):
        z = np.clip(indicators.ratio(c - indicators.lag(c, n), sigma * n**0.5), -5, 5)
        columns += [z, np.abs(z)]
    columns.append(np.log(indicators.ratio(indicators.deviation(r, 20), sigma) + 0.05))
    columns.append(np.log(indicators.ratio(indicators.deviation(r, 5), sigma) + 0.05))
    # The labels are scaled by sigma, so its excess over the long level is known information.
    columns.append(np.log(indicators.ratio(sigma, indicators.deviation(r, 1500)) + 0.05))
    hours = np.unique(s.hour)
    columns += [(s.hour == h).astype(np.float32) for h in hours[1:]]
    return np.nan_to_num(np.column_stack([x.astype(np.float32) for x in columns]))


def logit(x: Array, y: Array, f: Folds, train: Array, cfg: Settings) -> Array:
    """Walk-forward probabilities of the logistic model. NaN before the first test year."""
    from sklearn.linear_model import LogisticRegression

    out = np.full((len(y), 3), np.nan, dtype=np.float32)
    for year in np.unique(f.year[f.year > 0]):
        blocks = np.flatnonzero(f.year == year)
        stop = np.searchsorted(f.block, train[blocks[0]])
        rows = np.flatnonzero(y[:stop] >= 0)
        test = slice(*np.searchsorted(f.block, [blocks[0], blocks[-1] + 1]))
        base = np.bincount(y[rows], minlength=3) + 1.0
        out[test] = base / base.sum()
        if len(rows) < 100:
            continue
        rows = rows[:: max(1, len(rows) // cfg.logit_rows)]
        if len(np.unique(y[rows])) < 3:
            continue
        model = LogisticRegression(C=0.1, max_iter=200).fit(x[rows], y[rows])
        out[test] = np.clip(model.predict_proba(x[test]), 1e-4, 1)
    return out


@njit(cache=True)
def _residual(block: Array, code: Array, p: Array, label: Array, blocks: int, codes: int) -> Array:
    """Sums of the base model's probabilities by block, code and class."""
    out = np.zeros((blocks, codes, 3))
    for i in range(len(code)):
        if label[i] >= 0 and not np.isnan(p[i, 0]):
            for c in range(3):
                out[block[i], code[i], c] += p[i, c]
    return out


@njit(cache=True)
def _added(block: Array, code: Array, p: Array, label: Array, lift: Array, use: Array) -> Array:
    """Loss of the base model minus the loss after the past correction of the code."""
    out = np.zeros(len(use))
    for i in range(len(code)):
        b = block[i]
        if label[i] < 0 or not use[b]:
            continue
        k = code[i]
        s = 0.0
        for c in range(3):
            s += p[i, c] * lift[b, k, c]
        out[b] += np.log(lift[b, k, label[i]] / s)
    return out


@dataclass(frozen=True)
class Target:
    code: Array
    train: Array
    p: Array  # walk-forward probabilities of the best base model for every bar
    base: Array  # its loss in every block
    best: str
    trivial: Array  # gain of its plain recalibration, not credited to an instrument
    side: Array  # loss of the best base model on direction
    side_best: str
    n: Array  # known labels in every block
    moved: Array  # known labels that are not flat


def correction(
    f: Folds, code: Array, t: Array, p: Array, y: Array, counts: Array, prior: float
) -> tuple[Array, Array]:
    """Gain from multiplying the base probabilities by the past observed to expected ratio."""

    def past(x: Array) -> Array:
        return np.concatenate([np.zeros((1, *x.shape[1:])), np.cumsum(x, axis=0)])[t]

    model = past(_residual(f.block, code, p, y, f.count, counts.shape[1]))
    real = past(np.where((f.year > 0)[:, None, None], counts, 0))
    use = (f.year > 0) & (model.sum(axis=(1, 2)) > 0)
    return _added(f.block, code, p, y, (real + prior) / (model + prior), use), use


def prepare(
    s: Series, f: Folds, cfg: Settings, found: dict[str, tuple[Array, int]]
) -> tuple[dict[str, Target], list[dict]]:
    x = design(s)
    out, table = {}, []
    zero = np.zeros(len(s.day), dtype=np.int64)
    for name, (y, reach) in found.items():
        if reach > f.bars:
            continue
        mode, n, _ = name.split("_")
        train = f.train(reach)
        state, sign = past_state(s, max(1, int(n) // 2 if mode == "now" else int(n)), cfg.k)
        full, side, lookup = {}, {}, {}
        for key, code, size in (
            ("frequencies", zero, 1),
            ("markov", state, 4),
            ("past_sign", sign, 4),
        ):
            counts = _count(f.block, code, y, f.count, size)
            q = probabilities(counts, train, cfg.prior)
            full[key], side[key] = losses(counts, q, f.year), sided(counts, q, f.year)
            lookup[key] = (code, q)
        # Persistence: one past probability that the regime stays, the rest is split equally.
        moves = _count(f.block, state, y, f.count, 4)
        done = np.cumsum(moves[:, :3], axis=0)
        stay = np.array(
            [np.trace(done[t - 1]) / max(1, done[t - 1].sum()) if t else 1 / 3 for t in train]
        )
        stay = np.clip(stay, 0.01, 0.99)
        q = np.full((f.count, 4, 3), 1 / 3)
        for i in range(3):
            q[:, i] = ((1 - stay) / 2)[:, None]
            q[:, i, i] = stay
        full["persistence"], side["persistence"] = losses(moves, q, f.year), sided(moves, q, f.year)
        lookup["persistence"] = (state, q)
        p = logit(x, y, f, train, cfg)
        ok = (y >= 0) & ~np.isnan(p[:, 0])
        full["logit"] = np.bincount(f.block[ok], -np.log(p[ok, y[ok]].astype(float)), f.count)
        ok &= y != 1
        chance = p[ok, y[ok]] / (p[ok, 0] + p[ok, 2])
        side["logit"] = np.bincount(f.block[ok], -np.log(chance.astype(float)), f.count)
        best = min(BASES, key=lambda k: full[k].sum())
        if best != "logit":
            code, q = lookup[best]
            p = q[f.block, code].astype(np.float32)
            p[f.year[f.block] == 0] = np.nan
        counts = _count(f.block, zero, y, f.count, 1)
        trivial, _ = correction(f, zero, train, p, y, counts, cfg.prior)
        # A failed recalibration is not a merit of the instrument either.
        trivial = trivial if trivial.sum() > 0 else np.zeros_like(trivial)
        by_class = counts[:, 0] * (f.year > 0)[:, None]
        n_all, moved = by_class.sum(axis=1), by_class[:, [0, 2]].sum(axis=1)
        side["coin"] = moved * np.log(2)
        side_best = min(side, key=lambda k: float(side[k].sum()))
        out[name] = Target(
            y, train, p, full[best], best, trivial, side[side_best], side_best, n_all, moved
        )
        table.append(
            dict(label=name, n=int(n_all.sum()), best=best, side_best=side_best)
            | {k: float(v.sum() / n_all.sum()) for k, v in full.items()}
            | {f"side_{k}": float(v.sum() / moved.sum()) for k, v in side.items()}
        )
    return out, table


@njit(cache=True)
def _behaviour(call: Array, y: Array) -> tuple[float, float, float, float]:
    """Switches per 100 bars, median delay of a caught regime, share missed, median run."""
    n = switches = 0
    delays = []
    missed = onsets = 0
    i = 0
    size = len(y)
    for j in range(1, size):
        if y[j] >= 0 and y[j - 1] >= 0:
            n += 1
            switches += call[j] != call[j - 1]
    while i < size:
        j = i
        while j < size and y[j] == y[i]:
            j += 1
        if i and y[i] in (0, 2) and y[i - 1] >= 0:
            onsets += 1
            hit = -1
            for k in range(i, j):
                if call[k] == y[i]:
                    hit = k - i
                    break
            if hit < 0:
                missed += 1
            else:
                delays.append(hit)
        i = j
    delay = float(np.median(np.array(delays))) if delays else np.nan
    return 100 * switches / max(n, 1), delay, missed / max(onsets, 1), float(onsets)


def recognition(
    counts: Array, p: Array, train: Array, year: Array, code: Array, block: Array, y: Array
) -> dict[str, float]:
    """Classes are called by the largest lift over the past base rate."""
    seen = np.concatenate([np.zeros((1, 3)), np.cumsum(counts.sum(axis=1), axis=0)])[train] + 1
    prior = seen / seen.sum(axis=1, keepdims=True)
    call = (p / prior[:, None, :]).argmax(axis=2)
    table = np.zeros((3, 3))
    for b in np.flatnonzero(year > 0):
        for k in range(counts.shape[1]):
            table[:, call[b, k]] += counts[b, k]
    recall = np.diag(table) / np.maximum(table.sum(axis=1), 1)
    precision = np.diag(table) / np.maximum(table.sum(axis=0), 1)
    f1 = 2 * recall * precision / np.maximum(recall + precision, 1e-12)
    use = year[block] > 0
    switches, delay, missed, _ = _behaviour(call[block, code][use], y[use])
    wrong = (table[0, 2] + table[2, 0]) / max(table[[0, 2]].sum(), 1)
    return dict(
        balanced=float(recall.mean()), f1=float(f1.mean()), down=float(recall[0]),
        flat=float(recall[1]), up=float(recall[2]), opposite=float(wrong),
        switches=switches, delay=delay, missed=missed,
    )  # fmt: skip


def plan(s: Series, cfg: Settings) -> Iterator[tuple[str, int, str, str]]:
    """All features of the series, listed on a short prefix without looking at results."""
    b = s.bars
    head = indicators.Bars(*(x[:1500] for x in (b.open, b.high, b.low, b.close, b.volume, b.day)))
    for name in indicators.INSTRUMENTS:
        for p in cfg.periods[:1] if name in indicators.SINGLE else cfg.periods:
            for output, derivative, _ in indicators.features(head, name, p, cfg.window):
                yield name, p, output, derivative


def study(row: dict[str, Any], cfg: Settings, run: str = "real") -> dict[str, Any]:
    asset, tf = row["asset"], row["tf"]
    config = digest(cfg.model_dump(mode="json"))
    s = load(row)
    minutes = Query.model_validate(row["query"]).tf
    thresholds = json.loads((ROOT / "stage1" / f"{asset}_{minutes}.json").read_text("utf-8"))[
        "thresholds"
    ]
    if run != "real":
        # null keeps 10-bar blocks, strict destroys every link between bars.
        s = shuffled(
            s,
            1 if run.startswith("strict") else 10,
            np.random.default_rng([cfg.seed, int(digest([asset, tf, run])[:8], 16)]),
        )
    f = folds(s.day, cfg)
    goals, table = prepare(s, f, cfg, targets(s, cfg, thresholds))
    journal = Journal(ROOT / "journal.db")
    journal.register(
        (
            (run, asset, tf, name, output, derivative, p, label, test)
            for name, p, output, derivative in plan(s, cfg)
            for label in goals
            for test in cfg.tests
        ),
        config,
    )
    known = journal.registered(run, asset, tf, config)
    journal.db.close()
    tested = np.flatnonzero(f.year > 0)
    first = int(np.searchsorted(f.block, tested[0])) if len(tested) else 0
    rows: list[dict[str, Any]] = []
    gains: list[Array] = []
    for name in indicators.INSTRUMENTS:
        for p in cfg.periods[:1] if name in indicators.SINGLE else cfg.periods:
            for output, derivative, x in indicators.features(s.bars, name, p, cfg.window):
                cuts = edges(x, first, cfg.bins)
                code = encode(x, cuts, cfg.bins)
                for label, t in goals.items():
                    key = (name, output, derivative, p, label)
                    if any((*key, test) not in known for test in cfg.tests):
                        raise ValueError(f"Испытание не записано в журнал: {key}")
                    counts = _count(f.block, code, t.code, f.count, cfg.bins + 1)
                    prob = probabilities(counts, t.train, cfg.prior)
                    alone = t.base - losses(counts, prob, f.year)
                    added, use = correction(f, code, t.train, t.p, t.code, counts, cfg.prior)
                    turn = t.side - sided(counts, prob, f.year)
                    results = dict(
                        alone=(alone, t.n.sum(), t.best),
                        added=(added - t.trivial, t.n[use].sum(), t.best),
                        direction=(turn, t.moved.sum(), t.side_best),
                    )
                    extra = {}
                    if label.startswith("now"):
                        extra = recognition(counts, prob, t.train, f.year, code, f.block, t.code)
                    for test in cfg.tests:
                        g, n, base = results[test]
                        rows.append(
                            dict(
                                instrument=name,
                                output=output,
                                derivative=derivative,
                                period=p,
                                label=label,
                                test=test,
                                n=int(n),
                                base=base,
                                gain=float(g.sum() / max(n, 1)),
                                **(extra if test == "alone" else {}),
                            )  # fmt: skip
                        )
                        gains.append(g.astype(np.float32))
    folder = ROOT / "stage2" / config[:12] / run
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows).assign(asset=asset, tf=tf, run=run)
    frame.to_parquet(folder / f"{asset}_{tf}.parquet")
    names = np.unique(s.day // cfg.block_days)
    temporary = folder / f"{asset}_{tf}.tmp.npz"
    np.savez(temporary, gains=np.array(gains), block=names, year=f.year, table=json.dumps(table))
    os.replace(temporary, folder / f"{asset}_{tf}.npz")
    return dict(
        asset=asset, tf=tf, run=run, bars=len(s.day), trials=len(rows), test_blocks=len(tested)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_stage2.yaml"))
    parser.add_argument("--series", nargs="*", help="Например, NG:H1")
    parser.add_argument("--run", default="real", help="real, null1, strict1, ...")
    args = parser.parse_args()
    cfg = Settings.model_validate(yaml.safe_load(args.config.read_text("utf-8")))
    for row in json.loads(Path("data/forts-index.json").read_text("utf-8")):
        if "blocked" in row:
            raise ValueError(f"Ряд {row['asset']} заблокирован")
        if row["tf"] in cfg.timeframes and (
            not args.series or f"{row['asset']}:{row['tf']}" in args.series
        ):
            print(json.dumps(study(row, cfg, args.run), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
