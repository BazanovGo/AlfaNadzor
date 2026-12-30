"""Regime probabilities now and ahead from a minimal set of instruments, walk-forward inside IS.

Two multinomial logistic models are compared for every label. `clock` knows past returns,
volatility, the regime of the past window, its age and the trading schedule. `model` also gets
the instruments. The gain of the instruments is the difference of the two, not the distance to
plain frequencies, which the schedule and volatility alone already beat.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numba import njit
from pydantic import Field

from fw.core.config import Model, digest
from fw.regimes import events, indicators, labels, stage2, stage3
from fw.regimes.journal import Journal

Array = np.ndarray
FOLDER = stage2.ROOT / "model"
VARIANTS = ("frequencies", "markov", "clock", "model")


class Settings(Model):
    stage2: Path
    assets: tuple[str, ...]
    timeframes: tuple[str, ...]
    instruments: tuple[tuple[str, str, int], ...]
    rows: int = Field(ge=1000)
    penalty: float = Field(gt=0)
    margin: float = Field(ge=0, lt=1)
    shown: int = Field(ge=50)
    draws: int = Field(ge=500)
    version: int


def settings(path: Path) -> tuple[Settings, stage2.Settings]:
    cfg = Settings.model_validate(yaml.safe_load(path.read_text("utf-8")))
    return cfg, stage2.Settings.model_validate(yaml.safe_load(cfg.stage2.read_text("utf-8")))


@njit(cache=True)
def _schedule(stamp: Array, size: Array) -> tuple[Array, Array]:
    """Break that followed this minute last time and the usual size of the bar after it."""
    n = len(stamp)
    gap, usual = np.zeros(n), np.zeros(n)
    length, level = np.full(1440, 60.0), np.full(1440, np.nan)
    last = np.full(1440, -1)
    for i in range(n):
        m = stamp[i] % 1440
        j = last[m]
        if j >= 0:  # bar j + 1 is closed by now
            length[m] = min(stamp[j + 1] - stamp[j], 5000)
            v = size[j + 1]
            if np.isfinite(v):
                level[m] = v if np.isnan(level[m]) else 0.95 * level[m] + 0.05 * v
        gap[i] = length[m]
        usual[i] = level[m] if np.isfinite(level[m]) else 0.7
        last[m] = i
    return gap, usual


def schedule(s: stage2.Series) -> Array:
    r = np.abs(s.bars.r)
    size = np.r_[np.nan, indicators.ratio(r[1:], indicators.deviation(s.bars.r, 250)[:-1])]
    gap, usual = _schedule(s.stamp.astype(np.int64), size)
    week = (s.day + 3) % 7
    return np.column_stack([np.log(gap), np.log(usual + 0.05), week / 7])


def fit(x: Array, y: Array, f: stage2.Folds, train: Array, cfg: Settings) -> Array:
    """Walk-forward probabilities, one model for every test year. NaN before the first one."""
    from sklearn.linear_model import LogisticRegression

    out = np.full((len(y), 3), np.nan)
    for year in np.unique(f.year[f.year > 0]):
        blocks = np.flatnonzero(f.year == year)
        stop = np.searchsorted(f.block, train[blocks[0]])
        rows = np.flatnonzero(y[:stop] >= 0)
        rows = rows[:: max(1, len(rows) // cfg.rows)]
        if len(rows) < 100 or len(np.unique(y[rows])) < 3:
            continue
        test = slice(*np.searchsorted(f.block, [blocks[0], blocks[-1] + 1]))
        centre, scale = x[rows].mean(axis=0), x[rows].std(axis=0) + 1e-6
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = LogisticRegression(C=cfg.penalty, max_iter=200).fit(
                np.clip((x[rows] - centre) / scale, -6, 6), y[rows]
            )
        out[test] = np.clip(m.predict_proba(np.clip((x[test] - centre) / scale, -6, 6)), 1e-4, 1)
    return out


def interval(gain: Array, count: Array, draws: int, seed: int) -> list[float]:
    """Mean gain per bar with a 95% interval, calendar blocks are drawn with replacement."""
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(gain), (draws, len(gain)))
    boot = gain[pick].sum(axis=1) / count[pick].sum(axis=1)
    return [float(v) for v in (gain.sum() / count.sum(), *np.quantile(boot, [0.025, 0.975]))]


def delays(call: Array, y: Array, longest: int = 30) -> tuple[list[int], int]:
    """Bars from the start of an up or down regime to its first correct call, and the missed."""
    out, missed = np.zeros(longest + 1, dtype=int), 0
    edges = np.r_[0, np.flatnonzero(np.diff(y)) + 1, len(y)]
    for a, z in zip(edges[:-1], edges[1:], strict=True):
        if a and y[a] in (0, 2) and y[a - 1] >= 0:
            hit = np.flatnonzero(call[a:z] == y[a])
            if len(hit):
                out[min(int(hit[0]), longest)] += 1
            else:
                missed += 1
    return out.tolist(), missed


def survival(state: Array, longest: int = 80) -> dict[str, list[float]]:
    """Share of trends and of flats that last longer than 0, 1, 2, ... bars. Causal states."""
    edges = np.r_[0, np.flatnonzero(np.diff(state)) + 1, len(state)]
    size, value = np.diff(edges)[1:-1], state[edges[1:-2]]  # the first and the last are cut
    out = {}
    for name, own in (("trend", (value == 0) | (value == 2)), ("flat", value == 1)):
        x = np.sort(size[own])
        later = len(x) - np.searchsorted(x, np.arange(longest + 1), side="right")
        out[name] = [round(float(v), 4) for v in later / max(1, len(x))]
    return out


def verdict(p: Array, margin: float) -> Array:
    """0 down, 1 flat, 2 up, 3 unknown when the two best probabilities are close."""
    top = np.sort(p, axis=1)
    return np.where(top[:, 2] - top[:, 1] < margin, 3, p.argmax(axis=1))


def quality(p: Array, y: Array, margin: float) -> dict[str, Any]:
    """Scores of known labels: Brier, calibration, confusion with and without the unknown."""
    hot = np.eye(3)[y]
    cell = np.minimum((p * 10).astype(int), 9)
    bins = [
        [
            [int(np.sum(k := cell[:, c] == i)), float(p[k, c].mean()) if k.any() else 0.0,
             float(hot[k, c].mean()) if k.any() else 0.0]
            for i in range(10)
        ]
        for c in range(3)
    ]  # fmt: skip
    error = sum(abs(a - b) * n for one in bins for n, a, b in one) / (3 * len(y))
    call = verdict(p, margin)
    table = np.zeros((3, 4), dtype=int)
    np.add.at(table, (y, call), 1)
    said = call < 3
    lift = (p / p.mean(axis=0)).argmax(axis=1)
    return dict(
        n=len(y), brier=float(((p - hot) ** 2).sum(axis=1).mean()), calibration_error=float(error),
        bins=bins, confusion=table.tolist(), answered=float(said.mean()),
        accuracy=float((call[said] == y[said]).mean()) if said.any() else None,
        balanced=float(np.mean([(lift[y == c] == c).mean() for c in range(3)])),
    )  # fmt: skip


def study(row: dict[str, Any], path: Path, run: str) -> dict[str, Any]:
    cfg, base = settings(path)
    asset, tf = row["asset"], row["tf"]
    config = digest([cfg.model_dump(mode="json"), base.model_dump(mode="json")])
    s = stage2.load(row)
    if run != "real":
        s = stage2.shuffled(s, 1, np.random.default_rng([base.seed, cfg.version, len(s.day)]))
    f = stage2.folds(s.day, base)
    sigma = labels.trailing_sigma(labels.log_returns(s.bars.close, s.segment), 250)
    goals = {}
    for mode, n in (("now", 20), *(("next", h) for h in base.horizons)):
        z = labels.classify(labels.displacement(s.bars.close, sigma, s.segment, n, mode), base.k)
        reach = n // 2 if mode == "now" else n
        if reach <= f.bars:
            code = np.where(np.isnan(z), -1, np.nan_to_num(z) + 1).astype(np.int64)
            goals[f"{mode}_{n}"] = (code, reach, n)
    journal = Journal(stage2.ROOT / "journal.db")
    journal.register(
        ((run, asset, tf, "regime_model", v, "model", 0, g, "regime") for g in goals
         for v in ("clock", "model")),
        config,
    )  # fmt: skip
    journal.db.close()
    state, _ = stage2.past_state(s, 20, base.k)
    age = events.past_age(state)
    plain = np.column_stack(
        [stage2.design(s), schedule(s), *(state == k for k in (0, 1, 2)), np.log1p(age)]
    ).astype(np.float32)
    extra = np.nan_to_num(
        np.column_stack([stage3.raw(s.bars, a, o, p) for a, o, p in cfg.instruments])
    )
    tools = np.column_stack([plain, np.clip(extra, -20, 20), np.abs(np.clip(extra, -20, 20))])
    tested = f.year[f.block] > 0
    zero = np.zeros(len(s.day), dtype=np.int64)
    report: dict[str, Any] = dict(asset=asset, tf=tf, run=run, goals={})
    tail: dict[str, Any] = {}
    for name, (y, reach, n) in goals.items():
        train = f.train(reach)
        before, _ = stage2.past_state(s, n // 2 if name.startswith("now") else n, base.k)
        p = {}
        for v, code, size in (("frequencies", zero, 1), ("markov", before, 4)):
            counts = stage2._count(f.block, code, y, f.count, size)
            p[v] = stage2.probabilities(counts, train, base.prior)[f.block, code]
        p["clock"], p["model"] = (fit(x, y, f, train, cfg) for x in (plain, tools))
        use = tested & (y >= 0) & np.isfinite(p["model"][:, 0]) & np.isfinite(p["clock"][:, 0])
        if not use.any():
            continue
        count = np.bincount(f.block[use], minlength=f.count).astype(float)
        loss = {
            v: np.bincount(f.block[use], -np.log(q[use, y[use]]), f.count) for v, q in p.items()
        }
        seen = count > 0
        best = min(("frequencies", "markov"), key=lambda v: float(loss[v].sum()))
        moved = use & (y != 1)
        side = {}
        for v in ("clock", "model"):
            q = p[v][moved]
            side[v] = np.bincount(
                f.block[moved],
                -np.log(q[np.arange(len(q)), y[moved]] / (q[:, 0] + q[:, 2])),
                f.count,
            )
        sided = np.bincount(f.block[moved], minlength=f.count).astype(float)
        options = (cfg.draws, base.seed)
        q = p["model"]
        moves = np.zeros((3, 3), dtype=int)
        known = use & (before < 3)
        np.add.at(moves, (before[known], y[known]), 1)
        found = quality(q[use], y[use], cfg.margin) | dict(
            loss={v: float(x.sum() / count.sum()) for v, x in loss.items()},
            best=best,
            schedule=interval((loss[best] - loss["clock"])[seen], count[seen], *options),
            tools=interval((loss["clock"] - loss["model"])[seen], count[seen], *options),
            side=interval((side["clock"] - side["model"])[seen], sided[seen], *options),
            coin=interval(
                (sided * np.log(2) - side["model"])[seen], sided[seen], *options
            ),
            transitions=moves.tolist(),
            years={
                str(k): float(
                    (loss["clock"] - loss["model"])[f.year == k].sum() / count[f.year == k].sum()
                )
                for k in np.unique(f.year[seen]) if k
            },
        )  # fmt: skip
        if name == "now_20":
            call = verdict(np.where(np.isfinite(q), q, 1 / 3), cfg.margin)
            late, missed = delays(call[tested], y[tested])
            found |= dict(
                delays=late, missed=missed,
                switches=float(100 * np.mean(np.diff(call[tested]) != 0)),
            )  # fmt: skip
        report["goals"][name] = found
        tail[name] = np.round(q[-cfg.shown :], 3).tolist()
        tail[f"{name}_true"] = y[-cfg.shown :].tolist()
    report["survival"] = survival(state[state < 3])
    if run == "real":
        z = np.nan_to_num(stage3.scaled_return(s.bars, 20))[-cfg.shown :]
        c = s.bars.close[-cfg.shown :]
        report["tail"] = tail | dict(
            # An index, not quotes: the report never contains source prices.
            index=np.round(100 * c / c[0], 3).tolist(), stamp=s.stamp[-cfg.shown :].tolist(),
            strength=np.round(np.abs(z), 2).tolist(), state=state[-cfg.shown :].tolist(),
            age=age[-cfg.shown :].astype(int).tolist(),
        )  # fmt: skip
    folder = FOLDER / config[:12] / run
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, allow_nan=False).replace("NaN", "null")
    (folder / f"{asset}_{tf}.json").write_text(text, "utf-8")
    return dict(asset=asset, tf=tf, run=run, goals=len(report["goals"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_model.yaml"))
    parser.add_argument("--series", nargs="*", help="Например, NG:H1")
    parser.add_argument("--run", default="real", help="real, strict1")
    args = parser.parse_args()
    cfg, _ = settings(args.config)
    for row in json.loads(Path("data/forts-index.json").read_text("utf-8")):
        if row["asset"] in cfg.assets and row["tf"] in cfg.timeframes:
            if not args.series or f"{row['asset']}:{row['tf']}" in args.series:
                print(json.dumps(study(row, args.config, args.run)), flush=True)


if __name__ == "__main__":
    main()
