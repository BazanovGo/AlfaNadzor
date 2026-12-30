"""Stage 4: learned models against the base model and the simple set of stage 3.

boosting  gradient boosted trees on all features, corrected towards the base model
bayes     logistic model with a normal prior on the weights of all single-feature steps
hmm       hidden Markov model of returns, ranges and volume, filtered probabilities only
clusters  k-means on a few plain features
change    online Bayesian change point detection, run length and side of the current run
simple    the greedy set of stage 3, the model a complex one has to beat

Every model is fitted again for each test year on the purged past. The number of trees, the
strength of the prior and whether the model is used at all are decided on the last part of it.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numba import njit
from pydantic import Field

from fw.core import Query
from fw.core.config import Model, digest
from fw.regimes import events, indicators, stage2, stage3
from fw.regimes.events import Event, Ready, base_odds
from fw.regimes.inference import step_down
from fw.regimes.journal import Journal
from fw.regimes.stage3 import loss, merge, select, tally, thin

Array = np.ndarray
FOLDER = stage2.ROOT / "stage4"
METHODS = ("simple", "boosting", "bayes", "hmm", "clusters", "change")


class Settings(Model):
    events: Path
    questions: tuple[str, ...]
    rows: int = Field(ge=1000)
    held: float = Field(gt=0, lt=0.5)
    trees: int = Field(ge=10)
    learning_rate: float = Field(gt=0, le=1)
    leaves: int = Field(ge=2)
    leaf_rows: int = Field(ge=20)
    states: int = Field(ge=2, le=6)
    clusters: int = Field(ge=2, le=18)
    penalties: tuple[float, ...]
    version: int


def settings(path: Path) -> Settings:
    return Settings.model_validate(yaml.safe_load(path.read_text("utf-8")))


@njit(cache=True)
def run_length(x: Array, hazard: float, longest: int) -> tuple[Array, Array]:
    """Expected run length and mean of the current run. Normal data with a known unit scale."""
    n = len(x)
    p = np.zeros(longest + 1)
    p[0] = 1.0
    total = np.zeros(longest + 1)
    length, level = np.zeros(n), np.zeros(n)
    for i in range(n):
        q, t = np.zeros(longest + 1), np.zeros(longest + 1)
        change = 0.0
        for r in range(longest + 1):
            if p[r] < 1e-8:
                continue
            # The mean of a run has a normal prior with deviation 0.5.
            var = 1 / (r + 4.0)
            mu = total[r] * var
            d = x[i] - mu
            like = p[r] * np.exp(-0.5 * d * d / (1 + var)) / np.sqrt(1 + var)
            k = min(r + 1, longest)
            grown = like * (1 - hazard)
            if q[k] + grown > 0:
                t[k] = (t[k] * q[k] + (total[r] + x[i]) * grown) / (q[k] + grown)
            q[k] += grown
            change += like * hazard
        q[0] = change
        s = q.sum()
        if s <= 0:
            q[:] = 0
            q[0] = s = 1.0
        q /= s
        for r in range(longest + 1):
            length[i] += q[r] * r
            level[i] += q[r] * t[r] / (r + 4.0)
        p, total = q, t
    return length, level


@njit(cache=True)
def filtered(like: Array, start: Array, move: Array) -> Array:
    """Forward probabilities of the hidden states: bar t uses nothing after t."""
    n, k = like.shape
    out = np.empty((n, k))
    p = start.copy()
    for i in range(n):
        if i:
            p = p @ move
        p = p * np.exp(like[i] - like[i].max())
        p = p / p.sum()
        out[i] = p
    return out


def market(s: stage2.Series) -> Array:
    """Inputs of the hidden Markov model: scaled return, range and volume."""
    b = s.bars
    sigma = indicators.deviation(b.r, 250)
    r = np.clip(indicators.ratio(b.r, sigma), -5, 5)
    span = np.log(np.clip(indicators.ratio(b.range, b.unit), 0.05, 20))
    volume = np.log(b.volume + 1)
    volume = np.clip(volume - indicators.mean(volume, 250), -5, 5)
    return np.nan_to_num(np.column_stack([r, span, volume]))


def hidden(x: Array, stop: int, cfg: Settings, seed: int) -> Array:
    """States fitted on the past and filtered over the whole series, coded by state and doubt."""
    from hmmlearn.hmm import GaussianHMM

    past = x[max(0, stop - cfg.rows) : stop]
    model = GaussianHMM(cfg.states, "diag", n_iter=25, tol=1.0, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(past)
    move = np.clip(model.transmat_, 1e-6, 1)
    move /= move.sum(axis=1, keepdims=True)
    cov = np.array([np.diag(c) for c in model.covars_])
    like = -0.5 * (((x[:, None] - model.means_) ** 2 / cov) + np.log(cov)).sum(axis=2)
    p = filtered(like, np.full(cfg.states, 1 / cfg.states), move)
    order = np.argsort(model.means_[:, 1])  # calm to stormy, only for readable reports
    p = p[:, order]
    state = p.argmax(axis=1)
    return (state * 3 + np.digitize(p.max(axis=1), [0.7, 0.95])).astype(np.int8)


def plain(s: stage2.Series) -> Array:
    b = s.bars
    columns = [
        stage3.raw(b, "price_sma", "distance"),
        stage3.raw(b, "price_sma", "distance", 70),
        stage3.raw(b, "adx", "level"),
        stage3.raw(b, "rsi", "level"),
        stage3.raw(b, "efficiency", "level"),
        stage3.raw(b, "natr", "ratio"),
        stage3.raw(b, "narrow_range", "place", 70),
        stage3.raw(b, "relative_volume", "level"),
    ]
    return np.nan_to_num(np.column_stack(columns))


def grouped(x: Array, stop: int, cfg: Settings, seed: int) -> Array:
    from sklearn.cluster import KMeans

    past = x[:stop][:: max(1, stop // cfg.rows)]
    centre, scale = past.mean(axis=0), past.std(axis=0) + 1e-9
    model = KMeans(cfg.clusters, n_init=3, random_state=seed).fit(
        np.clip((past - centre) / scale, -5, 5)
    )
    return model.predict(np.clip((x - centre) / scale, -5, 5)).astype(np.int8)


def changing(s: stage2.Series, first: int, bins: int) -> Array:
    x = np.nan_to_num(
        np.clip(indicators.ratio(s.bars.r, indicators.deviation(s.bars.r, 250)), -5, 5)
    )
    length, level = run_length(x, 1 / 100, 300)
    cuts = stage2.edges(length, first, 6)
    side = np.digitize(level, [-0.1, 0.1])
    return (stage2.encode(length, cuts, 6) * 3 + side).astype(np.int8)[None]


def shrink(y: Array, f: Array, g: Array) -> float:
    """Share of the model's correction worth keeping on held-out bars."""
    grid = np.linspace(0, 1, 11)
    return float(grid[int(np.argmin([loss(y, f + a * (g - f)).mean() for a in grid]))])


def boosted(x: Array, y: Array, f: Array, cut: int, stop: int, test: Array, ft: Array, cfg: Settings, seed: int) -> tuple[Array, Any, float]:  # fmt: skip
    """x[:cut] fits, x[stop:] of the past decides the size, then the whole past is refitted."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    def model(trees: int) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            max_iter=trees, learning_rate=cfg.learning_rate, max_leaf_nodes=cfg.leaves,
            min_samples_leaf=cfg.leaf_rows, l2_regularization=10.0, max_bins=32,
            early_stopping=False, random_state=seed,
        )  # fmt: skip

    trial = model(cfg.trees).fit(x[:cut], y[:cut])
    best, trees, share = loss(y[stop:], f[stop:]).mean(), 0, 0.0
    for i, g in enumerate(trial.staged_decision_function(x[stop:]), 1):
        if i % 10:
            continue
        g = np.clip(g, -9, 9)
        a = shrink(y[stop:], f[stop:], g)
        value = loss(y[stop:], f[stop:] + a * (g - f[stop:])).mean()
        if value < best:
            best, trees, share = value, i, a
    if not trees:
        return ft, None, 0.0
    final = model(trees).fit(x, y)
    return ft + share * (np.clip(final.decision_function(test), -9, 9) - ft), final, share


def bayesian(steps: Array, y: Array, f: Array, cut: int, stop: int, test: Array, ft: Array, cfg: Settings) -> Array:  # fmt: skip
    """Weights of all steps with a normal prior around zero. The base enters as an offset."""

    def fit(x: Array, t: Array, o: Array, c: float) -> Array:
        n, w = len(t), np.zeros(x.shape[1])
        for _ in range(6):
            q = 1 / (1 + np.exp(-(o + x @ w)))
            h = (x * (q * (1 - q))[:, None]).T @ x / n
            g = x.T @ (t - q) / n - c * w
            w = w + np.linalg.solve(h + c * np.eye(len(w)), g)
        return w

    best, chosen = loss(y[stop:], f[stop:]).mean(), None
    for c in cfg.penalties:
        w = fit(steps[:cut], y[:cut], f[:cut], c)
        value = loss(y[stop:], f[stop:] + steps[stop:] @ w).mean()
        if value < best:
            best, chosen = value, c
    return ft if chosen is None else ft + test @ fit(steps, y, f, chosen)


def lifts(codes: Array, y: Array, f: Array, ridge: float) -> Array:
    left, info = tally(codes, np.zeros(len(y), dtype=np.int64), y, f, 1)
    return np.clip(left[:, 0] / (info[:, 0] + ridge), -2, 2)


def spread(lift: Array, codes: Array) -> Array:
    return np.array([lift[j, codes[j]] for j in range(len(codes))], dtype=np.float64).T


def study(
    row: dict[str, Any], leaders: list[dict[str, Any]], path: Path, run: str
) -> dict[str, Any]:
    cfg = settings(path)
    _, third, base = events.settings(cfg.events)
    asset, tf, config = row["asset"], row["tf"], identity(path)
    x: Ready = events.ready(row, leaders, cfg.events, run)
    s, f, names = x.s, x.f, x.names
    source = stage2.ROOT / "stage1" / f"{asset}_{Query.model_validate(row['query']).tf}.json"
    thresholds = json.loads(source.read_text("utf-8"))["thresholds"]
    asked = dict(x.asked)
    now, reach = stage2.targets(s, base, thresholds)["now_20_scan"]
    asked["now_move"] = Event(np.where(now >= 0, now != 1, -1).astype(np.int8), reach, False)
    asked["now_side"] = Event(
        np.where((now >= 0) & (now != 1), now == 2, -1).astype(np.int8), reach, True
    )
    journal = Journal(stage2.ROOT / "journal.db")
    journal.register(
        (
            (run, asset, tf, f"stage4_{m}", "events", "model", 0, q, "models")
            for q in cfg.questions
            for m in METHODS
        ),
        config,
    )
    journal.db.close()
    first = int(np.argmax(f.year[f.block] > 0))
    changes, inputs_hmm, inputs_plain = changing(s, first, base.bins), market(s), plain(s)
    years = np.unique(f.year[f.year > 0])
    states: dict[tuple[str, int], Array] = {}
    rows, gains, notes, quality = [], [], [], []
    rng = np.random.default_rng(base.seed)
    for name in cfg.questions:
        e = asked[name]
        train = f.train(e.reach)
        odds, best = base_odds(s, f, e, train, x.design, base)
        codes = x.oriented(e, base.bins)
        known = np.flatnonzero((e.y >= 0) & ~np.isnan(odds))
        y, block, start = e.y[known].astype(float), f.block[known], odds[known]
        gain, count = np.zeros((len(METHODS), f.count)), np.zeros(f.count)
        trivial = np.zeros(f.count)
        kept: dict[str, list[Array]] = {m: [] for m in ("base", *METHODS, "y")}
        purge = 1 + int(np.ceil(e.reach / f.bars))
        for year in years:
            blocks = np.flatnonzero(f.year == year)
            whole = np.flatnonzero(block < train[blocks[0]])
            here = np.flatnonzero(f.year[block] == year)
            if len(np.unique(block[whole])) < base.least_blocks or not len(here):
                continue
            stop_bar = int(np.searchsorted(f.block, train[blocks[0]]))
            for kind, make, data in (
                ("hmm", hidden, inputs_hmm), ("clusters", grouped, inputs_plain),
            ):  # fmt: skip
                if (kind, stop_bar) not in states:
                    states[kind, stop_bar] = make(data, stop_bar, cfg, base.seed)
            past, step = thin(whole, cfg.rows)
            wide, wide_step = thin(whole, third.rows)
            ridge = base.prior / 4 * max(1.0, e.reach / step)
            wide_ridge = base.prior / 4 * max(1.0, e.reach / wide_step)
            count += np.bincount(block[here], minlength=f.count)
            old = loss(y[here], start[here])
            zero = np.zeros((1, len(s.day)), dtype=np.int8)
            found: dict[str, Array] = {}
            for kind, code in (
                ("trivial", zero), ("change", changes),
                ("hmm", states["hmm", stop_bar][None]),
                ("clusters", states["clusters", stop_bar][None]),
            ):  # fmt: skip
                lift = lifts(code[:, known[wide]], y[wide], start[wide], wide_ridge)
                found[kind] = start[here] + lift[0, code[0, known[here]]]
            chosen = select(
                codes[:, known[wide]], block[wide], y[wide], start[wide], purge, wide_ridge, third
            )
            found["simple"] = start[here].copy()
            for j, lift in chosen:
                found["simple"] += lift[codes[j, known[here]]]
            # The last part of the past, separated by the purge, decides about complexity.
            border = np.unique(block[past])
            border_block = border[int(len(border) * (1 - cfg.held))]
            cut = int(np.searchsorted(block[past], border_block - purge))
            stop = int(np.searchsorted(block[past], border_block))
            seen, test = codes[:, known[past]], codes[:, known[here]]
            enough = min(y[past][:cut].sum(), cut - y[past][:cut].sum()) >= 50 and stop < len(past)
            found["boosting"] = found["bayes"] = start[here]
            if enough:
                extra, extra_test = x.design[known[past]], x.design[known[here]]
                a = np.column_stack([seen.T, extra, start[past]]).astype(np.float32)
                b = np.column_stack([test.T, extra_test, start[here]]).astype(np.float32)
                found["boosting"], model, share = boosted(
                    a, y[past], start[past], cut, stop, b, start[here], cfg, base.seed
                )
                notes.append(
                    dict(question=name, year=int(year), share=share,
                         trees=0 if model is None else model.n_iter_)
                )  # fmt: skip
                if model is not None and run == "real" and year == years[-1]:
                    pick = rng.choice(len(b), min(4000, len(b)), replace=False)
                    whole_loss = loss(
                        y[here][pick], np.clip(model.decision_function(b[pick]), -9, 9)
                    )
                    for j in range(b.shape[1]):
                        c = b[pick].copy()
                        c[:, j] = rng.permutation(c[:, j])
                        harm = loss(y[here][pick], np.clip(model.decision_function(c), -9, 9))
                        label = (
                            "|".join(map(str, names[j])) if j < len(names)
                            else "base" if j == b.shape[1] - 1 else f"design_{j - len(names)}"
                        )  # fmt: skip
                        quality.append(
                            dict(kind="importance", question=name, model=label,
                                 value=float((harm - whole_loss).mean()))
                        )  # fmt: skip
                fair = lifts(seen[:, :cut], y[past][:cut], start[past][:cut], ridge)
                full = lifts(seen, y[past], start[past], ridge)
                # The held-out choice of the prior uses steps that did not see the held-out bars.
                best_c = bayesian(
                    np.r_[spread(fair, seen[:, :cut]), spread(fair, seen[:, cut:])],
                    y[past], start[past], cut, stop, spread(full, test), start[here], cfg,
                )  # fmt: skip
                found["bayes"] = best_c
            trivial += np.bincount(block[here], old - loss(y[here], found["trivial"]), f.count)
            for i, m in enumerate(METHODS):
                gain[i] += np.bincount(block[here], old - loss(y[here], found[m]), f.count)
                kept[m].append(found[m])
            kept["base"].append(start[here])
            kept["y"].append(y[here])
        if trivial.sum() > 0:
            gain -= trivial
        n = count.sum()
        if n:
            t = np.concatenate(kept["y"])
            for m in ("base", *METHODS):
                p = 1 / (1 + np.exp(-np.concatenate(kept[m])))
                cell = np.minimum((p * 20).astype(int), 19)
                ece = np.abs(np.bincount(cell, p - t, 20)).sum() / n
                order = p.argsort().argsort()
                ones = t.sum()
                auc = (order[t == 1].sum() - ones * (ones - 1) / 2) / max(1, ones * (n - ones))
                for kind, value in (
                    ("brier", ((p - t) ** 2).mean()),
                    ("calibration", ece),
                    ("auc", auc),
                ):
                    quality.append(dict(kind=kind, question=name, model=m, value=float(value)))
        extra_gain = gain[1:] - gain[0]
        for m, g in [*zip(METHODS, gain, strict=True),
                     *((f"{m} over simple", g) for m, g in zip(METHODS[1:], extra_gain, strict=True))]:  # fmt: skip
            rows.append(
                dict(asset=asset, tf=tf, question=name, model=m, base=best, n=int(n),
                     gain=float(g.sum() / max(1, n)))
            )  # fmt: skip
            gains.append(np.where(count > 0, g, np.nan))
    folder = FOLDER / config[:12] / run
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(quality).assign(asset=asset, tf=tf).to_parquet(
        folder / f"{asset}_{tf}.quality.parquet"
    )
    pd.DataFrame(notes).assign(asset=asset, tf=tf).to_parquet(
        folder / f"{asset}_{tf}.notes.parquet"
    )
    temporary = folder / f"{asset}_{tf}.tmp.npz"
    np.savez(temporary, gains=np.array(gains), block=np.unique(s.day // base.block_days),
             year=f.year, table=json.dumps(rows))  # fmt: skip
    os.replace(temporary, folder / f"{asset}_{tf}.npz")
    return dict(asset=asset, tf=tf, run=run, trials=len(rows))


def identity(path: Path) -> str:
    cfg = settings(path)
    return digest([cfg.model_dump(mode="json"), events.identity(cfg.events)])


def infer(path: Path, run: str, reference: str) -> pd.DataFrame:
    """Common correction. Every gain must beat both the base model and the null run."""
    _, _, base = events.settings(settings(path).events)
    folder = FOLDER / identity(path)[:12]
    table: list[dict[str, Any]] = []
    pairs = []
    for file in sorted((folder / run).glob("*.npz")):
        real, null = np.load(file), np.load(folder / reference / file.name)
        rows, twins = (json.loads(str(x["table"])) for x in (real, null))
        if [(r["question"], r["model"]) for r in rows] != [
            (r["question"], r["model"]) for r in twins
        ]:
            raise ValueError(f"Нулевой прогон не совпадает по составу: {file.stem}")
        for r, q, g, z in zip(rows, twins, real["gains"], null["gains"], strict=True):
            use = ~np.isnan(g) & ~np.isnan(z)
            if use.sum() >= base.least_test_blocks:
                pairs.append((len(table), g[use], (g - z)[use], real["block"][use]))
            table.append(r | dict(null_gain=q["gain"], blocks=int(use.sum())))
    n = len(table)
    groups = merge([(i, g, b) for i, g, _, b in pairs] + [(i + n, d, b) for i, _, d, b in pairs])
    z, p, critical = step_down(groups, 2 * n, base.draws, base.alpha, base.seed)
    out = pd.DataFrame(table).assign(
        z=np.minimum(z[:n], z[n:]), p_adjusted=np.maximum(p[:n], p[n:])
    )
    out.to_parquet(folder / f"tested-{run}.parquet")
    found = int((out.p_adjusted <= base.alpha).sum())
    print(json.dumps(dict(run=run, trials=n, critical=round(critical, 2), discoveries=found)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_models.yaml"))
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
