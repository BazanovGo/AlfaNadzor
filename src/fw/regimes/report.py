"""Final report of the regime research: one local HTML page and a catalogue.

It only reads saved results of the stages and never starts a trial. The page is local: it holds
indexed prices and statistics, no quotes, and is not committed.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import Field
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform

from fw.core.config import Model, digest
from fw.regimes import exit_grid, indicators, oos, regime_model, stage2
from fw.regimes.journal import Journal

Array = np.ndarray
QUESTIONS = {
    "now": ("now", ("added", "alone", "direction")),
    "size_1": ("next_1_", ("added",)),
    "size_2_5": ("next_2_|next_3_|next_5_", ("added",)),
    "size_10": ("next_10_|next_20_|next_50_|next_100_", ("added",)),
    "side_1": ("next_1_", ("direction",)),
    "side_2_5": ("next_2_|next_3_|next_5_", ("direction",)),
    "side_10": ("next_10_|next_20_|next_50_|next_100_", ("direction",)),
}


class Settings(Model):
    model: Path
    economy: Path
    exit_grid: Path
    oos: Path
    inputs: Path
    output: Path
    splits: int = Field(ge=4, le=16)
    draws: int = Field(ge=500)
    seed: int


def overfitting(x: Array, splits: int) -> float:
    """Probability of backtest overfitting: the best variant of one half is below the median
    of the other half. x is variants x days, halves are all combinations of equal pieces."""
    pieces = np.array_split(np.arange(x.shape[1]), splits)
    below = []
    for chosen in combinations(range(splits), splits // 2):
        inside = np.concatenate([pieces[i] for i in chosen])
        outside = np.concatenate([pieces[i] for i in range(splits) if i not in chosen])
        best = int(exit_grid.sharpe(x[:, inside]).argmax())
        late = exit_grid.sharpe(x[:, outside])
        below.append((late < late[best]).mean() < 0.5)
    return float(np.mean(below))


def evidence(folder: Path, table: pd.DataFrame, cfg: Settings) -> dict[tuple, dict[str, Any]]:
    """Interval and share of positive years for chosen rows of the stage 2 table."""
    rng = np.random.default_rng(cfg.seed)
    out = {}
    for (asset, tf), rows in table.groupby(["asset", "tf"]):
        with np.load(folder / "real" / f"{asset}_{tf}.npz") as file:
            gains, year = file["gains"][rows.place.to_numpy()].astype(float), file["year"]
        for g, r in zip(gains, rows.itertuples(), strict=True):
            use = (year > 0) & (g != 0)
            if use.sum() < 12:
                continue
            boot = g[use][rng.integers(0, use.sum(), (cfg.draws, use.sum()))].mean(axis=1)
            unit = 1e3 * use.sum() / r.n
            years = [g[use & (year == y)].sum() for y in np.unique(year[use])]
            out[(r.instrument, r.question)] = dict(
                low=round(float(np.quantile(boot, 0.025)) * unit, 2),
                high=round(float(np.quantile(boot, 0.975)) * unit, 2),
                years=f"{sum(v > 0 for v in years)}/{len(years)}",
            )
    return out


def instruments(cfg: Settings) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    """Catalogue rows and the heat map: the best variant per instrument, series and question."""
    model, base = regime_model.settings(cfg.model)
    folder = stage2.ROOT / "stage2" / digest(base.model_dump(mode="json"))[:12]
    columns = ["instrument", "output", "derivative", "period", "label", "test", "asset", "tf",
               "n", "gain", "null_gain", "z", "p_adjusted"]  # fmt: skip
    d = pd.read_parquet(folder / "tested-real.parquet", columns=columns)
    d["place"] = d.groupby(["asset", "tf"]).cumcount()
    series = [[a, t] for t in base.timeframes for a in (*model.assets, "UCNY")]
    where = {(a, t): i for i, (a, t) in enumerate(series)}
    names = list(indicators.INSTRUMENTS)
    heat: dict[str, Any] = {}
    catalogue: dict[str, dict[str, Any]] = {
        n: dict(name=n, group=indicators.INSTRUMENTS[n][0], questions={}) for n in names
    }
    chosen = []
    for q, (pattern, tests) in QUESTIONS.items():
        x = d[d.label.str.match(pattern) & d.test.isin(tests)].assign(question=q)
        x["found"] = x.p_adjusted <= base.alpha
        top = x.sort_values("z").groupby(["instrument", "asset", "tf"]).tail(1)
        count = x.groupby(["instrument", "asset", "tf"]).found.sum()
        z = np.full((len(names), len(series)), np.nan)
        hits = np.zeros_like(z, dtype=int)
        for r in top.itertuples():
            i, j = names.index(r.instrument), where[r.asset, r.tf]
            z[i, j], hits[i, j] = r.z, count[r.instrument, r.asset, r.tf]
        heat[q] = dict(
            z=[[None if np.isnan(v) else round(float(v), 1) for v in row] for row in z],
            hits=hits.tolist(),
        )
        # The leading row of an instrument is the strongest corrected one, else simply the largest.
        lead = x.sort_values(["found", "z"]).groupby("instrument").tail(1)
        chosen.append(lead)
        for r in lead.itertuples():
            own = x[(x.instrument == r.instrument) & x.found]
            catalogue[r.instrument]["questions"][q] = dict(
                found=len(own), markets=int(own[own.asset != "UCNY"].asset.nunique()),
                frames=sorted(own.tf.unique().tolist()), asset=r.asset, tf=r.tf, label=r.label,
                period=int(r.period), output=r.output, derivative=r.derivative, n=int(r.n),
                gain=round(1e3 * r.gain, 2), null=round(1e3 * r.null_gain, 2), z=round(r.z, 1),
            )  # fmt: skip
        for r in lead.itertuples():
            by_frame = x[(x.instrument == r.instrument) & x.found & (x.asset != "UCNY")]
            catalogue[r.instrument]["questions"][q]["by_frame"] = (
                by_frame.groupby("tf").asset.nunique().to_dict()
            )
    extra = evidence(folder, pd.concat(chosen), cfg)
    for (name, q), v in extra.items():
        catalogue[name]["questions"][q] |= v
    return list(catalogue.values()), dict(names=names, series=series, questions=heat), len(d)


def tree(cfg: Settings) -> dict[str, Any]:
    """Dendrogram of instruments. Two are close when each feature of one has a twin in the other."""
    _, base = regime_model.settings(cfg.model)
    folder = stage2.ROOT / "stage3"
    index = json.loads(Path("data/forts-index.json").read_text("utf-8"))
    row = next(r for r in index if r["tf"] == "D1" and r["asset"] == "BR")
    features = list(stage2.plan(stage2.load(row), base))
    with np.load(folder / "similarity.npz") as file:
        owner = np.array([features[i][0] for i in file["kept"]])
        both = file["both"]
    names = sorted(set(owner))
    near = np.eye(len(names))
    for i, a in enumerate(names):
        for j, b in enumerate(names[:i]):
            part = both[np.ix_(owner == a, owner == b)]
            near[i, j] = near[j, i] = (part.max(axis=1).mean() + part.max(axis=0).mean()) / 2
    distance = np.clip(1 - near, 0, 1)
    np.fill_diagonal(distance, 0)

    def walk(node: Any) -> dict[str, Any]:
        if node.is_leaf():
            return dict(name=names[node.id])
        return dict(d=round(float(node.dist), 3), kids=[walk(node.left), walk(node.right)])

    pool = json.loads((folder / "pool.json").read_text("utf-8"))
    # An instrument has a group of its own when no other instrument is in it.
    members = [{m[0] for m in p["members"]} for p in pool]
    own = {next(iter(m)) for m in members if len(m) == 1}
    return dict(root=walk(to_tree(linkage(squareform(distance, checks=False), "average"))),
                groups=len(pool), features=len(features),
                own=sorted(own))  # fmt: skip


def periods(cfg: Settings) -> list[dict[str, Any]]:
    d = pd.concat([pd.read_parquet(f) for f in sorted(cfg.inputs.glob("grid_*.parquet"))])
    out = []
    for (name, asset, tf, label, run), g in d.groupby(["name", "asset", "tf", "label", "run"]):
        g = g.sort_values("p")
        out.append(dict(name=name, asset=asset, tf=tf, label=label, run=run,
                        p=g.p.astype(int).tolist(),
                        v=[None if np.isnan(v) else round(float(v), 4) for v in g.v]))  # fmt: skip
    return out


def strategy(cfg: Settings) -> dict[str, Any]:
    grid = exit_grid.Settings.model_validate(yaml.safe_load(cfg.exit_grid.read_text("utf-8")))
    base = exit_grid.economy.settings(grid.economy)
    config = digest([grid.model_dump(mode="json"), base.model_dump(mode="json")])
    folder = stage2.ROOT / "stage5" / f"grid-{config[:12]}"
    real, days = exit_grid.portfolio(folder, base.assets, "real")
    plain, _ = exit_grid.portfolio(folder, base.assets, "plain")
    frozen = oos.Settings.model_validate(yaml.safe_load(cfg.oos.read_text("utf-8")))
    windows = list(dict.fromkeys(w for w, _, _ in grid.variants))
    main = grid.variants.index((base.window, base.smoothing, base.fading_bars))
    month = (days.astype("datetime64[D]")).astype("datetime64[M]")

    def monthly(x: Array, m: Array) -> list[float]:
        return pd.Series(x).groupby(m).sum().cumsum().round(4).tolist()

    out = dict(
        grid=pd.read_parquet(folder / "grid.parquet").round(3).to_dict("records"),
        overfitting=overfitting(real, cfg.splits),
        inside=dict(
            days=[str(m) for m in np.unique(month)], rule=monthly(real[main], month),
            breakout=monthly(plain[windows.index(base.window)], month),
        ),
    )  # fmt: skip
    years = days.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    out["years"] = {
        str(y): [round(float(x[years == y].sum()), 4) for x in
                 (real[main], plain[windows.index(base.window)])]
        for y in np.unique(years)
    }  # fmt: skip
    stage6 = stage2.ROOT / "stage6"
    out["oos"] = json.loads((stage6 / "result.json").read_text("utf-8"))
    with np.load(stage6 / "daily.npz") as f:
        out["curve"] = dict(
            days=[str(d) for d in f["days"].astype("datetime64[D]")],
            **{r: np.round(np.cumsum(f[f"{r}|both"]), 4).tolist()
               for r in (oos.RULE, oos.PLAIN, oos.TIMED)},
        )  # fmt: skip
    out["cost_window"] = frozen.hold_bars
    rules = max((stage2.ROOT / "stage5").glob("*/tested.parquet"), key=lambda p: p.stat().st_mtime)
    t = pd.read_parquet(rules)
    out["rules"] = t[["asset", "tf", "rule", "side", "trades", "sharpe", "drawdown", "trade_bps",
                      "p_adjusted"]].round(4).to_dict("records")  # fmt: skip
    return out


def build(path: Path) -> Path:
    cfg = Settings.model_validate(yaml.safe_load(path.read_text("utf-8")))
    model, base = regime_model.settings(cfg.model)
    config = digest([model.model_dump(mode="json"), base.model_dump(mode="json")])
    folder = regime_model.FOLDER / config[:12]
    regimes = {}
    for run in ("real", "strict1"):
        for a in model.assets:
            for t in model.timeframes:
                text = (folder / run / f"{a}_{t}.json").read_text("utf-8")
                regimes[f"{run}|{a}|{t}"] = json.loads(text)
    catalogue, heat, trials = instruments(cfg)
    journal = Journal(stage2.ROOT / "journal.db")
    data = dict(
        assets=model.assets, frames=model.timeframes, margin=model.margin,
        instruments=model.instruments, regimes=regimes, catalogue=catalogue, heat=heat,
        tree=tree(cfg), periods=periods(cfg), strategy=strategy(cfg),
        trials=trials, journal=journal.count(),
        notes=json.loads((cfg.inputs / "notes.json").read_text("utf-8")),
    )  # fmt: skip
    journal.db.close()
    # A closing tag inside the data would end the script element.
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = Path(__file__).with_name("dashboard.html").read_text("utf-8")
    cfg.output.mkdir(parents=True, exist_ok=True)
    (cfg.output / "data.json").write_text(text, "utf-8")
    target = cfg.output / "dashboard.html"
    target.write_text(page.replace("/*DATA*/null", text.replace("</", "<\\/")), "utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_report.yaml"))
    print(build(parser.parse_args().config))


if __name__ == "__main__":
    main()
