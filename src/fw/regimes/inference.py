"""One correction over every registered trial of stage 2: step-down max statistic.

The same random sign is drawn for a calendar block in all series, so dependence between
instruments, labels, markets and timeframes is kept. One-sided: only gains are discoveries.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from fw.core.config import digest
from fw.regimes.stage2 import ROOT, Settings

Array = np.ndarray
SECOND = 10**9


@dataclass(frozen=True)
class Group:
    """Trials that share the same test blocks."""

    rows: Array  # positions in the common table
    gains: Array  # trials x blocks
    blocks: Array  # calendar block numbers


def score(t: Array, n: int) -> Array:
    """Student statistic on the normal scale, comparable between short and long series."""
    return -stats.norm.ppf(np.clip(stats.t.sf(t, n - 1), 1e-300, 1 - 1e-16))


def student(g: Array) -> Array:
    n = g.shape[1]
    sd = g.std(axis=1, ddof=1)
    known = sd > 1e-5  # below it a difference is a rounding error of the loss sums
    return np.where(known, g.mean(axis=1) / np.where(known, sd, 1) * n**0.5, 0.0)


def step_down(
    groups: list[Group], size: int, draws: int, alpha: float, seed: int, chunk: int = 500
) -> tuple[Array, Array, float]:
    """Observed z, adjusted p-values and the first critical value."""
    first = min(int(g.blocks.min()) for g in groups)
    width = max(int(g.blocks.max()) for g in groups) - first + 1
    z = np.zeros(size)
    for g in groups:
        z[g.rows] = score(student(g.gains), g.gains.shape[1])
    adjusted = np.ones(size)
    active = np.ones(size, dtype=bool)
    critical = np.nan
    while True:
        rng = np.random.default_rng(seed)
        signs = (2 * rng.integers(2, size=(draws, width), dtype=np.int8) - 1).astype(np.float32)
        top = np.full(draws, -np.inf)
        for g in groups:
            keep = active[g.rows]
            if not keep.any():
                continue
            x = g.gains[keep].astype(np.float64)
            n = x.shape[1]
            x = x - x.mean(axis=1, keepdims=True)
            norm = np.sqrt((x * x).sum(axis=1, keepdims=True))
            x = np.divide(x, norm, out=np.zeros_like(x), where=norm > 0).astype(np.float32).T
            for a in range(0, draws, chunk):
                s = (signs[a : a + chunk, g.blocks - first] @ x).max(axis=1).astype(float)
                # Exact statistic of the signed sample: its sum of squares does not change.
                t = s * np.sqrt((n - 1) / np.maximum(n - s * s, 1e-9)) * 1.0
                top[a : a + chunk] = np.maximum(top[a : a + chunk], score(t, n))
        limit = float(np.quantile(top, 1 - alpha))
        critical = limit if np.isnan(critical) else critical
        ordered = np.sort(top)
        p = (draws - np.searchsorted(ordered, z[active], side="left") + 1) / (draws + 1)
        adjusted[active] = np.minimum(adjusted[active], p)
        fresh = active & (z > limit)
        if not fresh.any():
            return z, adjusted, critical
        active &= ~fresh


def collect(
    folder: Path, cfg: Settings, run: str, reference: str
) -> tuple[pd.DataFrame, list[Group]]:
    """Trials of a run. Except next-window direction each one needs two gains: over the base
    model and over the same trial of the null run. The second set follows the first one."""
    tables, groups, offset = [], [], 0
    for path in sorted((folder / run).glob("*.parquet")):
        if not (folder / reference / path.name).exists():
            raise ValueError(f"Нет нулевого прогона {reference} для {path.stem}")
        x = pd.read_parquet(path)
        real, zero = (np.load(folder / r / f"{path.stem}.npz") for r in (run, reference))
        if not np.array_equal(real["block"], zero["block"]):
            raise ValueError(f"Блоки нулевого прогона не совпадают: {path.stem}")
        gains, null = real["gains"], zero["gains"]
        plain = (x.test.eq("direction") & x.label.str.startswith("next")).to_numpy()
        test = np.flatnonzero(real["year"] > 0)
        x["null_gain"] = pd.read_parquet(folder / reference / path.name).gain.to_numpy()
        x["blocks"] = 0
        for kind, late in (("alone", False), ("direction", False), ("added", True)):
            rows = np.flatnonzero(x.test == kind)
            use = test
            if late:  # the correction starts one test year later
                use = test[(gains[rows][:, test] != 0).any(axis=0)] if len(rows) else test
            x.loc[rows, "blocks"] = len(use)
            if len(use) >= cfg.least_test_blocks:
                groups.append(Group(rows + offset, gains[np.ix_(rows, use)], real["block"][use]))
                rows = rows[~plain[rows]]
                over = gains[np.ix_(rows, use)] - null[np.ix_(rows, use)]
                groups.append(Group(rows + offset + SECOND, over, real["block"][use]))
        tables.append(x)
        offset += len(x)
    # Compact numbering: rows of the second set start right after the table.
    groups = [
        g
        if g.rows.size == 0 or g.rows[0] < SECOND
        else Group(g.rows - SECOND + offset, g.gains, g.blocks)
        for g in groups
    ]
    return pd.concat(tables, ignore_index=True), [g for g in groups if g.rows.size]


def combine(table: pd.DataFrame, z: Array, p: Array) -> pd.DataFrame:
    """A discovery must pass both comparisons, so the weaker one decides."""
    n = len(table)
    plain = (table.test.eq("direction") & table.label.str.startswith("next")).to_numpy()
    return table.assign(
        z=np.where(plain, z[:n], np.minimum(z[:n], z[n:])),
        p_adjusted=np.where(plain, p[:n], np.maximum(p[:n], p[n:])),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_stage2.yaml"))
    parser.add_argument("--run", default="real")
    parser.add_argument("--reference", default="strict1")
    args = parser.parse_args()
    cfg = Settings.model_validate(yaml.safe_load(args.config.read_text("utf-8")))
    folder = ROOT / "stage2" / digest(cfg.model_dump(mode="json"))[:12]
    table, groups = collect(folder, cfg, args.run, args.reference)
    z, p, critical = step_down(groups, 2 * len(table), cfg.draws, cfg.alpha, cfg.seed)
    table = combine(table, z, p)
    table.to_parquet(folder / f"tested-{args.run}.parquet")
    found = table[table.p_adjusted <= cfg.alpha]
    print(
        json.dumps(
            dict(
                run=args.run,
                trials=len(table),
                tested=int(sum(len(g.rows) for g in groups)),
                critical=round(critical, 2),
                discoveries=len(found),
                by=found.groupby([found.label.str.split("_").str[0], "test"])
                .size()
                .rename(str)
                .to_dict()
                .__repr__(),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
