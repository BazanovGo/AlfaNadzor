"""Stage 3, duplicates: which features repeat each other. Outcomes are never read here.

Similarity of two features is the larger of |Spearman| and the correlation a normal pair with
the same mutual information would have, averaged over markets and timeframes. Every group of
similar features is represented by its medoid.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import Field
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from fw.core.config import Model
from fw.regimes import indicators, stage2

Array = np.ndarray
FOLDER = stage2.ROOT / "stage3"


class Settings(Model):
    stage2: Path
    labels: tuple[str, ...]
    chunks: int = Field(ge=1)
    chunk_bars: int = Field(ge=100)
    warmup: int = Field(ge=500)
    same: float = Field(gt=0, lt=1)
    similar: float = Field(gt=0, lt=1)
    rows: int = Field(ge=1000)
    folds: int = Field(ge=3)
    steps: int = Field(ge=1, le=10)
    level: float = Field(gt=0, lt=0.5)
    version: int


def settings(path: Path) -> tuple[Settings, stage2.Settings]:
    cfg = Settings.model_validate(yaml.safe_load(path.read_text("utf-8")))
    return cfg, stage2.Settings.model_validate(yaml.safe_load(cfg.stage2.read_text("utf-8")))


def part(b: indicators.Bars, a: int, z: int) -> indicators.Bars:
    return indicators.Bars(
        b.open[a:z], b.high[a:z], b.low[a:z], b.close[a:z], b.volume[a:z], b.day[a:z]
    )


def sample(b: indicators.Bars, cfg: Settings, base: stage2.Settings) -> Array:
    """All features on evenly spaced pieces of the series: features x bars."""
    n = len(b.close)
    if n <= cfg.warmup + cfg.chunks * cfg.chunk_bars:
        pieces = [(0, n, min(500, n // 4))]
    else:
        size = cfg.warmup + cfg.chunk_bars
        starts = np.linspace(0, n - size, cfg.chunks).astype(int)
        pieces = [(int(a), int(a) + size, cfg.warmup) for a in starts]
    out = []
    for a, z, skip in pieces:
        piece = part(b, a, z)
        out.append(
            np.array(
                [
                    x[skip:].astype(np.float32)
                    for name in indicators.INSTRUMENTS
                    for p in (base.periods[:1] if name in indicators.SINGLE else base.periods)
                    for _, _, x in indicators.features(piece, name, p, base.window)
                ]
            )
        )
    return np.concatenate(out, axis=1)


def spearman(x: Array) -> Array:
    """|rank correlation|. Unknown values take the middle rank."""
    r = np.empty_like(x, dtype=np.float32)
    for i, row in enumerate(x):
        known = np.isfinite(row)
        r[i] = 0
        if known.sum() > 100:
            ranks = stats.rankdata(row[known])
            r[i, known] = ranks - ranks.mean()
    norm = np.sqrt((r * r).sum(axis=1, keepdims=True))
    r = np.divide(r, norm, out=np.zeros_like(r), where=norm > 0)
    return np.abs(r @ r.T)


def informational(x: Array, bins: int = 10, chunk: int = 200) -> Array:
    """Mutual information of binned features as the correlation of a normal pair."""
    m, n = x.shape
    hot = np.zeros((m, bins + 1, n), dtype=np.float32)
    for i, row in enumerate(x):
        known = row[np.isfinite(row)]
        cuts: Array = (
            np.unique(np.quantile(known, np.arange(1, bins) / bins)) if len(known) else known
        )
        np.put_along_axis(hot[i], stage2.encode(row, cuts, bins)[None], 1, axis=0)
    share = hot.mean(axis=2)
    flat = hot.reshape(m * (bins + 1), n)
    used = (share > 0).sum(axis=1)
    out = np.zeros((m, m), dtype=np.float32)
    for a in range(0, m, chunk):
        z = min(a + chunk, m)
        joint = (flat[a * (bins + 1) : z * (bins + 1)] @ flat.T) / n
        joint = joint.reshape(z - a, bins + 1, m, bins + 1)
        expected = share[a:z, :, None, None] * share[None, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            info = np.where(joint > 0, joint * np.log(joint / expected), 0).sum(axis=(1, 3))
        noise = (used[a:z, None] - 1) * (used[None] - 1) / (2 * n)
        out[a:z] = np.sqrt(1 - np.exp(-2 * np.clip(info - noise, 0, None)))
    return out


def groups(similarity: Array, limit: float) -> Array:
    d = 1 - np.clip((similarity + similarity.T) / 2, 0, 1)
    np.fill_diagonal(d, 0)
    return fcluster(linkage(squareform(d, checks=False), "average"), 1 - limit, "distance")


def medoids(similarity: Array, group: Array) -> list[int]:
    out = []
    for g in np.unique(group):
        rows = np.flatnonzero(group == g)
        out.append(int(rows[similarity[np.ix_(rows, rows)].mean(axis=1).argmax()]))
    return out


def _one(row: dict[str, Any], cfg: Settings, base: stage2.Settings) -> Array:
    return sample(stage2.load(row).bars, cfg, base)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_stage3.yaml"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    cfg, base = settings(args.config)
    index = json.loads(Path("data/forts-index.json").read_text("utf-8"))
    # The short UCNY series is described later but does not define the groups.
    rows = [r for r in index if r["tf"] in base.timeframes and r["asset"] != "UCNY"]
    names = list(stage2.plan(stage2.load(next(r for r in rows if r["tf"] == "D1")), base))
    with ProcessPoolExecutor(args.workers) as ex:
        found = list(ex.map(_one, rows, [cfg] * len(rows), [base] * len(rows)))
    if any(len(x) != len(names) for x in found):
        raise ValueError("Число признаков различается между рядами")
    rank = np.mean([spearman(x) for x in found], axis=0)
    first = groups(rank, cfg.same)
    kept = medoids(rank, first)
    small = rank[np.ix_(kept, kept)]
    info = np.mean([informational(x[kept]) for x in found], axis=0)
    both = np.maximum(small, info)
    second = groups(both, cfg.similar)
    chosen = [kept[i] for i in medoids(both, second)]
    parent = {int(f): int(second[i]) for i, f in enumerate(np.unique(first))}
    member = np.array([parent[int(f)] for f in first])
    FOLDER.mkdir(parents=True, exist_ok=True)
    pool = [
        dict(
            feature=list(names[i]),
            size=int((member == member[i]).sum()),
            members=[list(names[j]) for j in np.flatnonzero(member == member[i])],
        )
        for i in sorted(chosen)
    ]
    (FOLDER / "pool.json").write_text(json.dumps(pool, ensure_ascii=False), "utf-8")
    np.savez_compressed(FOLDER / "similarity.npz", both=both, rank=small, info=info, kept=kept)
    print(json.dumps(dict(features=len(names), near_copies=len(kept), groups=len(pool))))


if __name__ == "__main__":
    main()
