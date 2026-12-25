"""Stage 3, ablation: what a fixed set loses without each of its instruments.

The sets were read off the selections over the whole IS, so gains here describe, not prove.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fw.core import Query
from fw.core.config import digest
from fw.regimes import stage2
from fw.regimes.duplicates import FOLDER, settings
from fw.regimes.inference import score, student
from fw.regimes.journal import Journal
from fw.regimes.stage3 import LEADERS, fit, inputs, loss, split, thin


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_stage3.yaml"))
    parser.add_argument("--sets", type=Path, default=Path("configs/regimes_ablation.yaml"))
    parser.add_argument("--series", required=True, help="Например, NG:H1")
    parser.add_argument("--run", default="real")
    args = parser.parse_args()
    cfg, base = settings(args.config)
    sets = yaml.safe_load(args.sets.read_text("utf-8"))
    config = digest([cfg.model_dump(mode="json"), base.model_dump(mode="json"), sets])
    asset, tf = args.series.split(":")
    index = json.loads(Path("data/forts-index.json").read_text("utf-8"))
    row = next(r for r in index if (r["asset"], r["tf"]) == (asset, tf))
    s = stage2.load(row)
    source = stage2.ROOT / "stage1" / f"{asset}_{Query.model_validate(row['query']).tf}.json"
    thresholds = json.loads(source.read_text("utf-8"))["thresholds"]
    if args.run != "real":
        seed = [base.seed, int(digest([asset, tf, args.run])[:8], 16)]
        s = stage2.shuffled(s, 1, np.random.default_rng(seed))
    trials = []
    for name, group in sets.items():
        features = [tuple(x) for x in group["features"]]
        variants = {"all": features}
        variants |= {f"without {x[0]}": [y for y in features if y != x] for x in features}
        variants |= {f"only {x[0]}": [x] for x in features}
        trials += [
            (name, group["part"], y, v, x) for y in group["labels"] for v, x in variants.items()
        ]
    journal = Journal(stage2.ROOT / "journal.db")
    journal.register(
        (
            (args.run, asset, tf, f"ablation_{n}", part, v, 0, label, part)
            for n, part, label, v, _ in trials
        ),
        config,
    )
    journal.db.close()
    f = stage2.folds(s.day, base)
    wanted = {label for _, _, label, _, _ in trials}
    found = {k: v for k, v in stage2.targets(s, base, thresholds).items() if k in wanted}
    goals, _ = stage2.prepare(s, f, base, found)
    pool = {
        (n, p, o, d) for g in sets.values() for n, o, d, p in g["features"] if n != "own_return"
    }
    others = {
        r["asset"]: stage2.load(r)
        for r in index
        if r["tf"] == tf and r["asset"] in LEADERS and r["asset"] != asset
    }
    first = int(np.argmax(f.year[f.block] > 0))
    x = inputs(s, tf, others, sorted(pool), base, first)
    place = {name: i for i, name in enumerate(x.names)}
    out = []
    for name, part, label, variant, features in trials:
        if label not in goals:
            continue
        t = goals[label]
        reach = found[label][1]
        d = split(t, f.block)[part]
        codes = x.codes[[place[k] for k in features]]
        gain, seen = np.zeros(f.count), 0
        for year in np.unique(f.year[f.year > 0]):
            blocks = np.flatnonzero(f.year == year)
            past = np.flatnonzero(d.block < t.train[blocks[0]])
            here = np.flatnonzero(f.year[d.block] == year)
            if len(np.unique(d.block[past])) < base.least_blocks or not len(here):
                continue
            past, step = thin(past, cfg.rows)
            ridge = base.prior / 4 * max(1.0, reach / step)
            now = d.f[here].copy()
            for j, lift in fit(codes[:, d.rows[past]], d.y[past], d.f[past], ridge):
                now += lift[codes[j, d.rows[here]]]
            change = loss(d.y[here], d.f[here]) - loss(d.y[here], now)
            gain += np.bincount(d.block[here], change, f.count)
            seen += len(here)
        use = gain[gain != 0]
        z = float(score(student(use[None]), len(use))[0]) if len(use) > 2 else 0.0
        out.append(
            dict(asset=asset, tf=tf, run=args.run, set=name, label=label, variant=variant,
                 gain=gain.sum() / max(1, seen), z=z)
        )  # fmt: skip
    folder = FOLDER / "ablation" / config[:12]
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_parquet(folder / f"{asset}_{tf}_{args.run}.parquet")
    print(args.series, args.run, len(out), flush=True)


if __name__ == "__main__":
    main()
