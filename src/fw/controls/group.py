"""Statistical checks on dated contracts. Never join prices across expiries."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fw.controls import _leak
from fw.core.statistics import adjusted, significant
from fw.data.forts import Profile
from fw.strategies import LookAhead, checked


def audit(root: Path, profile: Profile) -> list[dict[str, Any]]:
    count = len(profile.assets) * len(profile.timeframes)
    output = []
    for symbol in profile.assets:
        paths = sorted((root / symbol).glob("*/done.json"))
        for tf in profile.timeframes:
            parts = []
            for path in paths:
                frame = pd.read_parquet(path.parent / f"{tf}.parquet", columns=["close"])
                if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
                    raise ValueError(f"Incorrect timestamps {path.parent.name}")
                parts.append(frame.close)
            if not parts:
                raise ValueError(f"Missing contracts for {symbol}")
            dates = sorted({day for part in parts for day in part.index.normalize().unique()})
            split = pd.Timestamp(profile.oos_from, tz=profile.tz)
            if dates[0] >= split or (
                profile.short_history_days and len(dates) < profile.short_history_days
            ):
                split = dates[int(len(dates) * profile.short_is_fraction)]
            train = [part.loc[part.index < split] for part in parts]
            changes = np.concatenate(
                [part.pct_change(fill_method=None).iloc[1:].to_numpy() for part in train]
            )
            if not np.isfinite(changes).all() or len(changes) < 128:
                raise ValueError(f"Insufficient valid observations for {symbol}/{tf}")
            noise = np.random.default_rng(profile.seed).permutation(changes)
            null = adjusted(np.sign(noise[:-1]) * noise[1:], count, 0.0, 1999, profile.seed)
            effect = adjusted(np.abs(changes), count, 0.0, 1999, profile.seed)
            caught = False
            sample = next(part for part in train if part.nunique() > 1)
            move = int(np.flatnonzero(sample.diff().fillna(0).to_numpy())[0])
            try:
                checked(_leak, {symbol: sample.iloc[move - 1 : move + 1].to_frame()}, {})
            except LookAhead:
                caught = True
            output.append(
                dict(
                    asset=symbol,
                    tf=tf,
                    split=str(split.date()),
                    observations=len(changes),
                    contracts=sum(len(x) > 1 for x in train),
                    trials=count,
                    seed=profile.seed,
                    null=null,
                    effect=effect,
                    lookahead=caught,
                    passed=bool(
                        caught
                        and significant(effect, 0.05, 0.95)
                        and not significant(null, 0.05, 0.95)
                    ),
                )
            )
    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    results = audit(args.root, Profile.load(args.profile))
    (args.root / "group-statistics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(len(results), sum(r["passed"] for r in results))
    raise SystemExit(int(not all(r["passed"] for r in results)))
