"""Diagnostic clock bars only. Never publish as validated session data."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path("data/group1")
AGG = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
    "end": "last",
}


def rebuild(marker: Path) -> int:
    folder = marker.parent
    raw = pd.concat([pd.read_parquet(f) for f in folder.glob("part*.parquet")], ignore_index=True)
    for col in ("begin", "end"):
        raw[col] = pd.to_datetime(raw[col]).dt.tz_localize("Europe/Moscow")
    raw = raw.set_index("begin", verify_integrity=True).sort_index()
    stats = json.loads(marker.read_text())
    source = raw
    for tf, n in [("M5", 5), ("M15", 15), ("H1", 60), ("H4", 240)]:
        bars = source.groupby(source.index.floor(f"{n}min")).agg(AGG)
        if bars.volume.sum() != raw.volume.sum() or len(bars) != stats[tf]:
            raise ValueError(f"{folder} {tf}")
        if n == 5:
            source = bars
        temp = folder / f"{tf}.tmp"
        bars.to_parquet(temp)
        temp.replace(folder / f"{tf}.parquet")
    return len(raw)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        print(sum(pool.map(rebuild, sorted(ROOT.glob("*/*/done.json")))))
