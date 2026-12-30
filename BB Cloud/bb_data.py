"""Бары M5–H4 с торговым объёмом из архивов минутных котировок. Только до 2024 года.

python "BB Cloud/bb_data.py" — пишет data/bb_cloud/bars_*.pkl.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "PSAR"))

from psar_research import link, minutes  # noqa: E402

RAW = HERE.parent / "data/releases/quotes-2026-12-15"
OUT = HERE.parent / "data/bb_cloud"
FRAMES = {"M5": "5min", "M15": "15min", "H1": "1h", "H4": "4h"}
# У остальных инструментов архива (UCNY, TTF, COFFEE) до 2024 года истории почти нет.
ASSETS = ["BR", "NG", "GOLD", "Si", "MXI"]
CUT = pd.Timestamp("2024-01-01", tz="Europe/Moscow")


def make(asset: str, end: pd.Timestamp = CUT) -> dict[str, pd.DataFrame]:
    raw = minutes(RAW, asset)
    out = {}
    for name, frame in FRAMES.items():
        b = link(raw, asset, frame)
        size = raw.groupby(["secid", raw.begin.dt.floor(frame)]).volume.sum()
        key = pd.MultiIndex.from_arrays([b.secid, b.index])
        b["volume"] = size.reindex(key).to_numpy(float)
        # Отложенный период отрезан сразу. Поправка склейки копится от прошлого к будущему,
        # поэтому на барах до границы она от данных после границы не зависит.
        out[name] = b[b.index < end]
    return out


def bars(frame: str) -> dict[str, pd.DataFrame]:
    x: dict[str, pd.DataFrame] = pd.read_pickle(OUT / f"bars_{frame}.pkl")
    return x


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as run:
        made = dict(zip(ASSETS, run.map(make, ASSETS), strict=True))
    for name in FRAMES:
        pd.to_pickle({a: made[a][name] for a in ASSETS}, OUT / f"bars_{name}.pkl")
        x = made["BR"][name]
        print(name, {a: len(made[a][name]) for a in ASSETS}, str(x.index[-1]), flush=True)
        for a in ASSETS:
            v = made[a][name].volume
            print("  ", a, "баров без объёма:", int((~(v > 0)).sum()), "медиана:", np.median(v))


if __name__ == "__main__":
    main()
