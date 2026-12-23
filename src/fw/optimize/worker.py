"""Subprocess for model selection. Receives only IS rows over stdin."""

from __future__ import annotations

import importlib
import io
import itertools
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fw.backtest import simulate
from fw.core import Study
from fw.verdict import measure


def grid(study: Study) -> list[dict[str, Any]]:
    keys = sorted(study.grid)
    return [
        study.params | dict(zip(keys, v, strict=True))
        for v in itertools.product(*(study.grid[k] for k in keys))
    ]


PERIODS = 4


def segments(size: int) -> list[np.ndarray]:
    return [p for p in np.array_split(np.arange(size), PERIODS) if len(p)]


def select(study: Study, train: pd.DataFrame) -> dict[str, Any]:
    if not study.oos_from:
        raise ValueError("Укажите oos_from")
    days = train.tradedate if study.data.automatic else train.end.dt.date
    if not (days < study.oos_from).all():
        raise ValueError("Запрещено передавать OOS оптимизатору")
    for plugin in study.plugins:
        importlib.import_module(plugin)
    records = []
    labels: list[str] = []
    for params in grid(study):
        np.random.seed(study.seed)
        random.seed(study.seed)
        runs = simulate(study, train, params)
        record: dict[str, Any] = dict(
            params=params, **{k: measure(r, study) for k, r in runs.items()}
        )
        # Stability of the whole search over IS. The choice itself still uses the full IS.
        equity = runs["net"].equity
        ends = [float(equity.iloc[p[-1]]) for p in segments(len(equity))]
        record["periods"] = [b - a for a, b in itertools.pairwise([float(study.cash), *ends])]
        labels = [
            f"{equity.index[p[0]]:%d.%m.%y}–{equity.index[p[-1]]:%d.%m.%y}"
            for p in segments(len(equity))
        ]
        records.append(record)
    best = max(range(len(records)), key=lambda i: records[i]["net"]["sharpe"])
    return dict(records=records, best=best, periods=labels)


def guard(event: str, args: tuple[Any, ...]) -> None:
    if event in ("socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system"):
        raise PermissionError("Отбор без сети и дочерних процессов")
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        path = Path(str(args[0])).resolve()
        if path.suffix in (".parquet", ".ipynb", ".csv") or path.name in (".env", "manifest.json"):
            raise PermissionError("Отбор не читает внешние данные")


if __name__ == "__main__":
    cfg = Study.model_validate_json(sys.stdin.buffer.readline())
    frame = pd.read_parquet(io.BytesIO(sys.stdin.buffer.read()))
    sys.addaudithook(guard)
    sys.stdout.write(json.dumps(select(cfg, frame), allow_nan=False))
