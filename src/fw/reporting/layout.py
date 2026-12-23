"""One folder per strategy. Public pages in notebooks/, private candles in data/explore/."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path("notebooks")
EXPLORE = Path("data/explore")
FOLDERS = {"ma_cross": "SMA"}


def strategy_folder(strategy: str) -> str:
    name = FOLDERS.get(strategy, re.sub(r"[^\w-]+", "_", strategy).strip("_").upper())
    if not name:
        raise ValueError("Имя стратегии не подходит для папки")
    return name


def locate(report: str) -> Path:
    """Local result folder by id. SMA/01_name, or a bare name when it is unambiguous."""
    parts = report.split("/")
    if len(parts) > 2 or any(p != Path(p).name or p in ("", ".", "..") for p in parts):
        raise ValueError("Нужно имя отчёта")
    if len(parts) == 2 or (ROOT / report).is_dir():
        return ROOT / report
    found = [p / report for p in ROOT.glob("*") if (p / report).is_dir()]
    if len(found) != 1:
        raise ValueError("Укажите отчёт вместе с папкой стратегии, например SMA/01_name")
    return found[0]


def next_stem(folder: Path, name: str) -> str:
    # Local results reserve a number too, even if the public notebook was removed.
    used = [
        int(m[1]) for p in folder.glob("[0-9]*_*") if (m := re.match(r"(\d+)_", p.name)) is not None
    ]
    return f"{max(used, default=0) + 1:02d}_{name}"
