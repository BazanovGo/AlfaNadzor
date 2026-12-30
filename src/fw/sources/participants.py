"""FUTOI and Super Candles of the active contracts. In-sample days only.

The archive was rewritten by the exchange in 2025-2026, so SYSTIME does not show when a row was
first published. Readers must add a fixed delay, see fw.regimes.participants.
"""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from fw.core import Query
from fw.core.config import digest
from fw.data import read

from .moex import authorization, context, request

FIRST = date(2020, 1, 3)
CANDLES = ("tradestats", "orderstats", "obstats")
LIMIT = 1000  # rows in one reply
ROOT = Path("data") / "participants"


def cached(client: httpx.Client, path: str, block: str, whole: bool, **params: Any) -> pd.DataFrame:
    """One request with all its pages. A cut reply is an error, not a short history."""
    out = ROOT / "raw" / f"{digest([path, block, params])}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    parts: list[pd.DataFrame] = []
    total = None
    while total is None or sum(map(len, parts)) < total:
        reply = request(
            client, path, **params, **({} if whole else {"start": sum(map(len, parts))}),
            **{"iss.meta": "off"},
        )  # fmt: skip
        raw = reply[block]
        part = pd.DataFrame(raw["data"], columns=[c.lower() for c in raw["columns"]])
        if whole:
            if len(part) >= LIMIT:
                raise ValueError(f"Ответ {path} обрезан: сократите период")
            total = len(part)
        else:
            total = int(reply[f"{block}.cursor"]["data"][0][1])
            if part.empty and total > sum(map(len, parts)):
                raise ValueError(f"Неполный ответ {path}")
        parts.append(part)
        if total == 0:
            break
    result = pd.concat(parts, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(f".{threading.get_ident()}.partial")
    result.to_parquet(temp, index=False)
    temp.replace(out)
    return result


def schedule(row: dict[str, Any]) -> pd.DataFrame:
    """Active contract of every in-sample day, taken from the cached quotes."""
    boundary = date.fromisoformat(row["oos_from"])
    x = read(Query.model_validate(row["query"]), before=boundary)
    x = x[x.active.astype(bool) & (x.tradedate >= FIRST)]
    days = x.groupby("tradedate").secid.agg(["first", "last"]).reset_index()
    if len(days) and days.tradedate.max() >= boundary:
        raise ValueError("Запрос выходит за границу IS")
    return days


def download(client: httpx.Client, row: dict[str, Any], workers: int) -> dict[str, Any]:
    asset = row["asset"]
    days = schedule(row)
    names = sorted(set(days["first"]) | set(days["last"]))
    if any("_" in n or len(n) != 4 for n in names):
        raise ValueError(f"Неожиданный код контракта {asset}")
    boundary = date.fromisoformat(row["oos_from"])
    tasks: list[tuple[str, str, str, bool, date, date]] = []
    for secid in names:
        used = days[(days["first"] == secid) | (days["last"] == secid)].tradedate
        for table in CANDLES:
            path = f"/datashop/algopack/fo/{table}/{secid}.json"
            tasks.append((table, path, "data", False, used.min(), used.max()))
    codes = {n[:2] for n in names}
    if len(codes) != 1:
        raise ValueError(f"Разные коды базового актива {asset}")
    path = f"/analyticalproducts/futoi/securities/{codes.pop().lower()}.json"
    day = FIRST
    while day < boundary:
        last = min(day + timedelta(days=1), boundary - timedelta(days=1))
        if days.tradedate.between(day, last).any():
            tasks.append(("futoi", path, "futoi", True, day, last))
        day += timedelta(days=2)

    def one(task: tuple[str, str, str, bool, date, date]) -> tuple[str, pd.DataFrame]:
        table, path, block, whole, a, z = task
        if z >= boundary:
            raise ValueError("Запрос выходит за границу IS")
        span = {"from": a.isoformat(), "till": z.isoformat()}
        return table, cached(client, path, block, whole, **span)

    found: dict[str, list[pd.DataFrame]] = {}
    with ThreadPoolExecutor(workers) as pool:
        for table, x in pool.map(one, tasks):
            if len(x):
                found.setdefault(table, []).append(x)
    rows = {}
    for table, parts in found.items():
        x = pd.concat(parts, ignore_index=True)
        if pd.to_datetime(x.tradedate).dt.date.max() >= boundary:
            raise ValueError("В ответ попал период OOS")
        x.to_parquet(ROOT / f"{asset}_{table}.parquet", index=False)
        rows[table] = [len(x), str(x.tradedate.min()), str(x.tradedate.max())]
    return dict(asset=asset, contracts=len(names), days=len(days), tables=rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", nargs="*")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    index = json.loads(Path("data/forts-index.json").read_text("utf-8"))
    with httpx.Client(
        headers=authorization(), timeout=60, follow_redirects=False, verify=context()
    ) as client:
        for row in index:
            if row["tf"] == "H1" and (not args.assets or row["asset"] in args.assets):
                print(json.dumps(download(client, row, args.workers)), flush=True)


if __name__ == "__main__":
    main()
