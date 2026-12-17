"""Download date-limited RFUD fragments for codes split by ISS in 2018."""

import ssl
from pathlib import Path

import httpx
import pandas as pd

from fw.sources.moex import authorization, pages

MARKET = "/engines/futures/markets/forts/boards/RFUD/securities/"
ROOT = Path("data/group1/alias_fragments")


def download(client: httpx.Client, symbol: str, start: str, end: str) -> None:
    out = ROOT / symbol
    out.mkdir(exist_ok=True, parents=True)
    params = {"from": start, "till": end}
    daily = pages(client, "/history" + MARKET + symbol + ".json", "history", **params)
    if (
        set(daily.secid) != {symbol}
        or daily.tradedate.duplicated().any()
        or not daily.tradedate.between(start, end).all()
    ):
        raise ValueError(symbol)
    daily.to_parquet(out / "daily.parquet", index=False)
    for month in pd.period_range(start, end, freq="M"):
        path = out / f"{month}.parquet"
        if path.exists():
            continue
        lo = max(start, str(month.start_time.date()))
        hi = min(end, str(month.end_time.date()))
        bars = pages(
            client,
            MARKET + symbol + "/candles.json",
            "candles",
            **{"from": lo, "till": hi, "interval": 1, "iss.meta": "off"},
        )
        if bars.empty:
            continue
        if (
            bars.begin.duplicated().any()
            or not bars.begin.is_monotonic_increasing
            or not bars.begin.str[:10].between(lo, hi).all()
        ):
            raise ValueError(symbol)
        bars.to_parquet(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        print(symbol, month, len(bars), flush=True)


if __name__ == "__main__":
    with httpx.Client(
        headers=authorization(), verify=ssl.create_default_context(), timeout=30
    ) as client:
        download(client, "SiH8", "2016-06-20", "2017-12-29")
        download(client, "BRF8", "2016-12-01", "2017-12-29")
