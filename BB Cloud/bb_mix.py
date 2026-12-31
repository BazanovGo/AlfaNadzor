"""То же замороженное правило на фьючерсе MIX рядом с MXI. Настройки — configs/bb_mix.yaml.

python "BB Cloud/bb_mix.py" --fetch — скачать минуты MIX с открытого сервера ISS, около 6 минут.
python "BB Cloud/bb_mix.py" — расчёт и журналы, после bb_oos.py.

Если система не знает сертификат биржи, путь к нему задаёт MOEX_CA_FILE.
"""

import argparse
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from multiprocessing import Pool
from typing import Any

import bb_data as D
import bb_oos as O
import httpx
import numpy as np
import pandas as pd
import yaml
from bb_grid import RNG
from bb_trade import STEP, sharpe
from bb_trade_plots import ru
from psar_research import CONFIG

from fw.sources.moex import context

R = "результат, R"
MIX = yaml.safe_load((D.HERE.parent / "configs/bb_mix.yaml").read_text(encoding="utf-8"))
# Общий список контрактов не трогаем: от него зависят прошлые расчёты.
CONFIG["chains"]["MIX"], STEP["MIX"] = MIX["chain"], MIX["step"]
ISS = "https://iss.moex.com/iss/engines/futures/markets/forts/securities"


def candles(client: httpx.Client, secid: str, first: str, last: str) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    while True:
        query = {"from": first, "till": last, "interval": 1, "start": sum(map(len, parts))}
        for wait in (1, 2, 4, 8, 0):
            try:
                reply = client.get(f"{ISS}/{secid}/candles.json", params=query)
                reply.raise_for_status()
                break
            except httpx.HTTPError:
                if not wait:
                    raise
                time.sleep(wait)
        block = reply.json()["candles"]
        if not block["data"]:
            return pd.concat(parts, ignore_index=True)
        parts.append(pd.DataFrame(block["data"], columns=block["columns"]))


def fetch() -> None:
    """Минуты каждого контракта с запасом вокруг дней смены."""
    chain, pad = sorted(MIX["chain"].items()), pd.Timedelta(days=MIX["overlap_days"])
    ends = [day for day, _ in chain[1:]] + [MIX["end"]]
    with (
        httpx.Client(timeout=40, verify=context()) as client,
        ThreadPoolExecutor(8) as run,
        zipfile.ZipFile(D.RAW / "MIX.zip", "w") as archive,
    ):

        def load(item: tuple[tuple[str, str], str]) -> tuple[str, pd.DataFrame]:
            (day, secid), end = item
            last = min(pd.Timestamp(end) + pad, pd.Timestamp(MIX["end"]))
            first = pd.Timestamp(day) - pad
            return secid, candles(client, secid, f"{first:%Y-%m-%d}", f"{last:%Y-%m-%d}")

        for secid, x in run.map(load, zip(chain, ends, strict=True)):
            memory = io.BytesIO()
            x.to_parquet(memory, index=False)
            archive.writestr(f"group1/MIX/{secid}/part0.parquet", memory.getvalue())
            print(secid, len(x), flush=True)


def publish(books: dict) -> None:
    out = D.HERE.parent / "notebooks/BB_MIX/trades"
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Все сделки BB Cloud на MIX, 2015–2026",
        "",
        "Пробой SMA(100) ± 2, выход через 10 баров или по стопу 2 ATR. Издержки — шаг цены",
        "(25 пунктов) на сторону, комиссии нет. 1 R — три ATR(14) при входе.",
        "",
        "| Файл | Сделок | По стопу | Сумма R |",
        "|---|---|---|---|",
    ]
    for frame in ("H1", "H4"):
        for late, period in ((False, "2015-2023"), (True, "2024-2026")):
            d = books["MIX", frame, late].drop(columns="asset").reset_index(drop=True)
            d.index = pd.RangeIndex(1, len(d) + 1, name="№")
            for c in ("вход", "выход"):
                d[c] = d[c].dt.strftime("%Y-%m-%d %H:%M")
            file, hits = f"{frame}_{period}.csv", (d["по стопу"] == "да").sum()
            d.round(4).to_csv(out / file)
            lines.append(
                f"| [{frame}, {period}]({file}) | {len(d)} | {hits} | {ru(d[R].sum(), 1)} |"
            )
    lines += ["", "[← К исследованию](../../../BB%20Cloud/README.md#mix-вместо-mxi)", ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


def one(data: pd.DataFrame, asset: str, frame: str, cfg: dict) -> tuple[list[dict], dict]:
    start = pd.Timestamp(cfg["oos_from"], tz=O.ZONE)
    e = O.Exam(frame, {asset: data}, cfg, start)
    stop, rows, books = cfg["rule"]["stop_atr"], [], {}
    for late in (False, True):
        x, trades = e.run(stop, late=late)
        x = x[x.index >= data.index[0].tz_localize(None).normalize()]
        d = e.journal(trades, stop, late)
        double = e.run(stop, cost=2, late=late)[0]
        real = sharpe(x.to_numpy())
        shifts = np.random.default_rng(RNG).uniform(0.05, 0.95, cfg["random_shifts"])
        luck = [sharpe(e.run(stop, late=late, part=p)[0].to_numpy()) for p in shifts]
        rows.append(
            {"актив": asset, "ТФ": frame, "новые": late}
            | O.describe(x, d[R].to_numpy(), cfg["bootstrap"])
            | {
                "сумма, R": d[R].sum(),
                "средняя, % цены": d["результат, % цены"].mean(),
                "Шарп, издержки вдвое": sharpe(double.to_numpy()),
                "случайный вход, p": (1 + (np.array(luck) >= real).sum()) / (len(luck) + 1),
            }
        )
        books[asset, frame, late] = d
    return rows, books


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--fetch", action="store_true")
    if args.parse_args().fetch:
        return fetch()
    cfg: dict[str, Any] = yaml.safe_load(O.CONFIG.read_text(encoding="utf-8"))
    end = pd.Timestamp(cfg["oos_to"], tz=O.ZONE) + pd.Timedelta(days=1)
    with Pool(2) as pool:
        mix, mxi = pool.map(partial(D.make, end=end), ["MIX", "MXI"])
    jobs = [(b[f], a, f, cfg) for a, b in (("MIX", mix), ("MXI", mxi)) for f in cfg["frames"]]
    with Pool(4) as pool:
        done = pool.starmap(one, jobs)
    table = pd.DataFrame([row for rows, _ in done for row in rows])
    books = {k: v for _, part in done for k, v in part.items()}
    bars = {f: mix[f] for f in cfg["frames"]}
    pd.to_pickle({"table": table, "books": books, "bars": bars}, D.OUT / "mix.pkl")
    publish(books)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
