"""Pinned MOEX snapshot. Never extract archive paths or send credentials."""

from __future__ import annotations

import hashlib
import io
import os
import ssl
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd

from fw.core.config import Query
from fw.snapshot import FILES

TAG = "quotes-2026-12-15"
BASE = f"https://github.com/BazanovGo/AlfaNadzor/releases/download/{TAG}"
ROOT = Path("data/releases") / TAG
ASSETS = ("BR", "NG", "GOLD", "MXI", "Si", "UCNY", "TTF", "COFFEE")


def verify(path: Path, name: str) -> None:
    size, checksum = FILES[name]
    if path.stat().st_size != size:
        raise ValueError(f"{name}: неверный размер файла")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
            raise ValueError(f"{name}: SHA-256 не совпадает")


def download(name: str) -> Path:
    if name not in FILES:
        raise ValueError("Нет такого архива")
    dest = ROOT / (name + ".zip")
    if dest.exists():
        verify(dest, name)
        return dest
    ROOT.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=ROOT) as folder:
                tmp = Path(folder) / "download"
                with httpx.stream(
                    "GET",
                    f"{BASE}/{name}.zip",
                    follow_redirects=True,
                    verify=ssl.create_default_context(),
                    timeout=90,
                ) as r:
                    r.raise_for_status()
                    if r.url.scheme != "https":
                        raise ValueError("Нужен HTTPS")
                    with tmp.open("wb") as out:
                        for chunk in r.iter_bytes(256 * 1024):
                            out.write(chunk)
                            if out.tell() > FILES[name][0]:
                                raise ValueError("Превышен размер архива")
                verify(tmp, name)
                os.replace(tmp, dest)
                return dest
        except httpx.HTTPError as e:
            if attempt == 2:
                status = (
                    e.response.status_code
                    if isinstance(e, httpx.HTTPStatusError)
                    else type(e).__name__
                )
                raise ValueError(f"GitHub Releases {name}: {status}. Повторите setup") from None
            time.sleep(2**attempt)
    raise RuntimeError()


def install(mode: str) -> list[str]:
    names = ["BR_demo"]
    if mode == "none":
        return []
    if mode == "all":
        names.extend(ASSETS)
    elif mode != "demo":
        names.append(mode)
    with ThreadPoolExecutor(3) as pool:
        return [str(p) for p in pool.map(download, names)]


def materialize(q: Query) -> Path:
    import yaml

    from fw.agent import DEMO, PointStudy
    from fw.data import manifest, save

    if (
        q.source != "algopack"
        or q.automatic
        or len(q.tickers) != 1
        or not q.chains
        or q.tz != "Europe/Moscow"
    ):
        raise ValueError("Нужен один фьючерс RFUD с явной цепочкой в Europe/Moscow")
    ticker = q.tickers[0]
    route = q.routes.get(ticker)
    if not route or (route.engine, route.market, route.board) != ("futures", "forts", "RFUD"):
        raise ValueError("В архиве только futures/forts/RFUD")
    if ticker not in ASSETS or str(q.start) < "2015-01-01" or str(q.end) > "2026-12-15":
        raise ValueError("Запрос за пределами снимка MOEX")
    dest = Path("data") / q.key
    if dest.exists():
        manifest(q)
        return dest
    demo = q == PointStudy.model_validate(yaml.safe_load(DEMO)).data
    name = "BR_demo" if demo else ticker
    path = ROOT / (name + ".zip")
    if not path.is_file():
        raise ValueError(
            f"Нет архива. Выполните alfanadzor setup --quotes {name if not demo else 'demo'}"
        )
    verify(path, name)
    tf = {"1min": "M1", "5min": "M5", "15min": "M15", "1h": "H1", "4h": "H4"}.get(q.tf, q.tf)
    if tf not in {"M1", "M5", "M15", "H1", "H4"}:
        raise ValueError("Нет такого интервала в архиве")
    frames = []
    with zipfile.ZipFile(path) as z:
        for secid in set(q.chains[ticker].values()):
            base = f"group1/{ticker}/{secid}/"
            paths = (
                z.namelist()
                if demo
                else [
                    p
                    for p in z.namelist()
                    if (
                        p.startswith(base + "part") and p.endswith(".parquet")
                        if tf == "M1"
                        else p == base + tf + ".parquet"
                    )
                ]
            )
            if not paths:
                raise ValueError(f"Нет {secid} {tf} в архиве")
            parts = []
            for member in sorted(paths):
                part = pd.read_parquet(io.BytesIO(z.read(member)))
                for col in ("begin", "end"):
                    series = pd.to_datetime(part[col])
                    part[col] = (
                        series.dt.tz_localize(q.tz)
                        if series.dt.tz is None
                        else series.dt.tz_convert(q.tz)
                    )
                part = part.loc[part.end.dt.date.between(q.start, q.end)]
                if len(part):
                    parts.append(part)
            if not parts:
                raise ValueError(f"{secid}: нет свечей за указанный период")
            frames.append(pd.concat(parts).sort_values("begin").assign(ticker=ticker, secid=secid))
    return save(q, pd.concat(frames, ignore_index=True))
