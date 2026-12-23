"""Frozen, content-checked daily partitions. Days are defined by bar availability."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import tempfile
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fw.core import Query
from fw.core.config import digest

ROOT = Path("data")
COLUMNS = ["open", "high", "low", "close", "volume"]


def standardize(q: Query, frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    x = frame.copy().reset_index(drop=True)
    notices: list[str] = []
    required = {"ticker", "begin", "end", *COLUMNS}
    if q.futures:
        required.add("secid")
    if missing := required - set(x):
        raise ValueError(f"Нет столбцов {sorted(missing)}")
    if not q.futures:
        x["secid"] = x.ticker
    x = x[x.ticker.isin(q.tickers)].copy()
    for col in ("begin", "end"):
        times = pd.to_datetime(x[col], errors="coerce")
        if times.isna().any():
            raise ValueError(f"Проблема качества: неверные метки {col}")
        if times.dt.tz is None:
            notices.append(f"{col}: отсутствует часовой пояс, применён {q.tz}")
            times = times.dt.tz_localize(q.tz)
        elif str(times.dt.tz) != q.tz:
            notices.append(f"{col}: перевод из {times.dt.tz} в {q.tz}")
        x[col] = times.dt.tz_convert(q.tz)
    day = x.tradedate if q.automatic else x.end.dt.date
    x = x.loc[day.between(q.start, q.end)].copy()
    if set(x.ticker) != set(q.tickers):
        raise ValueError("Нет данных по части запрошенных инструментов")
    for col in COLUMNS:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    for (ticker, secid), g in x.groupby(["ticker", "secid"], sort=False):
        if not g.end.is_monotonic_increasing:
            notices.append(f"{ticker}/{secid}: нарушен порядок времени, применена сортировка")
    return x.sort_values(["end", "ticker", "secid"]).reset_index(drop=True), notices


def quality(q: Query, x: pd.DataFrame) -> dict[str, Any]:
    duplicates = x.duplicated(["end", "ticker", "secid"])
    bad = (
        ~np.isfinite(x[COLUMNS]).all(axis=1)
        | (x.begin > x.end)
        | (x.low > x[["open", "close", "high"]].min(axis=1))
        | (x.high < x[["open", "close", "low"]].max(axis=1))
        | x.secid.isna()
        | (x.volume < 0)
    )
    gaps = overlaps = 0
    aliases = {
        "1M": "MS",
        "1Q": "QS",
        "M1": "1min",
        "M5": "5min",
        "M15": "15min",
        "H1": "1h",
        "H4": "4h",
    }
    step = pd.tseries.frequencies.to_offset(aliases.get(q.tf, q.tf))
    for _, g in x.groupby(["ticker", "secid"]):
        overlaps += int((g.begin <= g.end.shift()).sum())
        if isinstance(step, pd.tseries.offsets.Tick):
            gaps += int((g.begin.diff() > pd.Timedelta(step)).sum())
        else:
            gaps += int((g.begin > g.begin.shift() + step + pd.Timedelta(days=6)).sum())
    return dict(
        rows=len(x),
        tz=q.tz,
        duplicates=int(duplicates.sum()),
        invalid=int(bad.sum()),
        zero_volume=int((x.volume == 0).sum()),
        gaps_including_breaks=gaps,
        overlaps=overlaps,
    )


def save(q: Query, frame: pd.DataFrame) -> Path:
    ROOT.mkdir(exist_ok=True)
    target = ROOT / q.key
    if target.exists():
        raise ValueError("Этот запрос уже сохранён. Существующий кэш неизменяем")
    try:
        x, notices = standardize(q, frame)
        audit = quality(q, x)
    except (ValueError, TypeError):
        logging.error("Данные не прошли проверку меток времени, структуры или часового пояса")
        raise
    logging.info("Качество %s %s", audit, notices)
    if notices or any(
        audit[k]
        for k in ("invalid", "duplicates", "zero_volume", "overlaps", "gaps_including_breaks")
    ):
        logging.warning("Замечания к данным %s %s", audit, notices)
    if audit["duplicates"] or audit["invalid"] or audit["overlaps"]:
        (ROOT / f"{q.key}.rejected.json").write_text(
            json.dumps({"quality": audit, "warnings": notices}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        raise ValueError("Данные отклонены. Отчёт сохранён в data/*.rejected.json")
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        staging = Path(temp) / "cache"
        staging.mkdir()
        hashes: dict[str, str] = {}
        dates = x.tradedate if q.automatic else x.end.dt.date
        for day, g in x.groupby(dates):
            payload = g.to_parquet(index=False)
            (staging / f"{day}.parquet").write_bytes(payload)
            hashes[str(day)] = hashlib.sha256(payload).hexdigest()
        manifest = dict(
            query=q.model_dump(mode="json"),
            quality=audit,
            warnings=notices,
            parts=hashes,
            checksum=digest(hashes),
        )
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        staging.rename(target)
    return target


def manifest(q: Query) -> dict[str, Any]:
    path = ROOT / q.key / "manifest.json"
    if not path.is_file():
        raise ValueError("Нет подходящего кэша. Сначала выполните fw fetch")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc["query"] != q.model_dump(mode="json") or digest(doc["parts"]) != doc["checksum"]:
        raise ValueError("Нарушена целостность manifest.json")
    return doc


def read(q: Query, *, before: date | None = None, since: date | None = None) -> pd.DataFrame:
    chunks = []
    for key, sha in sorted(manifest(q)["parts"].items()):
        day = date.fromisoformat(key)
        if (before and day >= before) or (since and day < since):
            continue
        payload = (ROOT / q.key / f"{day}.parquet").read_bytes()
        if hashlib.sha256(payload).hexdigest() != sha:
            raise ValueError(f"Нарушена целостность кэша за {day}")
        x = pd.read_parquet(io.BytesIO(payload))
        dates = x.tradedate if q.automatic else x.end.dt.date
        if not (dates == day).all():
            raise ValueError("Границы раздела Parquet не совпадают с манифестом")
        chunks.append(x)
    if not chunks:
        raise ValueError("В выбранной части периода нет баров")
    return pd.concat(chunks, ignore_index=True)
