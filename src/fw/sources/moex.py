import os
import ssl
import time
from typing import Any
from urllib.parse import quote

import httpx
import pandas as pd

from fw.core import Query, sources
from fw.core.config import Route
from fw.core.source import DataSource

GATEWAY = "https://apim.moex.com/iss"
# Codes in the ISS candles protocol. No default interval is inferred.
INTERVALS = {"1min": 1, "10min": 10, "1h": 60, "1D": 24, "1W": 7, "1M": 31, "1Q": 4}


def context() -> ssl.SSLContext:
    """Extra root for the MOEX gateway only. Verification always stays on."""
    result = ssl.create_default_context()
    if extra := os.getenv("MOEX_CA_FILE"):
        result.load_verify_locations(cafile=extra)
    return result


def authorization() -> dict[str, str]:
    name = "MOEX_ALGOPACK_KEY"
    key = os.getenv(name)
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError("Задайте MOEX_ALGOPACK_KEY в переменной окружения")
    return {"Authorization": "Bearer " + key}


def request(client: httpx.Client, path: str, **params: Any) -> dict[str, Any]:
    if not path.startswith("/") or path.startswith("//") or ".." in path:
        raise ValueError("Некорректный путь ISS")
    for attempt in range(5):
        try:
            response = client.get(GATEWAY + path, params=params)
        except httpx.TransportError:
            if attempt == 4:
                raise ValueError("Нет соединения с apim.moex.com") from None
        else:
            status = response.status_code
            if status == 200:
                try:
                    return response.json()
                except ValueError:
                    raise ValueError("AlgoPack вернул некорректный JSON") from None
            if status in (401, 403):
                raise ValueError(f"AlgoPack HTTP {status}. Проверьте ключ и права подписки")
            if status != 429 and status < 500:
                raise ValueError(f"AlgoPack HTTP {status}. Проверьте параметры")
            if attempt == 4:
                raise ValueError(f"AlgoPack HTTP {status}. Повторите позже")
            delay = response.headers.get("Retry-After", "")
            if delay.isdigit():
                time.sleep(max(int(delay), 2**attempt))
                continue
        time.sleep(2**attempt)
    raise ValueError("Запрос AlgoPack не выполнен")


def pages(client: httpx.Client, path: str, block: str, **params: Any) -> pd.DataFrame:
    offset = 0
    result: list[pd.DataFrame] = []
    while True:
        reply = request(client, path, start=offset, **params)
        part = reply.get(block)
        if not isinstance(part, dict) or not {"data", "columns"} <= part.keys():
            raise ValueError(f"В ответе ISS отсутствует блок {block}")
        if not part["data"]:
            break
        chunk = pd.DataFrame(part["data"], columns=[c.lower() for c in part["columns"]])
        if result and result[-1].equals(chunk):
            raise ValueError("ISS повторил страницу. Проверьте поддержку start")
        result.append(chunk)
        offset += len(chunk)
    return pd.concat(result, ignore_index=True) if result else pd.DataFrame()


def route_for(client: httpx.Client, secid: str) -> Route:
    info = request(client, f"/securities/{quote(secid, safe='')}.json", **{"iss.only": "boards"})
    board = info["boards"]
    rows = pd.DataFrame(board["data"], columns=[c.lower() for c in board["columns"]])
    primary = rows.loc[rows.is_primary == 1]
    if len(primary) != 1:
        raise ValueError(f"Для {secid} укажите engine, market, board в routes")
    row = primary.iloc[0]
    return Route(engine=row.engine, market=row.market, board=row.boardid)


@sources.register("algopack")
class AlgoPack(DataSource):
    def fetch(self, query: Query) -> pd.DataFrame:
        with httpx.Client(
            headers=authorization(),
            timeout=30,
            follow_redirects=False,
            verify=context(),
        ) as client:
            return self._download(client, query)

    def _download(self, client: httpx.Client, q: Query) -> pd.DataFrame:
        if q.tf not in INTERVALS:
            raise ValueError("Интервал ISS не поддерживается. Укажите " + ", ".join(INTERVALS))
        output = []
        for ticker in q.tickers:
            chain = q.chains.get(ticker, {q.start: ticker})
            for secid in dict.fromkeys(chain.values()):
                route = q.routes.get(ticker) or route_for(client, secid)
                path = (
                    f"/engines/{route.engine}/markets/{route.market}/boards/{route.board}"
                    f"/securities/{quote(secid, safe='')}/candles.json"
                )
                bars = pages(
                    client,
                    path,
                    "candles",
                    **{
                        "from": q.start,
                        "till": q.end,
                        "interval": INTERVALS[q.tf],
                        "iss.meta": "off",
                    },
                )
                if bars.empty:
                    raise ValueError(f"Нет свечей AlgoPack для {secid} в указанном периоде")
                for col in ("begin", "end"):
                    bars[col] = (
                        pd.to_datetime(bars[col])
                        .dt.tz_localize("Europe/Moscow")
                        .dt.tz_convert(q.tz)
                    )
                output.append(bars.assign(ticker=ticker, secid=secid))
        return pd.concat(output, ignore_index=True)
