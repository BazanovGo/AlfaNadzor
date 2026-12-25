"""Authenticated FORTS ingestion. Fail closed when reference data cannot be dated."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import numpy as np
import pandas as pd

from fw.core import Query
from fw.core.config import digest
from fw.data import save
from fw.data.forts import (
    Profile,
    aggregate,
    assign_sessions,
    quarantine,
    restore_sessions,
    roll_plan,
    synchronize,
    without_broken,
)

from .moex import authorization, context, pages, request

# ISS split these series in 2018. Earlier rows remain under a code that is reused in 2028.
ALIASES = {
    "SiH8_2018": ("SiH8", date(2016, 6, 20), date(2017, 12, 29)),
    "BRF8_2018": ("BRF8", date(2016, 12, 1), date(2017, 12, 29)),
}


class Archive:
    """Resumable, local-only ISS response cache. Does not persist headers."""

    def __init__(self, client: httpx.Client, p: Profile):
        self.client, self.p = client, p
        self._members: dict[date, set[str]] = {}
        self._equities: dict[str, tuple[str, str]] = {}
        r = p.route
        self.market = f"/engines/{r.engine}/markets/{r.market}/boards/{r.board}/securities"
        self.root = Path("data") / "iss"
        self.root.mkdir(parents=True, exist_ok=True)

    def table(self, path: str, block: str, **params: Any) -> pd.DataFrame:
        key = digest([path, block, params])
        out = self.root / f"{key}.parquet"
        if out.exists():
            return pd.read_parquet(out)
        if path.startswith("/calendars/futures"):
            # The calendar endpoints return a single block and may ignore start.
            raw = request(self.client, path, **params)[block]
            result = pd.DataFrame(raw["data"], columns=[c.lower() for c in raw["columns"]])
        else:
            result = pages(self.client, path, block, **params)
        if not result.empty:
            temp = out.with_suffix(f".{threading.get_ident()}.partial")
            result.to_parquet(temp, index=False)
            temp.replace(out)
        return result

    def membership(self, day: date) -> set[str]:
        if day in self._members:
            return self._members[day]
        index = quote(self.p.equity_index, safe="")
        data = self.table(
            f"/statistics/engines/stock/markets/index/analytics/{index}.json", "analytics", date=day
        )
        for column in ("tradedate", "trade_date", "date"):
            if column in data and "ticker" in data and not data.empty:
                if set(pd.to_datetime(data[column]).dt.date) == {day}:
                    self._members[day] = set(data.ticker)
                    return self._members[day]
        raise ValueError(f"Нет подтверждённого исторического состава индекса за {day}")

    def linked(self, day: date, desc: dict[str, Any]) -> bool:
        issuer = desc.get("emitter_id")
        if not issuer:
            raise ValueError("Нет идентификатора эмитента базового актива")
        name = str(desc.get("contractname", "")).lower()
        kind = "preferred_share" if "привилег" in name else "common_share"
        matches = []
        for ticker in self.membership(day):
            if ticker not in self._equities:
                share = self.description(ticker)
                if not share.get("emitter_id") or not share.get("type"):
                    raise ValueError(f"Нет данных об эмитенте {ticker}")
                self._equities[ticker] = (str(share["emitter_id"]), str(share["type"]))
            if self._equities[ticker] == (str(issuer), kind):
                matches.append(ticker)
        if len(matches) > 1:
            raise ValueError(f"Неоднозначная связь с акциями на {day}")
        return bool(matches)

    def series(
        self, prefix: str, secid: str, suffix: str, block: str, first: date, last: date, **kw: Any
    ) -> pd.DataFrame:
        """One contract over dates, including rows stored under a former code."""
        parts = []
        spans = [(secid, first, last)]
        if secid in ALIASES:
            code, a, b = ALIASES[secid]
            spans.append((code, max(first, a), min(last, b)))
        for code, a, b in spans:
            if a <= b:
                path = prefix + self.market + "/" + quote(code, safe="") + suffix
                part = self.table(path, block, **{"from": a, "till": b, **kw})
                if not part.empty:
                    parts.append(part)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    def trading_days(self, contracts: pd.DataFrame) -> list[date]:
        """Observed days inside the sample and the official calendar only after its end."""
        p = self.p
        stop = p.last_day
        days: set[date] = set()
        for c in contracts.itertuples():
            daily = self.daily(c.secid, c.expiry)
            if not daily.empty:
                days |= set(daily.tradedate[daily.volume > 0])
        official = self.table(
            "/calendars/futures.json",
            "off_days",
            **{
                "from": stop + timedelta(days=1),
                "till": stop + timedelta(days=60),
                "show_all_days": 1,
            },
        )
        if not days or not {"tradedate", "is_traded"} <= set(official):
            raise ValueError("Нет подтверждённого календаря торгов")
        open_days = official[official.is_traded.eq(1)]
        if "trade_session_date" in open_days:
            own = open_days.trade_session_date.isna() | open_days.trade_session_date.eq(
                open_days.tradedate
            )
            open_days = open_days[own]
        later = {d for d in pd.to_datetime(open_days.tradedate).dt.date if d > stop}
        if not later:
            raise ValueError("Календарь ISS не содержит дней после конца выборки")
        # Days with trades that ISS lost from the daily history are listed in the profile.
        lost = {d for d in p.confirmed_days if p.start <= d <= stop}
        return sorted(days | later | lost)

    def description(self, secid: str) -> dict[str, Any]:
        path = self.root / (digest(["description", secid]) + ".json")
        if not path.exists():
            info = request(
                self.client,
                f"/securities/{quote(secid, safe='')}.json",
                **{"iss.only": "description"},
            )["description"]
            fields = pd.DataFrame(info["data"], columns=[s.lower() for s in info["columns"]])
            obj = dict(zip(fields.name.str.lower(), fields.value, strict=True))
            path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        return json.loads(path.read_text(encoding="utf-8"))

    def catalog(self) -> pd.DataFrame:
        p = self.p
        catalog = pd.concat(
            [
                self.table(
                    "/calendars/futures/securities.json",
                    "forts",
                    **{"from": date(year, 1, 1), "till": date(year, 12, 31)},
                )
                for year in range(p.start.year, (p.last_day + timedelta(days=366)).year + 1)
            ],
            ignore_index=True,
        )
        if not {"asset_code", "secid", "expiration_date", "contract_name", "shortname"} <= set(
            catalog
        ):
            raise ValueError("ISS не вернул каталог срочных контрактов")
        x = catalog.dropna(subset=["secid", "expiration_date"]).copy()
        x["expiry"] = pd.to_datetime(x.expiration_date).dt.date
        x = x[
            x.expiry.between(p.start, p.last_day + timedelta(days=366))
            & x.shortname.str.fullmatch(r"\w+-\d+\.\d+", na=False)
            & ~x.contract_name.str.contains(
                "автопролонг|вечн|однодневн|perpetual", case=False, na=False
            )
        ]
        # ISS leaves contract_name empty for most series before 2019. The underlying is
        # identified by the asset code of its named contracts, not row by row.
        named = x.contract_name.str.contains(r"акци[июйя]", case=False, na=False)
        stock = x.asset_code.isin(set(x.asset_code[named])) & ~x.asset_code.isin(p.assets)
        if p.quarterly_only:
            stock &= pd.to_datetime(x.expiry).dt.month.isin([3, 6, 9, 12])
        stock &= p.equities
        x = (
            x.loc[x.asset_code.isin(p.research_assets if p.is_only else p.assets) | stock]
            .drop_duplicates(["secid", "expiry"])
            .copy()
        )
        x["equity"] = stock.loc[x.index]
        if x.empty:
            raise ValueError("В каталоге нет подходящих контрактов")
        return x

    def daily(self, secid: str, expiry: date) -> pd.DataFrame:
        p = self.p
        data = self.series(
            "/history",
            secid,
            ".json",
            "history",
            p.start,
            min(p.last_day, expiry),
            **{"history.columns": "TRADEDATE,SECID,VOLUME,VALUE,WAPRICE,TRADINGSESSION"},
        )
        if data.empty:
            return data
        data = data.copy()
        data["tradedate"] = pd.to_datetime(data.tradedate).dt.date
        if "tradingsession" in data and (data.tradingsession == 3).any():
            data = data[data.tradingsession == 3]
        if data.tradedate.duplicated().any():
            raise ValueError(f"Неоднозначные дневные итоги {secid}")
        if missing := {"volume", "value", "waprice"} - set(data):
            raise ValueError(f"ISS history для {secid} не содержит {sorted(missing)}")
        data["volume"] = pd.to_numeric(data.volume).fillna(0)
        turnover = data.volume * pd.to_numeric(data.waprice)
        # RUB per one point of price, implied by the exchange turnover of the same day.
        data["point_rub"] = (pd.to_numeric(data.value) / turnover).where(turnover > 0)
        # Not archived by ISS and never replaced with current terms. RUB execution stays closed.
        data[["minstep", "stepprice", "lotvolume"]] = np.nan
        return data


def prepare(profile: Profile) -> list[dict[str, Any]]:
    limits = httpx.Limits(max_connections=4)
    with httpx.Client(
        headers=authorization(), timeout=30, follow_redirects=False, verify=context(), limits=limits
    ) as client:
        api = Archive(client, profile)
        universe = api.catalog()
        calendar = api.trading_days(universe[universe.asset_code == profile.calendar_asset])

        def work(item: tuple[Any, pd.DataFrame]) -> list[dict[str, Any]]:
            asset, contracts = str(item[0]), item[1]
            try:
                return prepare_asset(api, asset, contracts, calendar)
            except ValueError as exc:
                return [dict(asset=asset, blocked=str(exc))]

        with ThreadPoolExecutor(3) as pool:
            batches = list(pool.map(work, universe.groupby("asset_code")))
        results = [row for batch in batches for row in batch]
        wanted = profile.research_assets if profile.is_only else profile.assets
        for asset in sorted(set(wanted) - set(universe.asset_code)):
            results.append(dict(asset=asset, blocked="Базовый актив отсутствует в каталоге ISS"))
        output = Path("data") / "forts-index.json"
        output.write_text(
            json.dumps(results, default=str, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return results


def last_trade(contract: Any, desc: dict[str, Any], daily: pd.DataFrame, stop: date) -> date:
    """Description first. For an expired series the last observed trading day confirms it."""
    listed = contract.expiry
    field = desc.get("lsttrade") or desc.get("lasttradedate")
    if field:
        last = date.fromisoformat(field)
        month, year = contract.shortname.rsplit("-", 1)[1].split(".")
        if abs((last - listed).days) <= 31 or (last.month, last.year % 100) == (
            int(month),
            int(year) % 100,
        ):
            return last
    traded = daily.tradedate[daily.volume > 0]
    if listed <= stop and len(traded) and 0 <= (listed - traded.max()).days <= 7:
        return traded.max()
    raise ValueError(f"Не подтверждён последний день обращения {contract.secid}")


def prepare_asset(
    api: Archive, asset: str, contracts: pd.DataFrame, calendar: list[date]
) -> list[dict[str, Any]]:
    p = api.p
    stop = p.last_day
    specs = []
    expiry: dict[str, date] = {}
    membership: dict[date, bool] = {}
    issuer: dict[str, Any] = {}
    if contracts.equity.any():
        named = contracts[contracts.contract_name.notna()].sort_values("expiry")
        issuer = api.description(named.secid.iloc[-1])
    for c in contracts.sort_values("expiry").itertuples():
        desc = api.description(c.secid)
        if desc.get("assetcode") not in (None, asset):
            raise ValueError(f"Неоднозначный базовый актив {c.secid}")
        daily = api.daily(c.secid, c.expiry + timedelta(days=100))
        if daily.empty:
            continue
        last = last_trade(c, desc, daily, stop)
        # A holiday expiry is counted from the preceding trading day.
        if last <= calendar[-1]:
            last = max(d for d in calendar if d <= last)
        if c.secid in expiry:
            raise ValueError(f"Неоднозначная историческая серия {c.secid}")
        expiry[c.secid] = last
        if c.equity:
            for day in daily.tradedate:
                if day not in membership:
                    membership[day] = api.linked(day, issuer)
        specs.append(daily.assign(secid=c.secid))
    if not specs:
        raise ValueError("Нет дневных итогов по историческим сериям")
    if membership and not any(membership.values()):
        return []
    daily_all = pd.concat(specs, ignore_index=True)
    volume = daily_all.pivot(index="tradedate", columns="secid", values="volume")
    plan = roll_plan(volume, expiry, calendar, p.roll)
    inside = [d for d in calendar if d <= stop]
    sessions = restore_sessions(inside)
    open_dates = sorted(set(inside) | set(sessions.time_from.dt.date))
    chunks = []
    for secid in plan.unique():
        selected = plan[(plan == secid) | (plan.shift() == secid)]
        minutes = api.series(
            "",
            secid,
            "/candles.json",
            "candles",
            max(p.start, min(selected.index) - timedelta(days=14)),
            max(selected.index),
            interval=1,
        )
        if minutes.empty:
            raise ValueError(f"Отсутствуют минутные бары {secid}")
        for col in ("begin", "end"):
            minutes[col] = pd.to_datetime(minutes[col]).dt.tz_localize(p.tz)
        minutes = minutes.sort_values("begin", ignore_index=True)
        if minutes.begin.duplicated().any():
            raise ValueError(f"Дубли минут {secid}")
        # The evening after the last IS day already belongs to the holdout.
        edge = sessions.time_till.max().tz_localize(p.tz)
        minutes = without_broken(minutes, p.broken_minutes.get(secid, ()))
        minutes = quarantine(minutes[minutes.begin < edge], open_dates)
        assigned = assign_sessions(minutes, sessions, p.tz)
        assigned = assigned[assigned.tradedate.isin(selected.index)]
        chunks.append(assigned.assign(ticker=asset, secid=secid))
    base = aggregate(synchronize(pd.concat(chunks, ignore_index=True), plan), p.base_minutes)
    # Negotiated deals have volume but no average price and no candles.
    traded = (
        daily_all[(daily_all.volume > 0) & (daily_all.waprice > 0)]
        .set_index(["tradedate", "secid"])
        .index
    )
    expected = {d for d, s in plan.items() if (d, s) in traded}
    result = []
    for label, minutes_count in p.timeframes.items():
        if minutes_count % p.base_minutes:
            raise ValueError("Интервал не кратен базовому")
        bars = base.copy() if minutes_count == p.base_minutes else aggregate(base, minutes_count)
        bars["active"] = bars.secid.eq(bars.tradedate.map(plan))
        if lost := sorted(expected - set(bars.loc[bars.active, "tradedate"])):
            raise ValueError(f"Пропуски торговых дней в активной серии: {len(lost)}, {lost[:3]}")
        bars["excluded"] = p.excluded(bars.tradedate)
        if membership:
            bars["eligible"] = bars.tradedate.map(membership).eq(True)
        fields = ["tradedate", "secid", "point_rub", "minstep", "stepprice", "lotvolume"]
        x = bars.merge(
            daily_all[fields],
            on=["tradedate", "secid"],
            how="left",
            validate="m:1",
            indicator="daily",
        )
        orphan = x.pop("daily").ne("both") & ~x.tradedate.isin(p.confirmed_days)
        if orphan.any():
            raise ValueError("Нет дневных итогов для части баров")
        q = Query(
            source=p.source,
            tickers=(asset,),
            tf=f"{minutes_count}min",
            start=p.start,
            end=stop,
            tz=p.tz,
            routes={asset: p.route},
            futures=True,
            automatic=True,
            universe_id=digest(p.model_dump(mode="json")),
        )
        if not (Path("data") / q.key / "manifest.json").exists():
            save(q, x)
        days = list(x.loc[x.active, "tradedate"])
        result.append(
            dict(
                asset=asset,
                tf=label,
                query=q.model_dump(mode="json"),
                oos_from=p.cutoff(days),
                seed=p.seed,
                short=p.short(days),
            )
        )
    return result
