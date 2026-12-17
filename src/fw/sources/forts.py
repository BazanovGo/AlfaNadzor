"""Authenticated FORTS ingestion. Fail closed when reference data cannot be dated."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import pandas as pd

from fw.core import Query
from fw.core.config import digest
from fw.data import save
from fw.data.forts import Profile, aggregate, assign_sessions, roll_plan

from .moex import authorization, pages, request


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
        if path.startswith("/calendars/futures/"):
            # The calendar endpoints return a single block and may ignore start.
            raw = request(self.client, path, **params)[block]
            result = pd.DataFrame(raw["data"], columns=[c.lower() for c in raw["columns"]])
        else:
            result = pages(self.client, path, block, **params)
        if not result.empty:
            temp = out.with_suffix(".partial")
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
                for year in range(p.start.year, (p.end + timedelta(days=366)).year + 1)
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
            x.expiry.between(p.start, p.end + timedelta(days=366))
            & x.shortname.str.fullmatch(r"\w+-\d+\.\d+", na=False)
            & ~x.contract_name.str.contains(
                "автопролонг|вечн|однодневн|perpetual", case=False, na=False
            )
        ]
        stock = x.contract_name.str.contains(r"акци[июйя]", case=False, na=False)
        if p.quarterly_only:
            stock &= pd.to_datetime(x.expiry).dt.month.isin([3, 6, 9, 12])
        x = x.loc[x.asset_code.isin(p.assets) | stock].drop_duplicates(["secid", "expiry"]).copy()
        x["equity"] = stock.loc[x.index]
        if x.empty:
            raise ValueError("В каталоге нет подходящих контрактов")
        return x

    def daily(self, secid: str, expiry: date) -> pd.DataFrame:
        p = self.p
        data = self.table(
            "/history" + self.market + "/" + quote(secid, safe="") + ".json",
            "history",
            **{
                "from": p.start,
                "till": min(p.end, expiry),
                "history.columns": "TRADEDATE,SECID,VOLUME,MINSTEP,STEPPRICE,LOTVOLUME,TRADINGSESSION",
            },
        )
        if data.empty:
            return data
        data = data.copy()
        data["tradedate"] = pd.to_datetime(data.tradedate).dt.date
        if "tradingsession" in data and (data.tradingsession == 3).any():
            data = data[data.tradingsession == 3]
        if data.tradedate.duplicated().any():
            raise ValueError(f"Неоднозначные дневные итоги {secid}")
        needed = {"stepprice", "minstep", "lotvolume", "volume"}
        if missing := needed - set(data):
            raise ValueError(
                f"ISS history для {secid} не содержит исторические {sorted(missing)}. "
                "Текущая спецификация не заменяет архив"
            )
        if (
            data[list(needed)].isna().any().any()
            or (data[["minstep", "stepprice", "lotvolume"]] <= 0).any().any()
        ):
            raise ValueError(f"Не хватает исторических спецификаций для {secid}")
        return data


def prepare(profile: Profile) -> list[dict[str, Any]]:
    with httpx.Client(headers=authorization(), timeout=30, follow_redirects=False) as client:
        api = Archive(client, profile)
        universe = api.catalog()
        schedule = api.table(
            "/calendars/futures/session.json",
            "session_schedule",
            **{"from": profile.start, "till": max(universe.expiry)},
        )
        if schedule.empty:
            raise ValueError("Нет расписания FORTS")
        schedule = schedule.rename(columns={"trade_session_date": "tradedate"})
        if (
            "tradedate" not in schedule
            or not pd.to_datetime(schedule.tradedate)
            .dt.date.between(profile.start, profile.end)
            .any()
            or (profile.start != profile.end and schedule.tradedate.nunique() == 1)
        ):
            raise ValueError("ISS вернул только текущее расписание. Нужен архив сессий RFUD")
        schedule = schedule[schedule.boardid.isin(["-", profile.route.board])].copy()
        calendar = sorted(set(pd.to_datetime(schedule.tradedate).dt.date))
        if not calendar:
            raise ValueError("Нет календаря RFUD")
        results = []
        for asset, contracts in universe.groupby("asset_code"):
            try:
                results.extend(prepare_asset(api, asset, contracts, schedule, calendar))
            except ValueError as exc:
                results.append(dict(asset=asset, blocked=str(exc)))
        for asset in sorted(set(profile.assets) - set(universe.asset_code)):
            results.append(dict(asset=asset, blocked="Базовый актив отсутствует в каталоге ISS"))
        output = Path("data") / "forts-index.json"
        output.write_text(
            json.dumps(results, default=str, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return results


def prepare_asset(
    api: Archive, asset: str, contracts: pd.DataFrame, schedule: pd.DataFrame, calendar: list[date]
) -> list[dict[str, Any]]:
    p = api.p
    specs = []
    expiry: dict[str, date] = {}
    membership: dict[date, bool] = {}
    for c in contracts.sort_values("expiry").itertuples():
        desc = api.description(c.secid)
        expiry_field = desc.get("lsttrade") or desc.get("lasttradedate")
        if not expiry_field or desc.get("assetcode") != asset:
            raise ValueError(f"Не подтверждён последний день обращения {c.secid}")
        last = date.fromisoformat(expiry_field)
        if last < p.start:
            continue
        if c.secid in expiry or abs((last - c.expiry).days) > 31:
            raise ValueError(f"Неоднозначная историческая серия {c.secid}")
        daily = api.daily(c.secid, last)
        if daily.empty:
            continue
        expiry[c.secid] = last
        if c.equity:
            for day in daily.tradedate:
                if day not in membership:
                    membership[day] = api.linked(day, desc)
        specs.append(daily.assign(secid=c.secid))
    if not specs:
        raise ValueError("Нет дневных итогов по историческим сериям")
    daily_all = pd.concat(specs, ignore_index=True)
    volume = daily_all.pivot(index="tradedate", columns="secid", values="volume")
    plan = roll_plan(volume, expiry, calendar, p.roll)
    chunks = []
    for secid in plan.unique():
        selected = plan[(plan == secid) | (plan.shift() == secid)]
        path = api.market + "/" + quote(secid, safe="") + "/candles.json"
        minutes = api.table(
            path,
            "candles",
            **{
                "from": min(selected.index) - timedelta(days=7),
                "till": max(selected.index),
                "interval": 1,
            },
        )
        if minutes.empty:
            raise ValueError(f"Отсутствуют минутные бары {secid}")
        for col in ("begin", "end"):
            minutes[col] = pd.to_datetime(minutes[col]).dt.tz_localize(p.tz)
        if minutes.begin.duplicated().any() or not minutes.begin.is_monotonic_increasing:
            raise ValueError(f"Дубли или неверный порядок минут {secid}")
        minutes = minutes.loc[minutes.begin.dt.date.between(p.start, p.end)]
        sub = schedule[schedule.secid.isin(["-", secid])]
        assigned = assign_sessions(minutes, sub, p.tz)
        assigned = assigned[assigned.tradedate.isin(selected.index)]
        chunks.append(aggregate(assigned.assign(ticker=asset, secid=secid), p.base_minutes))
    base = pd.concat(chunks, ignore_index=True)
    if membership and not any(membership.values()):
        return []
    result = []
    for label, minutes_count in p.timeframes.items():
        if minutes_count % p.base_minutes:
            raise ValueError("Интервал не кратен базовому")
        bars = base.copy() if minutes_count == p.base_minutes else aggregate(base, minutes_count)
        bars["active"] = bars.secid.eq(bars.tradedate.map(plan))
        if set(plan.index) - set(bars.loc[bars.active, "tradedate"]):
            raise ValueError("Пропуски торговых дней в активной серии")
        if membership:
            bars["eligible"] = bars.tradedate.map(membership).eq(True)
        fields = ["tradedate", "secid", "minstep", "stepprice", "lotvolume"]
        x = bars.merge(daily_all[fields], on=["tradedate", "secid"], how="left", validate="m:1")
        if x[fields].isna().any().any():
            raise ValueError("Нет датированной спецификации для части баров")
        q = Query(
            source=p.source,
            tickers=(asset,),
            tf=f"{minutes_count}min",
            start=p.start,
            end=p.end,
            tz=p.tz,
            routes={asset: p.route},
            futures=True,
            automatic=True,
            universe_id=digest(p.model_dump(mode="json")),
        )
        if not (Path("data") / q.key / "manifest.json").exists():
            save(q, x)
        split = p.cutoff(list(x.loc[x.active, "tradedate"]))
        result.append(
            dict(
                asset=asset, tf=label, query=q.model_dump(mode="json"), oos_from=split, seed=p.seed
            )
        )
    return result
