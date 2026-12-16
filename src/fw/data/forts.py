"""Trading sessions, expiry calendars and lagged RFUD roll decisions."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import Field

from fw.core.config import Model, Route


class Roll(Model):
    confirm_days: int = Field(gt=0)
    days_before_last_trade: int = Field(gt=0)


class Profile(Model):
    source: Literal["algopack"]
    route: Route
    tz: str
    assets: tuple[str, ...]
    equity_index: str
    quarterly_only: bool
    start: date
    end: date
    oos_from: date
    seed: int = Field(ge=0, lt=2**32)
    short_is_fraction: float = Field(gt=0, lt=1)
    short_history_days: int | None = Field(gt=0)
    timeframes: dict[str, int]
    base_minutes: int = Field(gt=0)
    roll: Roll
    broker_commission: float = Field(ge=0)
    exchange_commission: float = Field(ge=0)
    slippage_ticks: int = Field(ge=0)
    contracts: Literal[1]
    currency: Literal["RUB"]

    @classmethod
    def load(cls, path: Path) -> Profile:
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8-sig")))

    def cutoff(self, days: list[date]) -> date:
        days = sorted(set(days))
        if self.short_history_days is None:
            raise ValueError("Уточните критерий короткой истории в short_history_days")
        if len(days) < 2:
            raise ValueError("Недостаточно торговых дней для разделения")
        if len(days) < self.short_history_days or days[0] >= self.oos_from:
            return days[max(1, int(len(days) * self.short_is_fraction))]
        if days[-1] < self.oos_from:
            raise ValueError("Нет независимого периода OOS")
        return self.oos_from


def roll_plan(
    volumes: pd.DataFrame, expiries: dict[str, date], calendar: list[date], policy: Roll
) -> pd.Series:
    """Volumes are indexed by trading day. Emit before reading today's row."""
    days = sorted(set(calendar))
    number = {d: i for i, d in enumerate(days)}
    chain = sorted(expiries, key=expiries.__getitem__)
    if len(set(expiries.values())) != len(chain):
        raise ValueError("Неоднозначная серия с одинаковыми экспирациями")
    if not days or not chain or volumes.empty or volumes.index.max() > days[-1]:
        raise ValueError("Нет подтверждённого календаря или дневных объёмов")
    due = {}
    for symbol, last_day in expiries.items():
        if last_day in number:
            due[symbol] = number[last_day] - policy.days_before_last_trade
        elif (
            last_day > days[-1]
            and number[days[-1]] - number[volumes.index.max()] >= policy.days_before_last_trade
        ):
            due[symbol] = len(days)
        else:
            raise ValueError("Календарь не покрывает последние дни обращения")
    plan: dict[date, str] = {}
    i = wins = 0
    for day in days:
        if day < volumes.index.min() or day > volumes.index.max():
            continue
        while i < len(chain) and (number[day] >= due[chain[i]] or wins >= policy.confirm_days):
            i += 1
            wins = 0
        if i == len(chain):
            raise ValueError("Нет следующего контракта для обязательного перехода")
        now = chain[i]
        plan[day] = now
        if day not in volumes.index or i + 1 == len(chain):
            wins = 0
            continue
        row = volumes.loc[day]
        wins = wins + 1 if row.get(chain[i + 1], np.nan) > row.get(now, np.nan) else 0
    return pd.Series(plan, name="active_secid")


def assign_sessions(minutes: pd.DataFrame, schedule: pd.DataFrame, tz: str) -> pd.DataFrame:
    """Use actual session boundaries, including weekend and cross-midnight trading."""
    rows = schedule.copy()
    for col in ("time_from", "time_till"):
        rows[col] = pd.to_datetime(rows[col]).dt.tz_localize(tz)
    rows = rows[
        rows.type.str.endswith("_session")
        & ~rows.type.isin(["clearing_session", "settlement_session"])
    ].sort_values("time_from")
    if rows.empty or (rows.time_from < rows.time_till.shift()).any():
        raise ValueError("Расписание торгов неполно или содержит пересечения")
    x = pd.merge_asof(
        minutes.sort_values("begin"),
        rows[["time_from", "time_till", "tradedate"]],
        left_on="begin",
        right_on="time_from",
        direction="backward",
    )
    if x.time_from.isna().any() or (x.begin >= x.time_till).any():
        raise ValueError("Свечи вне подтверждённого расписания MOEX")
    x["tradedate"] = pd.to_datetime(x.tradedate).dt.date
    return x


def aggregate(frame: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Partition inside a session. Timestamp each bar only after its bucket closes."""
    x = frame.copy()
    size = pd.Timedelta(minutes=minutes)
    x["bucket"] = x.time_from + ((x.begin - x.time_from) // size) * size
    keys = ["ticker", "secid", "tradedate", "time_from", "time_till", "bucket"]
    cols = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
        "begin": "first",
        "end": "last",
    }
    x = x.sort_values("begin").groupby(keys, as_index=False).agg(cols)
    x["end"] = (x.bucket + size).clip(upper=x.time_till) - pd.Timedelta(nanoseconds=1)
    return x.drop(columns="bucket")
