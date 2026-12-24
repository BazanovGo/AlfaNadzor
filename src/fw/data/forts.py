"""Trading sessions, expiry calendars and lagged RFUD roll decisions."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import Field

from fw.core.config import Model, Route

DAY = 1440


class Period(Model):
    first: date
    last: date
    reason: str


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
    short_history_days: int | None = Field(gt=0)
    transfer_only: tuple[str, ...] = ()
    equities: bool = True
    is_only: bool = False
    calendar_asset: str = "Si"
    exclude: tuple[Period, ...] = ()
    confirmed_days: tuple[date, ...] = ()
    broken_minutes: dict[str, tuple[datetime, ...]] = Field(default_factory=dict)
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

    @property
    def research_assets(self) -> tuple[str, ...]:
        return tuple(a for a in self.assets if a not in self.transfer_only)

    @property
    def last_day(self) -> date:
        """With is_only no observation of the holdout is ever requested."""
        return min(self.end, self.oos_from - timedelta(days=1)) if self.is_only else self.end

    def cutoff(self, days: list[date]) -> date:
        """The boundary is one calendar date for every market. Short IS is flagged, not moved."""
        days = sorted(set(days))
        if self.short_history_days is None:
            raise ValueError("Уточните критерий короткой истории в short_history_days")
        if len(days) < 2 or days[1] >= self.oos_from:
            raise ValueError("Нет истории IS до границы OOS")
        if days[-1] < self.oos_from and not self.is_only:
            raise ValueError("Нет независимого периода OOS")
        return self.oos_from

    def short(self, days: list[date]) -> bool:
        if self.short_history_days is None:
            raise ValueError("Уточните критерий короткой истории в short_history_days")
        return len({d for d in days if d < self.oos_from}) < self.short_history_days

    def excluded(self, days: pd.Series) -> pd.Series:
        mask = pd.Series(False, index=days.index)
        for period in self.exclude:
            mask |= days.between(period.first, period.last)
        return mask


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


# Late evening opening on single dates of December 2018 (see tools/build_diagnostic.py).
# Changes of 2025-2026, checked on 24.12.2026 with timestamps and volumes only. Sums of minute volumes
# never exceed the official daily volume of five markets under this rule and do under every other one.
SAME_DAY_EVENING = date(2026, 3, 23)  # no clearing breaks, the evening belongs to its own date
EXTRA_DAYS = date(2025, 8, 16)  # weekends trade into the next trading day, Si only since 18.07.2026
CHECKED_UNTIL = date(2026, 12, 15)
LATE_EVENING = frozenset(date(2018, 12, d) for d in (6, 13, 14, 19, 20, 21, 27))


def session_minutes(day: date) -> tuple[int, int]:
    """Minutes from midnight of the first and of the evening session on a calendar date."""
    morning = 590
    for since, start in (
        (date(2021, 3, 1), 420),
        (date(2022, 9, 12), 540),
        (date(2023, 7, 10), 530),
        (date(2026, 7, 14), 410),
    ):
        if day >= since:
            morning = start
    if day >= SAME_DAY_EVENING:  # only keeps hourly bars on the clock, trading is continuous
        return morning, 1140
    return morning, 1145 if day >= date(2022, 7, 12) or day in LATE_EVENING else 1140


def extra_days(previous: date | None, day: date) -> list[date]:
    """Dates between two trading days when the exchange may hold an additional session."""
    if previous is None:
        return []
    between = [previous + timedelta(days=i) for i in range(1, (day - previous).days)]
    return [d for d in between if d >= EXTRA_DAYS]


def restore_sessions(days: list[date]) -> pd.DataFrame:
    """Rebuild the clock from confirmed trading days. ISS archives no past schedules.

    The evening belongs to the next trading day. Session ends are upper bounds: a bar can
    become available later than in reality, never earlier.
    """
    if any(day > CHECKED_UNTIL for day in days):
        raise ValueError(f"Восстановление расписания проверено только до {CHECKED_UNTIL}")
    rows = []
    previous: date | None = None
    for day in sorted(set(days)):
        if previous and previous < SAME_DAY_EVENING:
            rows.append((day, previous, session_minutes(previous)[1], DAY))
        rows += [(day, extra, 590, DAY) for extra in extra_days(previous, day)]
        morning, evening = session_minutes(day)
        rows += [(day, day, morning, 600), (day, day, 600, evening)]
        if day >= SAME_DAY_EVENING:
            rows.append((day, day, evening, DAY))
        previous = day
    out = pd.DataFrame(rows, columns=["tradedate", "on", "a", "b"])
    base = pd.to_datetime(out.on)
    out["time_from"] = base + pd.to_timedelta(out.a, unit="min")
    out["time_till"] = base + pd.to_timedelta(out.b, unit="min")
    out["type"] = "restored_session"
    return out[["tradedate", "type", "time_from", "time_till"]]


def without_broken(minutes: pd.DataFrame, listed: tuple[datetime, ...]) -> pd.DataFrame:
    """Drop listed minutes, and only if their prices contradict each other."""
    x = minutes[minutes.begin.dt.tz_localize(None).isin(pd.to_datetime(list(listed)))]
    prices = x[["open", "high", "low", "close"]]
    if (x.high.ge(prices.max(axis=1)) & x.low.le(prices.min(axis=1))).any():
        raise ValueError("В профиле перечислена исправная минута")
    return minutes.drop(x.index)


def quarantine(minutes: pd.DataFrame, days: list[date]) -> pd.DataFrame:
    """Drop only exact copies of the last trading date that ISS returns for closed days."""
    dates = minutes.begin.dt.date
    closed = ~dates.isin(days)
    if not closed.any():
        return minutes
    fields = ["open", "high", "low", "close", "volume"]
    x = minutes.set_index("begin")[fields]
    for day in dates[closed].unique():
        suspect = x.loc[(dates == day).to_numpy()]
        earlier = [d for d in days if d < day]
        lag = (day - max(earlier)).days if earlier else 1
        prior = x.reindex(suspect.index - pd.Timedelta(days=lag))
        if not (prior.to_numpy() == suspect.to_numpy()).all():
            raise ValueError(f"Сделки в неторговый день {day}")
    return minutes.loc[~closed]


def synchronize(minutes: pd.DataFrame, plan: pd.Series) -> pd.DataFrame:
    """Start each roll day at the first minute in which both contracts traded."""
    keep = pd.Series(True, index=minutes.index)
    prior = plan.shift()
    for day in plan.index[prior.notna() & prior.ne(plan)]:
        today = minutes.tradedate.eq(day)
        old, new = [
            set(minutes.begin[today & minutes.secid.eq(s)]) for s in (prior[day], plan[day])
        ]
        if not old & new:
            raise ValueError(f"Нет общей минуты двух серий при ролле {day}")
        keep &= ~(
            today & minutes.secid.isin([prior[day], plan[day]]) & (minutes.begin < min(old & new))
        )
    return minutes.loc[keep]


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
        bad = x.begin[x.time_from.isna() | (x.begin >= x.time_till)]
        raise ValueError(
            f"Свечи вне подтверждённого расписания MOEX: {len(bad)}, первая {bad.iloc[0]}"
        )
    x["tradedate"] = pd.to_datetime(x.tradedate).dt.date
    return x


def aggregate(frame: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Partition inside a session. Timestamp each bar only after its bucket closes."""
    x = frame.copy()
    if minutes == DAY:
        # One bar per trading day: evening, morning and main sessions together.
        by = x.groupby(["ticker", "secid", "tradedate"])
        x["time_from"], x["time_till"] = (
            by.time_from.transform("min"),
            by.time_till.transform("max"),
        )
        size = (x.time_till - x.time_from).max()
    else:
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
