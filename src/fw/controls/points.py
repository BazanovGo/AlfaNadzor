"""IS controls on real, forward-linked RFUD quotes. Never authorizes RUB verdicts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fw.backtest import execute
from fw.controls import statistical_checks
from fw.core.config import Instrument
from fw.data.forts import Profile

ROOT = Path("data/group1/session_diagnostic")


def boundary(days: list[str], profile: Profile) -> str:
    if len(days) < 2:
        raise ValueError("Недостаточно торговых дней")
    cutoff = profile.oos_from.isoformat()
    if days[0] >= cutoff or (profile.short_history_days and len(days) < profile.short_history_days):
        return days[max(1, int(len(days) * profile.short_is_fraction))]
    if days[-1] < cutoff:
        raise ValueError("Нет периода OOS")
    return cutoff


def load_bars(folder: Path, tf: str, split: str) -> pd.DataFrame:
    bars = pd.read_parquet(folder / f"{tf}.parquet", filters=[("tradedate", "<", split)]).set_index(
        "end"
    )
    if (
        len(bars) < 3
        or not bars.index.is_monotonic_increasing
        or bars.index.has_duplicates
        or not bars.tradedate.is_monotonic_increasing
    ):
        raise ValueError("Нарушена хронология ряда")
    if not bars.status.eq("diagnostic_standard_sessions").all() or bars.tradedate.max() >= split:
        raise ValueError("Неверная выборка IS")
    if (
        not np.isfinite(
            bars[["open", "high", "low", "close", "volume", "adjusted_close", "factor"]]
        )
        .all()
        .all()
    ):
        raise ValueError("Некорректная цена или объём")
    bars["ticker"] = folder.name
    bars["roll"] = bars.secid.ne(bars.secid.shift()) & bars.secid.shift().notna()
    bars["old_open"] = bars.open.astype(float)
    bars["old_begin"] = bars.begin
    bars["old_volume"] = bars.volume
    bars["sequential"] = False
    log = pd.read_csv(folder / "rolls.csv")
    log = log.loc[log.candidate < split].reset_index(drop=True)
    mask = bars.roll
    if (
        bars.secid[mask].tolist() != log.new.tolist()
        or bars.secid.shift()[mask].tolist() != log.old.tolist()
        or bars.tradedate[mask].tolist() != log.candidate.tolist()
        or bars.begin[mask].tolist() != pd.to_datetime(log.new_time).tolist()
        or not np.allclose(bars.open[mask], log.new_open, rtol=0, atol=1e-10)
    ):
        raise ValueError("Ряд расходится с журналом роллов")
    seq = log["mode"].eq("sequential_scenario")
    if (
        not (seq | log["mode"].eq("common_minute")).all()
        or not (log.shared_minutes.eq(0) == seq).all()
        or not (log.old_time.lt(log.new_time) == seq).all()
    ):
        raise ValueError("Неподтверждённый тип перехода")
    bars.loc[mask, "old_open"] = log.old_open.to_numpy()
    bars.loc[mask, "old_begin"] = pd.to_datetime(log.old_time).dt.tz_convert(bars.index.tz).array
    # Positive volume of the old session is only an availability gate. The
    # exact minute and raw opening print were selected during the minute join.
    bars.loc[mask, "old_volume"] = log.old_minute_volume.to_numpy()
    bars.loc[mask, "sequential"] = seq.to_numpy()
    factor = (bars.old_open / bars.open).where(mask, 1.0).cumprod()
    if not np.allclose(factor, bars.factor, rtol=1e-11) or not np.allclose(
        bars.close * factor, bars.adjusted_close, rtol=1e-11
    ):
        raise ValueError("Ошибка коррекции ценового разрыва")
    return bars


def check(bars: pd.DataFrame, spec: Instrument, seed: int, destination: Path) -> dict[str, Any]:
    ticker = bars.ticker.iloc[0]
    status = statistical_checks(bars.adjusted_close, ticker, seed)
    # A constant exposure, unwound at the last available open, is an
    # accounting test. Neither direction is selected on performance.
    results = {}
    orders = []
    for side, name in [(1, "long"), (-1, "short")]:
        target = pd.Series(side, index=bars.index)
        target.iloc[-2:] = 0
        flow, ledger = execute(bars, target, spec, False, seed, points=True)
        if (
            ledger.empty
            or ledger.entry.iloc[0] != bars.begin.iloc[1]
            or not ledger.closed.all()
            or ledger.exit.iloc[-1] != bars.begin.iloc[-1]
        ):
            raise ValueError("Контрольная позиция не закрыта")
        raw = side * (ledger.exit_price - ledger.entry_price)
        if not np.allclose(raw, ledger.pnl, rtol=1e-10, atol=1e-8):
            raise ValueError("Неверный результат по контракту")
        results[name] = float(flow.sum())
        orders.append(ledger)
    if not np.isclose(results["long"], -results["short"], atol=1e-7):
        raise ValueError("Нет симметрии длинной и короткой позиций")
    ledger = pd.concat(orders, ignore_index=True).rename(
        columns={"pnl": "gross_points", "cost": "applied_cost_points"}
    )
    ledger.to_csv(destination, index=False)
    return dict(
        **status,
        execution_ok=True,
        unit="points",
        gross_long=results["long"],
        gross_short=results["short"],
        slippage_ticks_per_direction=int(orders[0].slippage_ticks.sum()),
        net_points=None,
        sequential_rolls=int(bars.sequential.sum()),
        rolls=int(bars.roll.sum()),
        calendar_flags=int(bars.calendar_conflict.sum()),
    )


def run() -> int:
    profile = Profile.load(Path("configs/forts.yaml"))
    if profile.broker_commission or profile.exchange_commission:
        raise ValueError("Денежные комиссии не переводятся в пункты автоматически")
    spec = Instrument(commission=0, slippage_ticks=profile.slippage_ticks)
    out = ROOT / "point_controls"
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for ticker in profile.assets:
        folder = ROOT / ticker
        days = sorted(
            pd.read_parquet(folder / "M5.parquet", columns=["tradedate"]).tradedate.unique()
        )
        split = boundary(days, profile)
        for tf in profile.timeframes:
            try:
                bars = load_bars(folder, tf, split)
                result = check(bars, spec, profile.seed, out / f"{ticker}_{tf}.csv")
            except (ValueError, KeyError, FileNotFoundError) as exc:
                result = dict(passed=False, reason=str(exc))
            rows.append(dict(asset=ticker, tf=tf, oos_from=split, **result))
            print(ticker, tf, result.get("passed"), result.get("reason", ""), flush=True)
    report = dict(
        unit="points",
        sample="IS",
        seed=profile.seed,
        costs_applied=False,
        validated_for_strategy=False,
        results=rows,
    )
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    pd.DataFrame(rows).drop(columns=["null_test", "effect_test"], errors="ignore").to_csv(
        out / "summary.csv", index=False
    )
    passed = sum(r["passed"] for r in rows)
    print(
        f"Проверки в пунктах до издержек {passed}/{len(rows)}. Проскальзывание отдельно в тиках. {out}"
    )
    return int(not rows or passed != len(rows))
