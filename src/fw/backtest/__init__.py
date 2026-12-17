from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fw.core import Study, strategies
from fw.core.config import Instrument
from fw.data.series import continuous, views
from fw.strategies import checked


@dataclass
class Run:
    equity: pd.Series
    returns: pd.Series
    trades: pd.DataFrame
    pnl: float
    costs: float


def execute(
    bars: pd.DataFrame,
    targets: pd.Series,
    spec: Instrument,
    charge: bool,
    seed: int,
    *,
    points: bool = False,
) -> tuple[pd.Series, pd.DataFrame]:
    """Trade each actual contract separately. Close the old leg at its own open."""
    import vectorbt as vbt

    if not targets.index.equals(bars.index):
        raise ValueError("Индекс целевых позиций не совпадает с барами")
    position = targets.shift(1, fill_value=0).astype(float)
    prior = position.shift(1, fill_value=0)
    if (bars.begin <= bars.index.to_series().shift()).any():
        raise ValueError("Время исполнения пересекается с формированием сигнала")
    amount = (position - prior).abs().where(~bars.roll, prior.abs() + position.abs())
    if ((amount > 0) & (bars.volume <= 0)).any():
        raise ValueError("На следующем баре нет объёма для исполнения")
    if position.abs().max() > 1:
        raise ValueError("Разрешён только один контракт без пирамидинга")
    if (bars.roll & prior.ne(0) & (bars.old_volume <= 0)).any():
        raise ValueError("Нет объёма для закрытия предыдущего контракта")
    if points:
        if spec.commission:
            raise ValueError("Для расчёта в пунктах нужна нулевая денежная комиссия")
        mult = old_mult = pd.Series(1.0, index=bars.index)
        if charge and spec.slippage_ticks:
            if not {"minstep", "old_minstep"} <= set(bars):
                raise ValueError("Для вычета проскальзывания в пунктах нужен исторический MINSTEP")
            tick, old_tick = bars.minstep, bars.old_minstep
        else:
            tick = old_tick = pd.Series(0.0, index=bars.index)
    elif spec.point_value is None:
        mult = bars.stepprice / bars.minstep
        old_mult = bars.old_stepprice / bars.old_minstep
        tick = bars.stepprice
        old_tick = bars.old_stepprice
    else:
        mult = old_mult = pd.Series(spec.point_value, index=bars.index)
        tick = old_tick = mult * float(spec.tick_size or 0)
    if (
        not np.isfinite(pd.concat([mult, old_mult, tick, old_tick])).all()
        or min(mult.min(), old_mult.min()) <= 0
        or (
            (not points or (charge and spec.slippage_ticks))
            and min(tick.min(), old_tick.min()) <= 0
        )
    ):
        raise ValueError("Нет действующей спецификации")
    opening = (position - prior).abs().where(~bars.roll, position.abs())
    closing = prior.abs().where(bars.roll, 0.0)
    paid = spec.commission * amount + spec.slippage_ticks * (opening * tick + closing * old_tick)
    if not charge:
        paid = paid * 0.0
    flow = pd.Series(0.0, index=bars.index)
    journal = []
    # Each contiguous contract segment gets its own ledger. Include only the
    # simultaneous opening print from the next segment, never its closing price.
    for _, piece in bars.groupby(bars.roll.cumsum(), sort=False):
        first = bars.index.get_loc(piece.index[0])
        last = first + len(piece)
        block = bars.iloc[first : last + 1]
        leg = position.reindex(block.index).copy()
        price = block.open.astype(float).copy()
        close = block.close.astype(float).copy()
        conversion = mult.reindex(block.index).copy()
        step = tick.reindex(block.index).copy()
        if last < len(bars):
            if points and "old_begin" in block:
                block = block.copy()
                old_time = block.old_begin.iloc[-1]
                if pd.isna(old_time) or not piece.index[-1] < old_time <= block.begin.iloc[-1]:
                    raise ValueError("Ошибка времени закрытия старой серии")
                block.loc[block.index[-1], "begin"] = old_time
            leg.iloc[-1] = 0.0
            price.iloc[-1] = close.iloc[-1] = block.old_open.iloc[-1]
            conversion.iloc[-1] = old_mult.iloc[last]
            step.iloc[-1] = old_tick.iloc[last]
        orders = leg.diff().fillna(leg.iloc[0])
        if not orders.ne(0).any():
            continue
        if (price <= 0).any() or (close <= 0).any():
            raise ValueError("Для учёта VectorBT нужны положительные котировки")
        costs = (
            orders.abs() * (spec.commission + spec.slippage_ticks * step)
            if charge
            else orders * 0.0
        )
        pf = vbt.Portfolio.from_orders(
            close,
            size=orders.replace(0, np.nan),
            price=price,
            init_cash="auto",
            allow_partial=False,
            raise_reject=True,
            seed=seed,
        )
        if not np.allclose(pf.asset_flow(), orders, rtol=0, atol=1e-10):
            raise ValueError("VectorBT исполнил неполный объём")
        marked = leg * close
        point_flow = pf.cash_flow() + marked.diff().fillna(marked.iloc[0])
        flow.loc[block.index] += point_flow * conversion - costs
        from .ledger import round_trips

        journal.extend(round_trips(piece, block, leg, price, conversion, costs))
    expected = (
        (bars.old_open - bars.close.shift()).fillna(0) * prior * old_mult
        + (bars.close - bars.open) * position * mult
        - paid
    )
    if not np.allclose(flow, expected, rtol=1e-8, atol=1e-6):
        raise ValueError("Расхождение независимого расчёта P&L и VectorBT")
    from .ledger import COLUMNS

    ledger = pd.DataFrame(journal, columns=COLUMNS)
    if not np.isclose(ledger.pnl.sum(), flow.sum(), rtol=1e-8, atol=1e-6):
        raise ValueError("Ошибка сверки журнала сделок")
    if points:
        ledger["unit"] = "points"
        ledger["slippage_ticks"] = spec.slippage_ticks * (1 + ledger.closed.astype(int))
        ledger["costs_applied"] = charge
        if ledger.slippage_ticks.sum() != amount.sum() * spec.slippage_ticks:
            raise ValueError("Ошибка сверки числа сторон сделок")
    return flow, ledger


def simulate(
    study: Study,
    raw: pd.DataFrame,
    params: dict[str, Any],
    since: pd.Timestamp | None = None,
    *,
    signal_prices: dict[str, pd.DataFrame] | None = None,
    first_bar: pd.Timestamp | None = None,
    delay: int = 0,
) -> dict[str, Run]:
    if delay < 0:
        raise ValueError("Отрицательная задержка")
    targets = checked(
        strategies.get(study.strategy),
        views(study.data, raw, study.higher_tf, signal_prices=signal_prices),
        params,
    )
    legs = {}
    for ticker, signal in targets.items():
        bars = continuous(study.data, raw, ticker)
        if "eligible" in bars:
            signal = signal.where(bars.eligible, 0)
        if since is not None:
            mask = bars.tradedate >= since.date() if "tradedate" in bars else bars.begin >= since
            if first_bar is not None:
                mask &= bars.index >= first_bar
            bars = bars.loc[mask]
            if bars.empty:
                raise ValueError("Нет полных баров OOS")
            signal = signal.loc[bars.index]
        if delay:
            signal = signal.shift(delay, fill_value=0)
            if "eligible" in bars:
                signal = signal.where(bars.eligible, 0)
        legs[ticker] = (bars, signal)
    result = {}
    for mode in ("gross", "net"):
        streams = []
        trades = []
        for ticker, (bars, signal) in legs.items():
            flow, logs = execute(bars, signal, study.instruments[ticker], mode == "net", study.seed)
            streams.append(flow)
            trades.append(logs)
        total = pd.concat(streams, axis=1).sort_index().fillna(0).sum(axis=1)
        equity = study.cash + total.cumsum()
        if (equity <= 0).any():
            raise ValueError("Капитал исчерпан")
        ledger = pd.concat(trades).sort_index(kind="stable")
        result[mode] = Run(
            equity,
            total / equity.shift(1, fill_value=study.cash),
            ledger,
            float(total.sum()),
            float(ledger.cost.sum()),
        )
    return result
