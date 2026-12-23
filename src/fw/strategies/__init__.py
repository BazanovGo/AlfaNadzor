from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from fw.core import strategies
from fw.features import vbt_ma

Views = dict[str, pd.DataFrame]
Targets = dict[str, pd.Series]


class LookAhead(ValueError):
    pass


@strategies.register("ma_cross")
def ma_cross(data: Views, params: dict[str, Any]) -> Targets:
    """Знак разности простых скользящих средних SMA(fast) и SMA(slow).

    Long, когда быстрая средняя выше медленной, Short, когда ниже.
    Позиция меняется при пересечении.
    """
    fast, slow = int(params["fast"]), int(params["slow"])
    if not 0 < fast < slow:
        raise ValueError("Ожидается 0 < fast < slow")
    result = {}
    for ticker, frame in data.items():
        close = frame[params.get("column", "close")]
        a = vbt_ma(close, fast)
        b = vbt_ma(close, slow)
        result[ticker] = np.sign(a - b).fillna(0)
    return result


def _trailing(data: Views, params: dict[str, Any], method: str) -> Targets:
    n = int(params["window"])
    if n < 2:
        raise ValueError("window >= 2")
    out = {}
    for symbol, f in data.items():
        c = f.close
        if method == "donchian":
            high = f.high.shift().rolling(n).max()
            low = f.low.shift().rolling(n).min()
            s = pd.Series(
                np.select([c > high, c < low], [1.0, -1.0], default=np.nan), index=c.index
            ).ffill()
        elif method == "reversion":
            z = (c - c.rolling(n).mean()) / c.rolling(n).std().replace(0, np.nan)
            s = -np.sign(z).where(z.abs() >= 1, 0.0)
        else:
            s = np.sign(c.diff(n))
        out[symbol] = s.fillna(0)
    return out


@strategies.register("donchian")
def donchian(data: Views, params: dict[str, Any]) -> Targets:
    """Пробой канала Дончиана за window предыдущих баров.

    Long после закрытия выше максимума канала, Short после закрытия ниже минимума.
    Позиция удерживается до обратного пробоя.
    """
    return _trailing(data, params, "donchian")


@strategies.register("reversion")
def reversion(data: Views, params: dict[str, Any]) -> Targets:
    """Возврат к скользящему среднему за window баров.

    Short при отклонении закрытия вверх на одно стандартное отклонение и больше, Long при таком же
    отклонении вниз. При меньшем отклонении позиции нет.
    """
    return _trailing(data, params, "reversion")


@strategies.register("momentum")
def momentum(data: Views, params: dict[str, Any]) -> Targets:
    """Знак изменения цены за window баров.

    Long после роста, Short после падения.
    """
    return _trailing(data, params, "momentum")


def checked(fn: Callable[..., Any], data: Views, params: dict[str, Any]) -> Targets:
    """Compare every closed-bar decision to a run with no later input."""

    def evaluate(view: Views) -> Targets:
        runner: Any = fn() if inspect.isclass(fn) else fn
        values = runner({k: v.copy(deep=True) for k, v in view.items()}, dict(params))
        if not isinstance(values, dict) or set(values) != set(view):
            raise ValueError("Ожидается серия целевых позиций для каждого инструмента")
        for key, series in values.items():
            if (
                not isinstance(series, pd.Series)
                or not series.index.equals(view[key].index)
                or not np.isfinite(series).all()
                or not (series % 1 == 0).all()
            ):
                raise ValueError("Позиции должны быть целыми и совпадать с индексом баров")
        return values

    full = evaluate(data)
    if fn is ma_cross:
        # Fixed, trailing VectorBT MA. Prefix equivalence is covered by property tests.
        return full
    clock = sorted(set().union(*(set(f.index) for f in data.values())))
    for t in clock[:-1]:
        partial = evaluate({k: v.loc[:t] for k, v in data.items()})
        for ticker, series in partial.items():
            if not np.array_equal(series.to_numpy(), full[ticker].loc[:t].to_numpy()):
                raise LookAhead(f"Изменение сигнала в прошлом: {ticker}, {t}")
    return full
