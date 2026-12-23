"""Правило «SAR по тренду со стопом ATR» для H4. Отдаёт целевую позицию, заявок не отправляет."""

import numpy as np
import pandas as pd


def sar_side(high: np.ndarray, low: np.ndarray, step: float, maximum: float) -> np.ndarray:
    """Фаза Parabolic SAR после закрытия каждого бара: 1 — точки под ценой, -1 — над ценой."""
    side = np.zeros(len(high))
    drop = low[0] - low[1]
    now = -1.0 if drop > 0 and drop > high[1] - high[0] else 1.0
    level = low[0] if now > 0 else high[0]
    extreme = high[1] if now > 0 else low[1]
    speed = step
    for t in range(1, len(high)):
        before = max(t - 1, 1)
        if (now > 0 and low[t] <= level) or (now < 0 and high[t] >= level):
            now, level, speed = -now, extreme, step
            extreme = low[t] if now < 0 else high[t]
            if now < 0:
                level = max(level, high[before], high[t])
            else:
                level = min(level, low[before], low[t])
        elif (now > 0 and high[t] > extreme) or (now < 0 and low[t] < extreme):
            extreme = high[t] if now > 0 else low[t]
            speed = min(speed + step, maximum)
        level += speed * (extreme - level)
        if now > 0:
            level = min(level, low[before], low[t])
        else:
            level = max(level, high[before], high[t])
        side[t] = now
    return side


def wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    previous = close[:-1]
    spread = np.maximum(high[1:], previous) - np.minimum(low[1:], previous)
    out = np.full(len(close), np.nan)
    if len(spread) < period:
        return out
    out[period] = spread[:period].mean()
    for t in range(period + 1, len(close)):
        out[t] = (out[t - 1] * (period - 1) + spread[t - 1]) / period
    return out


def target_position(
    bars: pd.DataFrame,
    step: float = 0.01,
    maximum: float = 0.1,
    trend: int = 200,
    stop: float = 3.0,
    atr_period: int = 14,
) -> pd.Series:
    """bars — high, low, close закрытых баров H4 непрерывного ряда.

    Возвращает 1, 0 или -1 после закрытия бара. Исполнять на следующем открытии.
    """
    high, low, close = (bars[name].to_numpy(float) for name in ("high", "low", "close"))
    side = sar_side(high, low, step, maximum)
    average = bars.close.rolling(trend).mean().to_numpy()
    atr = wilder_atr(high, low, close, atr_period)
    out = np.zeros(len(close))
    position = extreme = level = 0.0
    for t in range(1, len(close)):
        if position:
            if (position > 0 and low[t] <= level) or (position < 0 and high[t] >= level):
                position = 0.0
            elif position > 0:
                extreme = max(extreme, high[t])
                level = max(level, extreme - stop * atr[t])
            else:
                extreme = min(extreme, low[t])
                level = min(level, extreme + stop * atr[t])
        flipped = t > 1 and side[t] != side[t - 1]
        with_trend = (close[t] - average[t]) * side[t] > 0
        if flipped and with_trend and side[t] != position and np.isfinite(atr[t]):
            position = side[t]
            extreme = high[t] if position > 0 else low[t]
            level = extreme - position * stop * atr[t]
        out[t] = position
    return pd.Series(out, index=bars.index, name="position")
