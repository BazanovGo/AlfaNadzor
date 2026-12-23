"""Масштаб риска по ATR: размер позиции и множитель стопа. Направление сделки эти функции не дают."""

import numpy as np
import pandas as pd

# Множители измерены на H1, 6 фьючерсов, до 2025 года. Ключ — привычный множитель k при среднем ATR.
MULTIPLIERS = {
    2: [2.4, 2.3, 2.2, 2.1, 2.1, 2.0, 1.9, 1.9, 1.8, 1.7],
    3: [3.8, 3.4, 3.3, 3.2, 3.0, 3.0, 2.9, 2.8, 2.7, 2.5],
    5: [6.2, 5.8, 5.6, 5.3, 5.0, 4.9, 4.8, 4.6, 4.5, 4.1],
}


def atr(bars: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR Уайлдера. bars — high, low, close закрытых баров непрерывного ряда."""
    previous = bars.close.shift()
    spread = [bars.high - bars.low, (bars.high - previous).abs(), (bars.low - previous).abs()]
    true_range = pd.concat(spread, axis=1).max(axis=1)
    return true_range.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def stop_distance(bars: pd.DataFrame, k: int = 3) -> pd.Series:
    """Расстояние до стопа в пунктах: больше ATR после сжатия, меньше после всплеска."""
    value = atr(bars)
    rank = (value / bars.close).rolling(250).rank(pct=True, method="max")
    decile = np.ceil(rank * 10).clip(1, 10)
    return value * decile.map(dict(enumerate(MULTIPLIERS[k], 1)))


def contracts(capital: float, risk: float, distance: pd.Series, point_value: float) -> pd.Series:
    """Целое число контрактов: убыток на стопе без проскальзывания не больше capital * risk."""
    return np.floor(capital * risk / (distance * point_value))
