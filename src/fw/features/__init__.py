from typing import Any

import numpy as np
import pandas as pd
from numba import njit

from fw.core import features


@features.register("vbt_ma")
def vbt_ma(close: pd.Series, window: int, **kwargs: Any) -> pd.Series:
    import vectorbt as vbt

    return vbt.MA.run(close, window=window, **kwargs).ma


@features.register("talib")
def talib_indicator(data: pd.DataFrame, name: str, **kwargs: Any) -> Any:
    try:
        from talib import abstract
    except ImportError:
        raise ValueError("Установите alfanadzor[talib]") from None
    factory: Any = vars(abstract)["Function"]
    return factory(name)(data, **kwargs)


@njit
def _psar(
    high: np.ndarray, low: np.ndarray, start: float, step: float, maximum: float
) -> np.ndarray:
    out = np.full((5, len(high)), np.nan)
    out[2] = 0.0
    if len(high) < 2:
        return out
    # Seed the first phase as TA-Lib does: short only if the first move is a down move.
    drop = low[0] - low[1]
    side = -1.0 if drop > 0 and drop > high[1] - high[0] else 1.0
    level = low[0] if side > 0 else high[0]
    ep = high[1] if side > 0 else low[1]
    af = start
    for t in range(1, len(high)):
        p = max(t - 1, 1)
        if (side > 0 and low[t] <= level) or (side < 0 and high[t] >= level):
            side, level, af = -side, ep, start
            ep = low[t] if side < 0 else high[t]
            if side < 0:
                level = max(level, high[p], high[t])
            else:
                level = min(level, low[p], low[t])
        elif (side > 0 and high[t] > ep) or (side < 0 and low[t] < ep):
            ep = high[t] if side > 0 else low[t]
            af = min(af + step, maximum)
        ahead = level + af * (ep - level)
        if side > 0:
            ahead = min(ahead, low[p], low[t])
        else:
            ahead = max(ahead, high[p], high[t])
        out[0, t], out[1, t], out[2, t], out[3, t], out[4, t] = level, ahead, side, af, ep
        level = ahead
    return out


@features.register("psar")
def psar(
    high: pd.Series, low: pd.Series, start: float, step: float, maximum: float
) -> pd.DataFrame:
    """Wilder Parabolic SAR. Every column is known only after the bar has closed.

    sar is the level in force during the bar, or the reset level on a reversal bar.
    ahead is the level for the next bar. side is the phase after the close.
    """
    if not (0 < start <= maximum and 0 < step <= maximum and np.isfinite(maximum)):
        raise ValueError("Ожидается 0 < start <= maximum и 0 < step <= maximum")
    values = _psar(
        high.to_numpy(dtype=float), low.to_numpy(dtype=float), start, step, float(maximum)
    )
    return pd.DataFrame(values.T, index=high.index, columns=["sar", "ahead", "side", "af", "ep"])
