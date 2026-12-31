"""Готовый расчёт сигнала: набор пар EMA с мёртвой зоной. Нужны только numpy и pandas.

    from trend_ma import trend_signal, contracts
    s = trend_signal(candles)            # candles: столбцы high, low, close; значение −1…+1 на закрытии каждого бара
    n = contracts(s.iloc[-1], capital, month_vol, price, point_value)

Решение по закрытой свече, исполнение по открытию следующей. Цены должны быть склеены без разрывов на роллах.
Полный сигнал — среднее по таймфреймам H1, H4 и D1. Это исследовательский код, а не рекомендация покупать или продавать."""
import numpy as np
import pandas as pd

FAST, SLOW, BAND = (1, 3, 5, 10, 20, 40, 80), (10, 20, 40, 80, 160, 320), 0.5
PAIRS = [(f, s) for s in SLOW for f in FAST if s >= 4 * f]


def _smooth(x, n, a):
    """Экспоненциальное сглаживание, начало — простая средняя первых n значений."""
    y = np.full(len(x), np.nan)
    if len(x) >= n:
        y[n - 1] = m = x[:n].mean()
        for i in range(n, len(x)):
            m += a * (x[i] - m)
            y[i] = m
    return y


def pair_position(close, atr, f, s, band=BAND):
    """+1 — быстрая линия выше медленной больше чем на band шагов, −1 — ниже; внутри зоны прежняя позиция держится."""
    fast = close if f == 1 else _smooth(close, f, 2 / (f + 1))
    d = (fast - _smooth(close, s, 2 / (s + 1))) / (atr * (s / 14) ** 0.5)
    y, p = np.zeros(len(d)), 0.0
    for t, v in enumerate(d):
        p = 1.0 if v > band else -1.0 if v < -band else 0.0 if np.isnan(v) else p
        y[t] = p
    return y


def trend_signal(candles, band=BAND):
    h, w, c = (candles[k].to_numpy(float) for k in ("high", "low", "close"))
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h, pc) - np.minimum(w, pc)
    tr[0] = h[0] - w[0]
    atr = _smooth(tr, 14, 1 / 14)
    return pd.Series(np.mean([pair_position(c, atr, f, s, band) for f, s in PAIRS], 0), candles.index)


def contracts(signal, capital, month_vol, price, point_value, risk=0.03):
    """Число контрактов, при котором полная позиция колеблется на risk капитала в месяц. month_vol — месячная волатильность, доля."""
    return int(round(signal * risk * capital / (month_vol * price * point_value)))
