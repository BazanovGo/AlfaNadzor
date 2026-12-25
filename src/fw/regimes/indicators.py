"""Causal indicators on closed bars. Every value is free of the price scale.

An instrument takes prepared bars and one period and returns named raw series. Nothing here
may read a bar after t: tests compare every series with its value on a truncated history.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numba import njit

Array = np.ndarray
Raw = dict[str, Array]


@njit(cache=True)
def ema(x: Array, alpha: float) -> Array:
    out = np.empty(len(x))
    last = np.nan
    for i in range(len(x)):
        v = x[i]
        if not np.isnan(v):
            last = v if np.isnan(last) else last + alpha * (v - last)
        out[i] = last
    return out


def span(x: Array, p: int) -> Array:
    return ema(x, 2 / (p + 1))


def wilder(x: Array, p: int) -> Array:
    return ema(x, 1 / p)


@njit(cache=True)
def total(x: Array, p: int) -> Array:
    """Rolling sum over p bars. NaN until p valid bars in a row are known."""
    out = np.full(len(x), np.nan)
    s = 0.0
    good = 0
    for i in range(len(x)):
        if np.isnan(x[i]):
            s, good = 0.0, 0
            continue
        s += x[i]
        good += 1
        if good > p:
            s -= x[i - p]
            good = p
        if good == p:
            if i % 1024 == 0:  # an exact restart stops the accumulation of rounding errors
                s = 0.0
                for j in range(i - p + 1, i + 1):
                    s += x[j]
            out[i] = s
    return out


def mean(x: Array, p: int) -> Array:
    return total(x, p) / p


def deviation(x: Array, p: int) -> Array:
    m = mean(x, p)
    return np.sqrt(np.maximum(mean(x * x, p) - m * m, 0))


@njit(cache=True)
def extreme(x: Array, p: int, sign: int) -> tuple[Array, Array]:
    """Rolling maximum (sign 1) or minimum (-1) of p bars and its age in bars."""
    n = len(x)
    out, age = np.full(n, np.nan), np.full(n, np.nan)
    queue = np.empty(n, dtype=np.int64)
    head = tail = 0
    for i in range(n):
        while tail > head and sign * x[queue[tail - 1]] <= sign * x[i]:
            tail -= 1
        queue[tail] = i
        tail += 1
        if queue[head] <= i - p:
            head += 1
        if i >= p - 1:
            out[i], age[i] = x[queue[head]], i - queue[head]
    return out, age


def top(x: Array, p: int) -> Array:
    return extreme(x, p, 1)[0]


def low(x: Array, p: int) -> Array:
    return extreme(x, p, -1)[0]


def lag(x: Array, k: int) -> Array:
    out = np.full(len(x), np.nan)
    out[k:] = x[:-k] if k else x
    return out


def ratio(a: Array, b: Array) -> Array:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    return np.where(np.isfinite(out), out, np.nan)


@njit(cache=True)
def regression(y: Array, p: int) -> tuple[Array, Array, Array]:
    """Slope t-statistic, R squared and the last residual in units of residual deviation."""
    n = len(y)
    t, r2, z = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    sxx = p * (p * p - 1) / 12
    mid = (p - 1) / 2
    for i in range(p - 1, n):
        a = i - p + 1
        base = y[a]
        s = sx = ss = 0.0
        for j in range(p):
            v = y[a + j] - base
            s += v
            sx += (j - mid) * v
            ss += v * v
        syy = ss - s * s / p
        slope = sx / sxx
        rss = syy - slope * sx
        if syy > 1e-18 and rss > 1e-12 * syy:
            t[i] = slope / np.sqrt(rss / (p - 2) / sxx)
            r2[i] = 1 - rss / syy
            z[i] = (y[i] - base - s / p - slope * mid) / np.sqrt(rss / p)
    return t, r2, z


@dataclass(frozen=True)
class Bars:
    open: Array
    high: Array
    low: Array
    close: Array
    volume: Array
    day: Array  # consecutive number of the trading day

    @cached_property
    def c(self) -> Array:
        return np.log(self.close)

    @cached_property
    def change(self) -> Array:
        return np.r_[np.nan, np.diff(self.close)]

    @cached_property
    def r(self) -> Array:
        return np.r_[np.nan, np.diff(self.c)]

    @cached_property
    def range(self) -> Array:
        previous = np.r_[np.nan, self.close[:-1]]
        return np.fmax(self.high, previous) - np.fmin(self.low, previous)

    @cached_property
    def typical(self) -> Array:
        return (self.high + self.low + self.close) / 3

    def atr(self, p: int) -> Array:
        return wilder(self.range, p)

    @cached_property
    def unit(self) -> Array:
        """Common volatility unit of distances: ATR of 50 bars."""
        x = self.atr(50)
        return np.where(x > 0, x, np.nan)


INSTRUMENTS: dict[str, tuple[str, Callable[[Bars, int], Raw]]] = {}


def instrument(group: str) -> Callable[[Callable[[Bars, int], Raw]], Callable[[Bars, int], Raw]]:
    def add(fn: Callable[[Bars, int], Raw]) -> Callable[[Bars, int], Raw]:
        INSTRUMENTS[fn.__name__] = (group, fn)
        return fn

    return add


# Direction


@instrument("direction")
def price_sma(b: Bars, p: int) -> Raw:
    return dict(distance=(b.close - mean(b.close, p)) / b.unit)


@instrument("direction")
def ema_pair(b: Bars, p: int) -> Raw:
    return dict(distance=(span(b.close, max(2, p // 3)) - span(b.close, p)) / b.unit)


@instrument("direction")
def ema_fan(b: Bars, p: int) -> Raw:
    lines = [b.close, *(span(b.close, max(2, round(p * q))) for q in (0.25, 0.5, 1.0))]
    steps = [np.sign(x - y) for x, y in zip(lines, lines[1:], strict=False)]
    return dict(order=np.sum(steps, axis=0))


@instrument("direction")
def ema_slope(b: Bars, p: int) -> Raw:
    x = span(b.close, p)
    return dict(slope=(x - lag(x, max(1, p // 5))) / b.unit)


@instrument("direction")
def hma(b: Bars, p: int) -> Raw:
    def weighted(x: Array, n: int) -> Array:
        return _wma(x, n)

    raw = 2 * weighted(b.close, max(2, p // 2)) - weighted(b.close, p)
    x = weighted(raw, max(2, round(p**0.5)))
    return dict(slope=(x - lag(x, max(1, p // 10))) / b.unit)


@njit(cache=True)
def _wma(x: Array, p: int) -> Array:
    out = np.full(len(x), np.nan)
    for i in range(p - 1, len(x)):
        s = 0.0
        for j in range(p):
            s += (p - j) * x[i - j]
        out[i] = s / (p * (p + 1) / 2)
    return out


@njit(cache=True)
def _kama(x: Array, er: Array) -> Array:
    out = np.empty(len(x))
    last = x[0]
    for i in range(len(x)):
        e = 0.0 if np.isnan(er[i]) else er[i]
        last += (e * (2 / 3 - 2 / 31) + 2 / 31) ** 2 * (x[i] - last)
        out[i] = last
    return out


def _efficiency(b: Bars, p: int) -> Array:
    return ratio(np.abs(b.close - lag(b.close, p)), total(np.abs(b.change), p))


@instrument("direction")
def kama(b: Bars, p: int) -> Raw:
    return dict(distance=(b.close - _kama(b.close, _efficiency(b, p))) / b.unit)


@instrument("direction")
def dema(b: Bars, p: int) -> Raw:
    e = span(b.close, p)
    x = 2 * e - span(e, p)
    return dict(slope=(x - lag(x, max(1, p // 5))) / b.unit)


@instrument("direction")
def tema(b: Bars, p: int) -> Raw:
    e = span(b.close, p)
    d = span(e, p)
    x = 3 * e - 3 * d + span(d, p)
    return dict(slope=(x - lag(x, max(1, p // 5))) / b.unit)


@instrument("direction")
def macd(b: Bars, p: int) -> Raw:
    """Standard 12/26/9 proportions, p is the slow period."""
    line = span(b.close, max(2, round(p * 12 / 26))) - span(b.close, p)
    return dict(
        line=line / b.unit, histogram=(line - span(line, max(2, round(p * 9 / 26)))) / b.unit
    )


def _directional(b: Bars, p: int) -> tuple[Array, Array]:
    up, down = np.r_[np.nan, np.diff(b.high)], -np.r_[np.nan, np.diff(b.low)]
    plus, minus = (
        np.where((up > down) & (up > 0), up, 0),
        np.where((down > up) & (down > 0), down, 0),
    )
    tr = wilder(b.range, p)
    return ratio(wilder(plus, p), tr), ratio(wilder(minus, p), tr)


@instrument("direction")
def di(b: Bars, p: int) -> Raw:
    plus, minus = _directional(b, p)
    return dict(balance=ratio(plus - minus, plus + minus))


@njit(cache=True)
def _supertrend(high: Array, low_: Array, close: Array, atr: Array, k: float) -> Array:
    out = np.full(len(close), np.nan)
    side, stop = 1, np.nan
    for i in range(len(close)):
        if np.isnan(atr[i]):
            continue
        mid = (high[i] + low_[i]) / 2
        if np.isnan(stop):
            stop = mid - k * atr[i]
        elif side == 1:
            stop = max(stop, mid - k * atr[i])
        else:
            stop = min(stop, mid + k * atr[i])
        if side == 1 and close[i] < stop:
            side, stop = -1, mid + k * atr[i]
        elif side == -1 and close[i] > stop:
            side, stop = 1, mid - k * atr[i]
        out[i] = close[i] - stop
    return out


@instrument("direction")
def supertrend(b: Bars, p: int) -> Raw:
    return dict(distance=_supertrend(b.high, b.low, b.close, b.atr(p), 3.0) / b.unit)


@njit(cache=True)
def _psar(high: Array, low_: Array, close: Array, step: float) -> Array:
    out = np.empty(len(close))
    side, sar, best, speed = 1, low_[0], high[0], step
    for i in range(len(close)):
        sar += speed * (best - sar)
        if side == 1:
            if low_[i] < sar:
                side, sar, best, speed = -1, best, low_[i], step
            elif high[i] > best:
                best, speed = high[i], min(speed + step, 10 * step)
        elif high[i] > sar:
            side, sar, best, speed = 1, best, high[i], step
        elif low_[i] < best:
            best, speed = low_[i], min(speed + step, 10 * step)
        out[i] = close[i] - sar
    return out


@instrument("direction")
def parabolic(b: Bars, p: int) -> Raw:
    """Step 0.02 is the classic setting and corresponds to p = 14."""
    return dict(distance=_psar(b.high, b.low, b.close, 0.28 / p) / b.unit)


@instrument("direction")
def ichimoku(b: Bars, p: int) -> Raw:
    """p is the base line period. The cloud at t was fixed p bars earlier."""

    def middle(n: int) -> Array:
        return (top(b.high, n) + low(b.low, n)) / 2

    fast, base, slow = middle(max(2, round(p * 9 / 26))), middle(p), middle(2 * p)
    one, two = lag((fast + base) / 2, p), lag(slow, p)
    above, below = np.maximum(one, two), np.minimum(one, two)
    cloud = np.where(
        b.close > above, b.close - above, np.where(b.close < below, b.close - below, 0)
    )
    cloud = np.where(np.isnan(two), np.nan, cloud)
    return dict(cloud=cloud / b.unit, cross=(fast - base) / b.unit)


@instrument("direction")
def aroon(b: Bars, p: int) -> Raw:
    return dict(oscillator=(extreme(b.low, p + 1, -1)[1] - extreme(b.high, p + 1, 1)[1]) / p)


@instrument("direction")
def vortex(b: Bars, p: int) -> Raw:
    plus, minus = np.abs(b.high - lag(b.low, 1)), np.abs(b.low - lag(b.high, 1))
    return dict(balance=ratio(total(plus, p) - total(minus, p), total(b.range, p)))


@instrument("direction")
def momentum(b: Bars, p: int) -> Raw:
    return dict(z=ratio(b.c - lag(b.c, p), deviation(b.r, 250) * p**0.5))


@instrument("direction")
def regression_slope(b: Bars, p: int) -> Raw:
    return dict(t=regression(b.c, p)[0])


@instrument("direction")
def alligator(b: Bars, p: int) -> Raw:
    """Jaw p, teeth and lips in proportions 13/8/5 with shifts 8/5/3."""
    middle = (b.high + b.low) / 2
    jaw, teeth, lips = (
        lag(wilder(middle, max(2, round(p * a / 13))), max(1, round(p * s / 13)))
        for a, s in ((13, 8), (8, 5), (5, 3))
    )
    same = np.sign(lips - teeth) == np.sign(teeth - jaw)
    return dict(
        spread=np.where(np.isnan(jaw), np.nan, (lips - jaw) / b.unit),
        aligned=same * np.sign(lips - jaw),
    )


# Trend or flat


@instrument("trend_or_flat")
def adx(b: Bars, p: int) -> Raw:
    plus, minus = _directional(b, p)
    return dict(level=wilder(np.abs(ratio(plus - minus, plus + minus)), p))


@instrument("trend_or_flat")
def choppiness(b: Bars, p: int) -> Raw:
    path = ratio(total(b.range, p), top(b.high, p) - low(b.low, p))
    return dict(level=np.log(path) / np.log(p))


@instrument("trend_or_flat")
def efficiency(b: Bars, p: int) -> Raw:
    return dict(level=_efficiency(b, p))


@instrument("trend_or_flat")
def regression_fit(b: Bars, p: int) -> Raw:
    return dict(r2=regression(b.c, p)[1])


@instrument("trend_or_flat")
def band_width(b: Bars, p: int) -> Raw:
    return dict(width=ratio(deviation(b.close, p), b.unit))


@instrument("trend_or_flat")
def squeeze(b: Bars, p: int) -> Raw:
    """Below 1 the Bollinger band (2 deviations) is inside the Keltner channel (1.5 ATR)."""
    return dict(level=ratio(2 * deviation(b.close, p), 1.5 * mean(b.range, p)))


@instrument("trend_or_flat")
def vhf(b: Bars, p: int) -> Raw:
    return dict(level=ratio(top(b.close, p) - low(b.close, p), total(np.abs(b.change), p)))


@instrument("trend_or_flat")
def random_walk_index(b: Bars, p: int) -> Raw:
    scale = mean(b.range, p) * p**0.5
    up, down = ratio(b.high - lag(b.low, p), scale), ratio(lag(b.high, p) - b.low, scale)
    return dict(strength=np.maximum(up, down), balance=up - down)


@instrument("trend_or_flat")
def fractal_dimension(b: Bars, p: int) -> Raw:
    half = max(2, p // 2)
    span_ = top(b.high, half) - low(b.low, half)
    whole = top(b.high, 2 * half) - low(b.low, 2 * half)
    return dict(level=np.log2(ratio(span_ + lag(span_, half), whole)))


@njit(cache=True)
def _hurst(r: Array, p: int) -> Array:
    """Rescaled range of the last p returns, log(R/S) / log(p)."""
    out = np.full(len(r), np.nan)
    for i in range(p, len(r)):
        m = 0.0
        for j in range(i - p + 1, i + 1):
            m += r[j]
        m /= p
        s = y = high = low_ = 0.0
        for j in range(i - p + 1, i + 1):
            d = r[j] - m
            y += d
            s += d * d
            high, low_ = max(high, y), min(low_, y)
        if s > 0 and high > low_:
            out[i] = np.log((high - low_) / np.sqrt(s / p)) / np.log(p)
    return out


@instrument("trend_or_flat")
def hurst(b: Bars, p: int) -> Raw:
    return dict(level=_hurst(b.r, p))


@instrument("trend_or_flat")
def variance_ratio(b: Bars, p: int) -> Raw:
    q = max(2, p // 5)
    step = b.c - lag(b.c, q)
    return dict(level=ratio(mean(step * step, p), q * mean(b.r * b.r, p)))


@instrument("trend_or_flat")
def autocorrelation(b: Bars, p: int) -> Raw:
    return dict(lag1=ratio(mean(b.r * lag(b.r, 1), p), mean(b.r * b.r, p)))


@instrument("trend_or_flat")
def displacement_atr(b: Bars, p: int) -> Raw:
    return dict(size=np.abs(b.close - lag(b.close, p)) / b.unit)


@instrument("trend_or_flat")
def trend_intensity(b: Bars, p: int) -> Raw:
    d = b.close - mean(b.close, p)
    half = max(2, p // 2)
    up = total(np.maximum(d, 0), half)
    return dict(level=ratio(up, up + total(np.maximum(-d, 0), half)) - 0.5)


# Strength and exhaustion


def _rsi(x: Array, p: int) -> Array:
    d = np.r_[np.nan, np.diff(x)]
    up, down = wilder(np.maximum(d, 0), p), wilder(np.maximum(-d, 0), p)
    return ratio(up - down, up + down)


def _place(x: Array, high: Array, low_: Array, p: int) -> Array:
    a, z = low(low_, p), top(high, p)
    return ratio(2 * x - a - z, z - a)


@instrument("strength")
def rsi(b: Bars, p: int) -> Raw:
    """Centred: 0 is RSI 50, 0.4 is RSI 70."""
    return dict(level=_rsi(b.close, p))


@instrument("strength")
def stochastic(b: Bars, p: int) -> Raw:
    k = _place(b.close, b.high, b.low, p)
    return dict(k=k, d=mean(k, 3))


@instrument("strength")
def stoch_rsi(b: Bars, p: int) -> Raw:
    x = _rsi(b.close, p)
    x = np.where(np.isnan(x), 0, x)
    return dict(level=_place(x, x, x, p))


@njit(cache=True)
def _cci(x: Array, p: int) -> Array:
    out = np.full(len(x), np.nan)
    for i in range(p - 1, len(x)):
        m = d = 0.0
        for j in range(i - p + 1, i + 1):
            m += x[j]
        m /= p
        for j in range(i - p + 1, i + 1):
            d += abs(x[j] - m)
        if d > 0:
            out[i] = (x[i] - m) / (0.015 * d / p)
    return out


@instrument("strength")
def cci(b: Bars, p: int) -> Raw:
    return dict(level=_cci(b.typical, p))


@instrument("strength")
def roc(b: Bars, p: int) -> Raw:
    return dict(level=b.close / lag(b.close, p) - 1)


@instrument("strength")
def tsi(b: Bars, p: int) -> Raw:
    q = max(2, p // 2)
    return dict(level=ratio(span(span(b.change, p), q), span(span(np.abs(b.change), p), q)))


@instrument("strength")
def cmo(b: Bars, p: int) -> Raw:
    return dict(level=ratio(total(b.change, p), total(np.abs(b.change), p)))


@instrument("strength")
def awesome(b: Bars, p: int) -> Raw:
    middle = (b.high + b.low) / 2
    return dict(level=(mean(middle, max(2, round(p * 5 / 34))) - mean(middle, p)) / b.unit)


@instrument("strength")
def trix(b: Bars, p: int) -> Raw:
    x = span(span(span(b.c, p), p), p)
    return dict(level=ratio(x - lag(x, 1), deviation(b.r, 250)))


@instrument("strength")
def rsi_divergence(b: Bars, p: int) -> Raw:
    """Price made a move the oscillator did not confirm, standardized difference."""
    x = _rsi(b.close, p)
    price, inner = b.c - lag(b.c, p), x - lag(x, p)
    return dict(gap=ratio(price, deviation(price, 250)) - ratio(inner, deviation(inner, 250)))


@instrument("strength")
def elder_ray(b: Bars, p: int) -> Raw:
    e = span(b.close, p)
    return dict(bull=(b.high - e) / b.unit, bear=(b.low - e) / b.unit)


# Volatility


@instrument("volatility")
def natr(b: Bars, p: int) -> Raw:
    x = b.atr(p)
    return dict(level=x / b.close, ratio=ratio(x, b.atr(4 * p)))


@instrument("volatility")
def bollinger(b: Bars, p: int) -> Raw:
    return dict(place=ratio(b.close - mean(b.close, p), 2 * deviation(b.close, p)))


@instrument("volatility")
def keltner(b: Bars, p: int) -> Raw:
    return dict(place=ratio(b.close - span(b.close, p), 2 * b.atr(p)))


@instrument("volatility")
def realized(b: Bars, p: int) -> Raw:
    x = deviation(b.r, p)
    return dict(level=x, ratio=ratio(x, deviation(b.r, 4 * p)))


@instrument("volatility")
def parkinson(b: Bars, p: int) -> Raw:
    x = np.log(b.high / b.low) ** 2 / (4 * np.log(2))
    return dict(ratio=np.sqrt(ratio(mean(x, p), mean(x, 4 * p))))


@instrument("volatility")
def garman_klass(b: Bars, p: int) -> Raw:
    x = 0.5 * np.log(b.high / b.low) ** 2 - (2 * np.log(2) - 1) * np.log(b.close / b.open) ** 2
    return dict(ratio=np.sqrt(np.maximum(ratio(mean(x, p), mean(x, 4 * p)), 0)))


@instrument("volatility")
def yang_zhang(b: Bars, p: int) -> Raw:
    night, body = np.log(b.open) - lag(b.c, 1), np.log(b.close / b.open)
    inner = np.log(b.high / b.close) * np.log(b.high / b.open)
    inner = inner + np.log(b.low / b.close) * np.log(b.low / b.open)

    def level(n: int) -> Array:
        k = 0.34 / (1.34 + (n + 1) / (n - 1))
        return deviation(night, n) ** 2 + k * deviation(body, n) ** 2 + (1 - k) * mean(inner, n)

    return dict(ratio=np.sqrt(np.maximum(ratio(level(p), level(4 * p)), 0)))


@instrument("volatility")
def garch(b: Bars, p: int) -> Raw:
    """GARCH(1,1) variance with fixed persistence set by p, relative to the long level."""
    x = np.nan_to_num(b.r) ** 2
    return dict(ratio=ratio(0.05 * wilder(x, 250) + 0.95 * wilder(x, p), wilder(x, 250)))


@instrument("volatility")
def narrow_range(b: Bars, p: int) -> Raw:
    """0 when the bar range is the narrowest of p bars, NR4 and NR7 at p = 4 and 7."""
    x = b.high - b.low
    a, z = low(x, p), top(x, p)
    return dict(place=ratio(x - a, z - a))


@instrument("volatility")
def chaikin_volatility(b: Bars, p: int) -> Raw:
    x = span(b.high - b.low, p)
    return dict(change=ratio(x, lag(x, p)) - 1)


# Price structure


@instrument("structure")
def donchian(b: Bars, p: int) -> Raw:
    a, z = lag(low(b.low, p), 1), lag(top(b.high, p), 1)
    state = np.where(b.close > z, 1.0, np.where(b.close < a, -1.0, np.nan))
    return dict(place=ratio(2 * b.close - a - z, z - a), state=_hold(state))


@njit(cache=True)
def _hold(x: Array) -> Array:
    out = np.empty(len(x))
    last = 0.0
    for i in range(len(x)):
        if not np.isnan(x[i]):
            last = x[i]
        out[i] = last
    return out


@njit(cache=True)
def _swings(high: Array, low_: Array, k: int) -> tuple[Array, Array, Array]:
    """Pivots confirmed k bars later: structure score -2..2 and the last confirmed levels."""
    n = len(high)
    score, up, down = np.zeros(n), np.full(n, np.nan), np.full(n, np.nan)
    h1 = h2 = l1 = l2 = np.nan
    for i in range(n):
        c = i - k
        if c >= k:
            top_, bottom = True, True
            for j in range(c - k, c + k + 1):
                if j != c:
                    top_ &= high[c] > high[j]
                    bottom &= low_[c] < low_[j]
            if top_:
                h2, h1 = h1, high[c]
            if bottom:
                l2, l1 = l1, low_[c]
        if not np.isnan(h2) and not np.isnan(l2):
            score[i] = np.sign(h1 - h2) + np.sign(l1 - l2)
        up[i], down[i] = h1, l1
    return score, up, down


@instrument("structure")
def swings(b: Bars, p: int) -> Raw:
    score, up, down = _swings(b.high, b.low, max(2, p // 5))
    return dict(structure=score, place=(2 * b.close - up - down) / b.unit)


@njit(cache=True)
def _zigzag(high: Array, low_: Array, close: Array, unit: Array, k: float) -> tuple[Array, Array]:
    """Leg direction after a reversal of k units: signed leg size and pullback."""
    n = len(close)
    leg, back = np.full(n, np.nan), np.full(n, np.nan)
    side, start, best = 1, low_[0], high[0]
    for i in range(n):
        if np.isnan(unit[i]):
            continue
        if side == 1:
            best = max(best, high[i])
            if close[i] < best - k * unit[i]:
                side, start, best = -1, best, low_[i]
        else:
            best = min(best, low_[i])
            if close[i] > best + k * unit[i]:
                side, start, best = 1, best, high[i]
        leg[i], back[i] = (close[i] - start) / unit[i], side * (best - close[i]) / unit[i]
    return leg, back


@instrument("structure")
def zigzag(b: Bars, p: int) -> Raw:
    leg, back = _zigzag(b.high, b.low, b.close, b.unit, p**0.5)
    return dict(leg=leg, pullback=back)


@njit(cache=True)
def _session(
    b_open: Array, high: Array, low_: Array, close: Array, day: Array, first: int
) -> Array:
    """Previous session high, low, close and the range of the first bars of this session."""
    out = np.full((5, len(close)), np.nan)
    ph = pl = pc = np.nan
    h, lo, oh, ol, count = high[0], low_[0], high[0], low_[0], 0
    for i in range(len(close)):
        if i and day[i] != day[i - 1]:
            ph, pl, pc = h, lo, close[i - 1]
            h, lo, oh, ol, count = high[i], low_[i], high[i], low_[i], 0
        h, lo = max(h, high[i]), min(lo, low_[i])
        count += 1
        if count <= first:
            oh, ol = max(oh, high[i]), min(ol, low_[i])
        else:
            out[3, i], out[4, i] = oh, ol
        out[0, i], out[1, i], out[2, i] = ph, pl, pc
    return out


@instrument("structure")
def opening_range(b: Bars, p: int) -> Raw:
    x = _session(b.open, b.high, b.low, b.close, b.day, p)
    return dict(place=ratio(2 * b.close - x[3] - x[4], x[3] - x[4]))


@instrument("structure")
def previous_session(b: Bars, p: int) -> Raw:
    """p is not used: the levels belong to the previous trading day."""
    h, lo, c = _session(b.open, b.high, b.low, b.close, b.day, 1)[:3]
    return dict(
        place=ratio(2 * b.close - h - lo, h - lo), pivot=ratio(b.close - (h + lo + c) / 3, h - lo)
    )


@instrument("structure")
def inside_bar(b: Bars, p: int) -> Raw:
    inside = (b.high <= lag(b.high, 1)) & (b.low >= lag(b.low, 1))
    return dict(share=mean(inside.astype(float), p))


@instrument("structure")
def regression_channel(b: Bars, p: int) -> Raw:
    return dict(place=regression(b.c, p)[2])


# Volume


@instrument("volume")
def obv(b: Bars, p: int) -> Raw:
    return dict(balance=ratio(total(np.sign(b.change) * b.volume, p), total(b.volume, p)))


@instrument("volume")
def mfi(b: Bars, p: int) -> Raw:
    flow = b.typical * b.volume
    side = np.sign(np.r_[np.nan, np.diff(b.typical)])
    return dict(balance=ratio(total(side * flow, p), total(np.abs(side) * flow, p)))


@instrument("volume")
def cmf(b: Bars, p: int) -> Raw:
    """Change of the accumulation/distribution line over p bars per unit of volume."""
    place = np.nan_to_num(ratio(2 * b.close - b.high - b.low, b.high - b.low))
    return dict(balance=ratio(total(place * b.volume, p), total(b.volume, p)))


@instrument("volume")
def force_index(b: Bars, p: int) -> Raw:
    x = b.change * b.volume
    return dict(balance=ratio(span(x, p), span(np.abs(x), p)))


@njit(cache=True)
def _session_vwap(x: Array, v: Array, day: Array) -> Array:
    out = np.empty(len(x))
    a = w = 0.0
    for i in range(len(x)):
        if i and day[i] != day[i - 1]:
            a = w = 0.0
        a += x[i] * v[i]
        w += v[i]
        out[i] = a / w if w > 0 else np.nan
    return out


@instrument("volume")
def session_vwap(b: Bars, p: int) -> Raw:
    """p is not used: the average restarts with every trading day."""
    return dict(distance=(b.close - _session_vwap(b.typical, b.volume, b.day)) / b.unit)


@instrument("volume")
def rolling_vwap(b: Bars, p: int) -> Raw:
    x = ratio(total(b.typical * b.volume, p), total(b.volume, p))
    return dict(distance=(b.close - x) / b.unit)


@njit(cache=True)
def _anchored(x: Array, v: Array, high: Array, low_: Array, p: int) -> Array:
    """Average from the older of the two extremes of the last p bars."""
    n = len(x)
    out = np.full(n, np.nan)
    a, w = np.zeros(n + 1), np.zeros(n + 1)
    for i in range(n):
        a[i + 1], w[i + 1] = a[i] + x[i] * v[i], w[i] + v[i]
    for i in range(p - 1, n):
        h = lo = i - p + 1
        for j in range(i - p + 1, i + 1):
            if high[j] > high[h]:
                h = j
            if low_[j] < low_[lo]:
                lo = j
        s = min(h, lo)
        if w[i + 1] > w[s]:
            out[i] = (a[i + 1] - a[s]) / (w[i + 1] - w[s])
    return out


@instrument("volume")
def anchored_vwap(b: Bars, p: int) -> Raw:
    return dict(distance=(b.close - _anchored(b.typical, b.volume, b.high, b.low, p)) / b.unit)


@instrument("volume")
def relative_volume(b: Bars, p: int) -> Raw:
    side = np.sign(b.change)
    level = np.log(ratio(b.volume, mean(b.volume, p)) + 0.01)
    return dict(level=level, signed=side * np.maximum(level, 0))


@njit(cache=True)
def _profile(x: Array, v: Array, p: int) -> Array:
    """Share of the volume of the last p bars traded below the current price, -1..1."""
    out = np.full(len(x), np.nan)
    for i in range(p - 1, len(x)):
        below = all_ = 0.0
        for j in range(i - p + 1, i):
            all_ += v[j]
            if x[j] < x[i]:
                below += v[j]
            elif x[j] == x[i]:
                below += v[j] / 2
        if all_ > 0:
            out[i] = 2 * below / all_ - 1
    return out


@instrument("volume")
def volume_profile(b: Bars, p: int) -> Raw:
    return dict(place=_profile(b.close, b.volume, p))


# Statistics


@instrument("statistics")
def zscore(b: Bars, p: int) -> Raw:
    return dict(level=ratio(b.c - mean(b.c, p), deviation(b.c, p)))


@njit(cache=True)
def _kalman(x: Array, gain: float) -> Array:
    """Steady-state local linear trend filter. Returns the filtered slope."""
    beta = gain * gain / (2 - gain)
    level, slope = x[0], 0.0
    out = np.empty(len(x))
    for i in range(len(x)):
        guess = level + slope
        error = x[i] - guess
        level, slope = guess + gain * error, slope + beta * error
        out[i] = slope
    return out


@instrument("statistics")
def kalman(b: Bars, p: int) -> Raw:
    return dict(slope=ratio(_kalman(b.c, 2 / (p + 1)), deviation(b.r, 250)))


@instrument("statistics")
def half_life(b: Bars, p: int) -> Raw:
    """Mean reversion speed: regression of the change on the previous level, t-like score."""
    x = lag(b.c, 1)
    m = mean(x, p)
    cov = mean(x * b.r, p) - m * mean(b.r, p)
    return dict(speed=ratio(cov * p**0.5, deviation(x, p) * deviation(b.r, p)))


@njit(cache=True)
def _cusum(u: Array, drift: float, limit: float) -> tuple[Array, Array]:
    side, since = np.zeros(len(u)), np.zeros(len(u))
    up = down = state = 0.0
    age = 0
    for i in range(len(u)):
        v = 0.0 if np.isnan(u[i]) else min(max(u[i], -5.0), 5.0)
        up, down = max(0.0, up + v - drift), max(0.0, down - v - drift)
        age += 1
        if up > limit:
            state, up, down, age = 1.0, 0.0, 0.0, 0
        elif down > limit:
            state, up, down, age = -1.0, 0.0, 0.0, 0
        side[i], since[i] = state, up - down
    return side, since


@instrument("statistics")
def cusum(b: Bars, p: int) -> Raw:
    side, balance = _cusum(ratio(b.r, lag(deviation(b.r, 250), 1)), 0.5 / p**0.5, p**0.5)
    return dict(state=side, balance=balance)


# Derivatives


@njit(cache=True)
def _age(x: Array) -> Array:
    """Signed number of bars in the current sign of x, on a log scale."""
    out = np.full(len(x), np.nan)
    side, count = 0.0, 0
    for i in range(len(x)):
        if np.isnan(x[i]):
            continue
        s = np.sign(x[i])
        count = count + 1 if s == side else 1
        side = s
        out[i] = s * np.log(1 + count)
    return out


UNSIGNED = {"trend_or_flat", "volatility"}
SINGLE = {"previous_session", "session_vwap"}


def features(b: Bars, name: str, p: int, window: int) -> Iterator[tuple[str, str, Array]]:
    """Raw series and derivatives: slope over p/5 bars, past z-score, time in state."""
    group, fn = INSTRUMENTS[name]
    for output, x in fn(b, p).items():
        x = np.where(np.isfinite(x), x, np.nan)
        yield output, "level", x
        if output in ("state", "aligned", "order", "structure"):
            yield output, "age", _age(x)
            continue
        yield output, "slope", x - lag(x, max(1, p // 5))
        clean = np.where(np.isnan(x), 0, x)
        yield (
            output,
            "zscore",
            np.where(
                np.isnan(x), np.nan, ratio(clean - mean(clean, window), deviation(clean, window))
            ),
        )
        if group not in UNSIGNED:
            yield output, "age", _age(x)
