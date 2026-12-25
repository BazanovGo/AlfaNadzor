"""Three independent reference labels. The only module that is allowed to use the future.

Codes are 1 up, -1 down, 0 flat, NaN unknown. "now" windows surround bar t, "next" windows
start at the close of bar t. No window crosses a break between segments.
"""

from __future__ import annotations

import numpy as np
from numba import njit

Array = np.ndarray


def log_returns(close: Array, segment: Array) -> Array:
    r = np.full(len(close), np.nan)
    r[1:] = np.diff(np.log(close))
    r[1:][segment[1:] != segment[:-1]] = np.nan
    return r


@njit(cache=True)
def trailing_sigma(r: Array, window: int) -> Array:
    """Std of the last `window` valid returns up to and including t."""
    out = np.full(len(r), np.nan)
    buffer = np.zeros(window)
    count = 0
    for t in range(len(r)):
        if not np.isnan(r[t]):
            buffer[count % window] = r[t]
            count += 1
        if count >= window:
            sd = buffer.std() * np.sqrt(window / (window - 1))
            if sd > 0:
                out[t] = sd
    return out


def bounds(n: int, length: int, mode: str) -> tuple[Array, Array]:
    t = np.arange(n)
    start = t - length // 2 if mode == "now" else t
    return start, start + length


def _valid(start: Array, stop: Array, segment: Array) -> Array:
    n = len(segment)
    ok = (start >= 0) & (stop < n)
    ok[ok] = segment[start[ok]] == segment[stop[ok]]
    return ok


def displacement(close: Array, sigma: Array, segment: Array, length: int, mode: str) -> Array:
    """z = ln(C[stop] / C[start]) / (sigma[start] * sqrt(length))."""
    start, stop = bounds(len(close), length, mode)
    ok = _valid(start, stop, segment)
    z = np.full(len(close), np.nan)
    a, b = start[ok], stop[ok]
    z[ok] = np.log(close[b] / close[a]) / (sigma[a] * np.sqrt(length))
    return z


def classify(score: Array, threshold: float) -> Array:
    out = np.where(score > threshold, 1.0, np.where(score < -threshold, -1.0, 0.0))
    return np.where(np.isnan(score), np.nan, out)


@njit(cache=True)
def _slope_t(y: Array, start: Array, stop: Array, ok: Array) -> Array:
    out = np.full(len(y), np.nan)
    for i in range(len(y)):
        if not ok[i]:
            continue
        a, m = start[i], stop[i] - start[i] + 1
        base = y[a]
        sy = sty = syy = 0.0
        mid = (m - 1) / 2
        for j in range(m):
            v = y[a + j] - base
            sy += v
            sty += (j - mid) * v
            syy += v * v
        sxx = m * (m * m - 1) / 12
        slope = sty / sxx
        rss = syy - sy * sy / m - slope * sty
        scale = max(syy, 1e-300)
        if rss <= 1e-12 * scale:
            out[i] = 0.0 if abs(slope) < 1e-300 else np.sign(slope) * 1e6
        else:
            out[i] = slope / np.sqrt(rss / (m - 2) / sxx)
    return out


def spans(horizon: int) -> tuple[int, ...]:
    """Window lengths scanned up to the horizon. Shorter than 5 bars there is no regression."""
    if horizon < 5:
        raise ValueError("Trend scanning определён с горизонта 5 свечей")
    return tuple(sorted({max(5, round(horizon * q)) for q in (0.25, 0.5, 0.75, 1.0)}))


def scan_score(close: Array, segment: Array, horizon: int, mode: str) -> Array:
    """Signed t-statistic with the largest magnitude. All windows must be available."""
    y = np.log(close)
    best = np.zeros(len(y))
    known = np.ones(len(y), dtype=bool)
    for length in spans(horizon):
        start, stop = bounds(len(y), length, mode)
        t = _slope_t(y, start, stop, _valid(start, stop, segment))
        known &= ~np.isnan(t)
        best = np.where(np.abs(np.nan_to_num(t)) > np.abs(best), np.nan_to_num(t), best)
    return np.where(known, best, np.nan)


@njit(cache=True)
def _split(c: Array, a: int, b: int, least: int) -> tuple[int, float]:
    """Best mean-shift point of unit-variance increments a..b-1 and its CUSUM statistic."""
    n = b - a
    total = c[b] - c[a]
    where, best = -1, 0.0
    for k in range(least, n - least + 1):
        d = abs(c[a + k] - c[a] - total * k / n) / np.sqrt(k * (n - k) / n)
        if d > best:
            where, best = a + k, d
    return where, best


@njit(cache=True)
def _segment(u: Array, group: Array, least: int, cut: float, chunk: int) -> Array:
    """Binary segmentation. Returns the segment id of every increment."""
    n = len(u)
    c = np.zeros(n + 1)
    for i in range(n):
        c[i + 1] = c[i] + u[i]
    out = np.zeros(n, dtype=np.int64)
    stack = np.empty((n + 2, 2), dtype=np.int64)
    top = 0
    a = 0
    for i in range(1, n + 1):
        # A long history is processed in blocks to bound the cost of one scan.
        if i == n or group[i] != group[a] or i - a == chunk:
            stack[top, 0], stack[top, 1] = a, i
            top += 1
            a = i
    label = 0
    while top:
        top -= 1
        a, b = stack[top, 0], stack[top, 1]
        k, d = _split(c, a, b, least) if b - a >= 2 * least else (-1, 0.0)
        if k > 0 and d > cut:
            stack[top, 0], stack[top, 1] = a, k
            stack[top + 1, 0], stack[top + 1, 1] = k, b
            top += 2
        else:
            out[a:b] = label
            label += 1
    return out


def change_points(
    r: Array, sigma: Array, segment: Array, least: int, cut: float, chunk: int = 5000
) -> tuple[Array, Array]:
    """Segment id and signed segment score sum(u)/sqrt(n) for every bar."""
    prior = np.r_[np.nan, sigma[:-1]]
    u = r / prior
    ok = np.isfinite(u)
    ids = np.full(len(r), -1, dtype=np.int64)
    score = np.full(len(r), np.nan)
    if ok.any():
        found = _segment(np.clip(u[ok], -5, 5), segment[ok].astype(np.int64), least, cut, chunk)
        size = np.bincount(found)
        value = np.bincount(found, np.clip(u[ok], -5, 5)) / np.sqrt(size)
        ids[ok] = found
        score[ok] = value[found]
    return ids, score


@njit(cache=True)
def _optimal(u: Array, group: Array, least: int, penalty: float) -> Array:
    """Exact penalized mean-shift partition (PELT). Independent of any processing block.

    Maximizes sum(S_i^2 / n_i) - penalty * pieces, each piece having at least `least` bars.
    A dominated start is dropped only `least` bars later, which keeps the optimum exact.
    """
    n = len(u)
    out = np.full(n, -1, dtype=np.int64)
    label = 0
    a = 0
    while a < n:
        b = a
        while b < n and group[b] == group[a]:
            b += 1
        m = b - a
        c = np.zeros(m + 1)
        for i in range(m):
            c[i + 1] = c[i] + u[a + i]
        best = np.full(m + 1, -np.inf)
        best[0] = 0.0
        back = np.zeros(m + 1, dtype=np.int64)
        starts = np.empty(m + 1, dtype=np.int64)
        expiry = np.empty(m + 1, dtype=np.int64)
        count = 0
        for t in range(least, m + 1):
            s = t - least
            if s == 0 or s >= least:
                starts[count], expiry[count] = s, m + 1
                count += 1
            top, where = -np.inf, 0
            for i in range(count):
                d = c[t] - c[starts[i]]
                v = best[starts[i]] + d * d / (t - starts[i])
                if v > top:
                    top, where = v, starts[i]
            best[t], back[t] = top - penalty, where
            kept = 0
            for i in range(count):
                d = c[t] - c[starts[i]]
                stop = expiry[i]
                if stop > m and best[starts[i]] + d * d / (t - starts[i]) <= best[t]:
                    stop = t + least
                if stop > t + 1:
                    starts[kept], expiry[kept] = starts[i], stop
                    kept += 1
            count = kept
        if m >= least:
            t = m
            while t > 0:
                out[a + back[t] : a + t] = label
                label += 1
                t = back[t]
        a = b
    return out


def optimal_points(
    r: Array, sigma: Array, segment: Array, least: int, penalty: float
) -> tuple[Array, Array]:
    """Like change_points, with the exact partition of the whole history."""
    u = r / np.r_[np.nan, sigma[:-1]]
    ok = np.isfinite(u)
    ids = np.full(len(r), -1, dtype=np.int64)
    score = np.full(len(r), np.nan)
    x = np.clip(u[ok], -5, 5)
    found = _optimal(x, segment[ok].astype(np.int64), least, penalty)
    ids[ok] = found
    inside = found >= 0
    if inside.any():
        value = np.bincount(found[inside], x[inside]) / np.sqrt(np.bincount(found[inside]))
        score[ok] = np.where(inside, value[found], np.nan)
    return ids, score


@njit(cache=True)
def _first_piece(u: Array, ok: Array, horizon: int, least: int, cut: float) -> Array:
    n = len(u)
    out = np.full(n, np.nan)
    c = np.zeros(horizon + 1)
    for t in range(n):
        if not ok[t]:
            continue
        good = True
        for j in range(horizon):
            v = u[t + 1 + j]
            if np.isnan(v):
                good = False
                break
            c[j + 1] = c[j] + v
        if not good:
            continue
        k, d = _split(c, 0, horizon, least)
        m = k if k > 0 and d > cut else horizon
        out[t] = c[m] / np.sqrt(m)
    return out


def next_piece(
    r: Array, sigma: Array, segment: Array, horizon: int, least: int, cut: float
) -> Array:
    """Score of the first homogeneous piece after t. Uses returns t+1..t+horizon only."""
    start, stop = bounds(len(r), horizon, "next")
    ok = _valid(start, stop, segment)
    prior = np.r_[np.nan, sigma[:-1]]
    return _first_piece(np.clip(r / prior, -5, 5), ok, horizon, least, cut)


def strengthening(close: Array, sigma: Array, segment: Array, horizon: int) -> Array:
    """Slope after t in the direction of the slope before t, minus its size. Sigma units."""
    after = displacement(close, sigma, segment, horizon, "next")
    before = np.full(len(close), np.nan)
    before[horizon:] = after[:-horizon] if horizon < len(close) else np.nan
    ratio = np.ones(len(close))
    ratio[horizon:] = sigma[:-horizon] / sigma[horizon:]
    before = before * ratio
    return np.sign(before) * after - np.abs(before)


def kappa(a: Array, b: Array) -> float | None:
    """Cohen's kappa of two label series on their common known bars."""
    ok = ~np.isnan(a) & ~np.isnan(b)
    if not ok.any():
        return None
    table = np.zeros((3, 3))
    np.add.at(table, (a[ok].astype(int) + 1, b[ok].astype(int) + 1), 1)
    table /= table.sum()
    chance = float(table.sum(axis=1) @ table.sum(axis=0))
    return float((np.trace(table) - chance) / (1 - chance)) if chance < 1 else None


def durations(label: Array) -> dict[int, Array]:
    """Lengths of runs of each class. Unknown bars end a run."""
    x = np.where(np.isnan(label), 9, label).astype(int)
    edges = np.r_[0, np.flatnonzero(np.diff(x)) + 1, len(x)]
    size, value = np.diff(edges), x[edges[:-1]]
    return {k: size[value == k] for k in (-1, 0, 1)}
