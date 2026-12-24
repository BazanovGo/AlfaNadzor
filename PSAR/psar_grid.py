"""Полный перебор шага и максимума SAR: восемь механик, случайные рынки, ход после смены точек.

python PSAR/psar_grid.py all — весь перебор. Отдельный шаг: bars|grid|mirror|cross ТАЙМФРЕЙМ.
"""

import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import talib
from numba import njit
from psar_research import CONFIG, CORE, STEP, Asset, flat_mirror, link, minutes, pool

from fw.features import _psar

OUT = Path(os.environ.get("PSAR_STUDY", "data/psar_study")) / "full"
FRAMES = {"M5": "5min", "M15": "15min", "H1": "1h", "H4": "4h", "D1": "1D"}
STEPS = np.round(np.r_[np.arange(0.002, 0.0201, 0.002), np.arange(0.025, 0.1001, 0.005)], 4)
MAXIMA = np.round(np.r_[np.arange(0.02, 0.2001, 0.02), np.arange(0.25, 0.6001, 0.05)], 4)
PAIRS = np.array([(s, m) for s in STEPS for m in MAXIMA if m >= s])
MECHS = [
    "Следование",
    "Против SAR",
    "Только Long",
    "Только Short",
    "По тренду SMA(200)",
    "Против тренда",
    "По тренду, стоп 3 ATR",
    "Стоп 3 ATR, без фильтра",
]
HORIZONS = np.array([1, 2, 5, 10, 20, 50, 100])
PERIODS = ["2015–2023", "2024", "2025–2026"]


def load(frame: str) -> dict[str, pd.DataFrame]:
    bars: dict[str, pd.DataFrame] = pd.read_pickle(OUT / f"bars_{frame}.pkl")
    return bars


def make_bars(asset: str) -> dict[str, pd.DataFrame]:
    raw = minutes(Path("data/releases/quotes-2026-12-15"), asset)
    return {name: link(raw, asset, frame) for name, frame in FRAMES.items()}


@njit(cache=True)
def states(side, high, low, close, atr, trend):  # type: ignore[no-untyped-def]
    """Сигнал после каждого бара для восьми механик сразу."""
    n = len(side)
    out = np.zeros((n, 8), np.int8)
    follow = against = 0.0
    pos = np.zeros(2)
    extreme = np.zeros(2)
    stop = np.zeros(2)
    for t in range(1, n):
        s = side[t]
        flip = t > 1 and s != side[t - 1]
        if s != side[t - 1]:
            follow = against = 0.0
        if trend[t] == s:
            follow = s
        elif trend[t] == -s:
            against = s
        for k in range(2):
            if pos[k] != 0:
                if (pos[k] > 0 and low[t] <= stop[k]) or (pos[k] < 0 and high[t] >= stop[k]):
                    pos[k] = 0
                elif pos[k] > 0:
                    extreme[k] = max(extreme[k], high[t])
                    stop[k] = max(stop[k], extreme[k] - 3 * atr[t])
                else:
                    extreme[k] = min(extreme[k], low[t])
                    stop[k] = min(stop[k], extreme[k] + 3 * atr[t])
            if flip and (k == 1 or trend[t] == s) and s != pos[k] and np.isfinite(atr[t]):
                pos[k] = s
                extreme[k] = high[t] if s > 0 else low[t]
                stop[k] = extreme[k] - s * 3 * atr[t]
        out[t, 0], out[t, 1] = s, -s
        out[t, 2], out[t, 3] = max(s, 0), min(s, 0)
        out[t, 4], out[t, 5] = follow, against
        out[t, 6], out[t, 7] = pos[0], pos[1]
    return out


@njit(cache=True)
def book(signal, move, roll, cost, code, out):  # type: ignore[no-untyped-def]
    """Дневная прибыль после издержек. Сделка по открытию следующего бара."""
    n, width = signal.shape
    sides = np.zeros(width)
    for j in range(width):
        before = 0.0
        for t in range(n):
            now = float(signal[t - 1, j]) if 0 < t < n - 1 else 0.0
            if now == 0 and before == 0:
                continue
            legs = abs(now) + abs(before) if roll[t] else abs(now - before)
            out[code[t], j] += now * move[t] - legs * cost[t]
            sides[j] += legs
            before = now
    return sides


@njit(cache=True)
def sweep(high, low, close, atr, trend, move, roll, cost, code, days, pairs):  # type: ignore[no-untyped-def]
    out = np.zeros((days, len(pairs) * 8), np.float32)
    sides = np.zeros(len(pairs) * 8)
    for i in range(len(pairs)):
        side = _psar(high, low, pairs[i, 0], pairs[i, 0], pairs[i, 1])[2]
        part = np.zeros((days, 8))
        found = states(side, high, low, close, atr, trend)
        sides[i * 8 : i * 8 + 8] = book(found, move, roll, cost, code, part)
        out[:, i * 8 : i * 8 + 8] = part
    return out, sides


def trend_of(close: np.ndarray, n: int = 200) -> np.ndarray:
    if len(close) <= n:
        return np.zeros(len(close))
    return np.nan_to_num(np.sign(close - talib.SMA(close, n)))


def table(b: pd.DataFrame, step: float, relative: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """Дневные результаты всех 8 механик. relative — прибыль и издержки в долях цены."""
    if relative:
        cost = step / b.open.to_numpy(float)
        a = Asset(b.assign(open=b.s_open, close=b.s_close, old_open=b.s_open), 1.0)
        a.move = a.move / b.s_open.to_numpy(float)
        moves = pd.Series(a.move).groupby(a.day).sum()
        a.scale = moves.rolling(60, min_periods=20).std().shift().bfill().to_numpy()
    else:
        a = Asset(b, step)
        cost = np.ones(len(b))
    days = int(a.code.max()) + 1
    args = (a.move, a.roll, cost, a.code, days, PAIRS)
    out, sides = sweep(a.h, a.l, a.c, a.atr, trend_of(a.c), *args)
    out /= a.scale[:, None]
    return pd.DataFrame(out, index=pd.Index(sorted(set(a.day)))), sides


def one_grid(job: tuple[str, pd.DataFrame]) -> tuple[str, pd.DataFrame, np.ndarray]:
    asset, b = job
    return asset, *table(b, STEP[asset])


def scores(x: np.ndarray) -> np.ndarray:
    return np.sqrt(252) * x.mean(0) / np.maximum(x.std(0), 1e-12)


def square(values: np.ndarray) -> np.ndarray:
    """Из списка настроек в карту шаг × максимум × механика."""
    out = np.full((len(STEPS), len(MAXIMA), values.shape[-1] // len(PAIRS)), np.nan)
    for i, (s, m) in enumerate(PAIRS):
        out[np.searchsorted(STEPS, s), np.searchsorted(MAXIMA, m)] = values[i * 8 : i * 8 + 8]
    return out


def plateau(cube: np.ndarray) -> np.ndarray:
    """Среднее по клетке и её соседям."""
    padded = np.pad(cube, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    shifts = [(i, j) for i in range(3) for j in range(3)]
    n, m = cube.shape[:2]
    stack = np.stack([padded[i : i + n, j : j + m] for i, j in shifts])
    with np.errstate(all="ignore"):
        mean = np.nanmean(stack, axis=0)
    return np.where(np.isfinite(cube), mean, np.nan)


def world(job: tuple[str, int]) -> np.ndarray:
    """Карта Шарпа на рынке со случайным направлением свечей. seed 0 — настоящий рынок."""
    frame, seed = job
    rng = np.random.default_rng([seed, list(FRAMES).index(frame)])
    cut = pd.Timestamp("2024-01-01", tz="Europe/Moscow")
    tables = []
    for asset, b in load(frame).items():
        if asset not in CORE:
            continue
        b = b[b.index < cut]
        price = b.open.to_numpy(float)
        if seed:
            b = flat_mirror(b, rng)
        b = b.assign(open=price)
        tables.append(table(b, STEP[asset], relative=True)[0])
    return square(scores(pool(tables).to_numpy(float)))


@njit(cache=True)
def after_flips(high, low, open_, close, atr, period, month, months, base, pairs):  # type: ignore[no-untyped-def]
    """Ход после смены точек в сторону движения рынка: сумма, квадрат по месяцам, число, б.п."""
    n, width = len(close), len(HORIZONS)
    out = np.zeros((len(pairs), 3, 2, width, 4))
    for i in range(len(pairs)):
        side = _psar(high, low, pairs[i, 0], pairs[i, 0], pairs[i, 1])[2]
        cell = np.zeros((months, 2, width))
        owner = np.zeros(months, np.int64)
        for t in range(2, n - 2):
            if side[t] == side[t - 1] or not np.isfinite(atr[t]):
                continue
            d = 0 if side[t] > 0 else 1
            p = period[t]
            owner[month[t]] = p
            for j in range(width):
                k = HORIZONS[j]
                if t + k >= n or period[t + k] != p:
                    break
                raw = np.log(close[t + k] / open_[t + 1])
                x = raw / (atr[t] / close[t]) / np.sqrt(k) - base[p, j]
                cell[month[t], d, j] += x
                out[i, p, d, j, 0] += x
                out[i, p, d, j, 2] += 1
                out[i, p, d, j, 3] += raw * 1e4
        for q in range(months):
            out[i, owner[q], :, :, 1] += cell[q] ** 2
    return out


def unit(a: Asset) -> np.ndarray:
    """ATR(14) как мера хода. Не меньше трети ATR(200): в часы без торгов ATR(14) почти ноль."""
    out: np.ndarray = np.fmax(a.atr, talib.ATR(a.h, a.l, a.c, 200) / 3)
    out[np.isnan(a.atr)] = np.nan
    return out


def one_cross(job: tuple[str, pd.DataFrame, int]) -> np.ndarray:
    asset, b, seed = job
    if seed:
        b = flat_mirror(b, np.random.default_rng([seed, len(b)]))
    a = Asset(b, STEP[asset])
    period = np.where(a.year < 2024, 0, np.where(a.year == 2024, 1, 2))
    month = pd.factorize(b.index.year * 12 + b.index.month)[0]
    base = np.zeros((3, len(HORIZONS)))
    size = unit(a)
    for j, k in enumerate(HORIZONS):
        n = len(a.c) - k
        x = np.log(a.c[k:] / a.o[1 : n + 1]) / (size / a.c)[:n] / np.sqrt(k)
        for p in range(3):
            use = (period[: len(x)] == p) & np.isfinite(x)
            base[p, j] = x[use].mean() if use.any() else 0
    args = (a.h, a.l, a.o, a.c, size, period, month, month.max() + 1, base, PAIRS)
    found: np.ndarray = after_flips(*args)
    return found


def main() -> None:
    action, frame = sys.argv[1], (sys.argv[2:] or [""])[0]
    workers = int((sys.argv[3:] or ["4"])[0])
    OUT.mkdir(parents=True, exist_ok=True)
    if action == "all":
        steps = [("bars", ""), *((k, f) for k in ("grid", "mirror", "cross") for f in FRAMES)]
        for step in steps:
            subprocess.run([sys.executable, __file__, *filter(None, step)], check=True)
            print(*step, flush=True)
        return
    with ProcessPoolExecutor(workers) as run:
        if action == "bars":
            names = list(CONFIG["chains"])
            made = dict(zip(names, run.map(make_bars, names), strict=True))
            for name in FRAMES:
                pd.to_pickle({a: made[a][name] for a in names}, OUT / f"bars_{name}.pkl")
        elif action == "grid":
            done = list(run.map(one_grid, load(frame).items()))
            total = pool([d[1] for d in done]).astype(np.float32)
            sides = {d[0]: d[2] for d in done}
            pd.to_pickle({"daily": total, "sides": sides}, OUT / f"grid_{frame}.pkl")
        elif action == "mirror":
            cubes = list(run.map(world, [(frame, seed) for seed in range(21)]))
            np.save(OUT / f"mirror_{frame}.npy", np.stack(cubes))
        elif action == "cross":
            bars = load(frame)
            jobs = [(a, bars[a], seed) for seed in (0, 1) for a in CORE]
            found = np.stack(list(run.map(one_cross, jobs)))
            np.save(OUT / f"cross_{frame}.npy", found.reshape(2, len(CORE), *found.shape[1:]))


if __name__ == "__main__":
    main()
