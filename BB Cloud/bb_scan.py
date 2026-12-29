"""Широкий поиск: что делает цена после выхода из канала. Только 2015–2023.

python "BB Cloud/bb_scan.py" ТАЙМФРЕЙМ [случайных рынков] [процессов]

Для каждой линии и ширины считаются все 50 верхних и 50 нижних множителей (0,1–5,0) сразу:
событие уровня k — бар, на закрытии которого цена впервые перешла k отклонений. Ход измеряется
от следующего открытия, в обычных колебаниях σ·√h, за вычетом среднего хода инструмента.
"""

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import bb_core as B
import numpy as np
import pandas as pd
from bb_data import OUT, bars
from numba import njit

HORIZONS = np.array([1, 5, 10, 20, 50, 100])
LEVELS = 50
HALF = pd.Timestamp("2020-01-01", tz="Europe/Moscow")
N = [2, 3, 5, 7, 10, 14, 20, 28, 40, 55, 75, 100, 140, 200, 280, 350, 420, 500]
M = [2, 5, 10, 14, 20, 30, 50, 75, 100, 150, 200, 300, 500]


def lines() -> list[tuple]:
    few = [2, 5, 10, 20, 40, 75, 140, 200, 350, 500]
    alphas = [0.999, 0.9, *(round(2 / (n + 1), 3) for n in N), 0.002, 0.001]
    powers = [0.5, 2, 3, 5, 8, 12, 16, 20]
    kama = itertools.product([2, 5, 10, 20, 50, 100], [2, 5, 10, 20], [21, 30, 60, 100, 200])
    return [
        *(("SMA", n) for n in N),
        *(("EMA", a) for a in alphas),
        *(("WMA", n) for n in N),
        *(("PWMA", n, p) for n in N for p in powers),
        *(("VWMA", n) for n in N),
        *(("VIDYA", n, c) for n in few for c in (5, 9, 20, 50, 100)),
        *(("KAMA", *p) for p in kama),
        *(("ZLEMA", n) for n in N),
        *(("TEMA", n) for n in N),
    ]


def widths(cfg: tuple) -> list[tuple[str, int]]:
    own = [] if cfg[0] in B.SIGNED else [("B", 0)]
    return own + [(w, m) for w in ("A", "C", "C0", "D") for m in M]


def configs(rows: list[tuple] | None = None) -> pd.DataFrame:
    out = [(c, c[0], w, m) for c in rows or lines() for w, m in widths(c)]
    return pd.DataFrame(out, columns=["line", "kind", "width", "m"])


@njit(cache=True)
def crossings(z, future, month, sums, counts):  # type: ignore[no-untyped-def]
    """Все уровни за один проход: бар добавляет свой ход к каждому пройденному уровню."""
    width = future.shape[1]
    for t in range(1, len(z)):
        a, b = z[t - 1], z[t]
        if np.isnan(a) or np.isnan(b) or a == b:
            continue
        side = 0 if b > a else 1
        if side:
            a, b = -a, -b
        if b < 0.1:
            continue
        # Уровни k/10, для которых a < k/10 ≤ b.
        low = max(int(np.floor(a * 10 + 1e-9)) + 1, 1)
        high = min(int(np.floor(b * 10 + 1e-9)), LEVELS)
        if low > high:
            continue
        q = month[t]
        for h in range(width):
            f = future[t, h]
            if np.isnan(f):
                continue
            sums[q, side, low - 1, h] += f
            sums[q, side, high, h] -= f
            counts[q, side, low - 1, h] += 1
            counts[q, side, high, h] -= 1


@njit(cache=True)
def collect(sums, counts, late, out):  # type: ignore[no-untyped-def]
    """Число событий, сумма хода и сумма квадратов месячных сумм для каждой половины."""
    months, _, _, width = sums.shape
    for q in range(months):
        p = late[q]
        for side in range(2):
            for h in range(width):
                s = c = 0.0
                for k in range(LEVELS):
                    s += sums[q, side, k, h]
                    c += counts[q, side, k, h]
                    out[p, side, k, h, 0] += c
                    out[p, side, k, h, 1] += s
                    out[p, side, k, h, 2] += s * s
    sums[:] = 0
    counts[:] = 0


def volatility(log: np.ndarray) -> np.ndarray:
    """Обычный ход бара, известный на закрытии: экспоненциальное среднее квадратов, полураспад 100."""
    d = pd.Series(np.append(np.nan, np.diff(log)))
    out: np.ndarray = np.sqrt((d * d).ewm(halflife=100, min_periods=100).mean()).to_numpy()
    return out


def forward(b: pd.DataFrame, horizons: np.ndarray = HORIZONS) -> np.ndarray:
    """Ход от следующего открытия за h баров, в σ·√h, за вычетом среднего по инструменту."""
    o, sigma = np.log(b.s_open.to_numpy(float)), volatility(np.log(b.s_close.to_numpy(float)))
    out = np.full((len(b), len(horizons)), np.nan)
    for j, h in enumerate(horizons):
        end = len(b) - h - 1
        out[:end, j] = (o[1 + h :] - o[1 : end + 1]) / (sigma[:end] * np.sqrt(h))
    out[np.isinf(out)] = np.nan
    result: np.ndarray = out - np.nanmean(out, axis=0)
    return result


def mirrored(frame: dict[str, pd.DataFrame], seed: int) -> dict[str, pd.DataFrame]:
    """Рынок без памяти о направлении: каждой свече случайный знак, один на все инструменты.

    Размах свечей, объём, скачки волатильности и связь инструментов остаются настоящими.
    """
    times = pd.DatetimeIndex(sorted(set().union(*(b.index for b in frame.values()))))
    sign = pd.Series(np.random.default_rng(seed).choice([-1.0, 1.0], len(times)), times)
    made = {}
    for name, b in frame.items():
        p = np.log(b[["s_open", "s_high", "s_low", "s_close"]].to_numpy(float))
        rel = p - np.append(p[0, 0], p[:-1, 3])[:, None]
        s = sign.reindex(b.index).to_numpy()
        base = np.append(0.0, np.cumsum(s * rel[:, 3])[:-1]) + p[0, 0]
        top, low = np.where(s > 0, rel[:, 1], -rel[:, 2]), np.where(s > 0, rel[:, 2], -rel[:, 1])
        made[name] = b.assign(
            s_open=np.exp(base + s * rel[:, 0]),
            s_high=np.exp(base + top),
            s_low=np.exp(base + low),
            s_close=np.exp(base + s * rel[:, 3]),
        )
    return made


STATE: dict[str, Any] = {}


def prepare(frame: str, seed: int) -> None:
    if STATE.get("key") == (frame, seed):
        return
    made = bars(frame)
    if seed:
        made = mirrored(made, seed)
    sets = []
    for b in made.values():
        month = ((b.index.year - 2015) * 12 + b.index.month - 1).to_numpy()
        sets.append((b.s_close.to_numpy(float), b.volume.to_numpy(float), forward(b), month))
    late = (np.arange(108) >= (HALF.year - 2015) * 12).astype(np.int64)
    STATE.update(key=(frame, seed), sets=sets, late=late)


def run(job: tuple[str, int, list[tuple]]) -> np.ndarray:
    """Массив: настройка × половина × сторона × уровень × горизонт × (число, сумма, квадраты)."""
    frame, seed, rows = job
    prepare(frame, seed)
    shape = (108, 2, LEVELS + 1, len(HORIZONS))
    out = []
    for cfg in rows:
        ways = widths(cfg)
        sums = np.zeros((len(ways), *shape))
        counts = np.zeros_like(sums)
        for x, v, f, month in STATE["sets"]:
            mid, own = B.line(cfg[0], x, v, *cfg[1:])
            for i, (w, m) in enumerate(ways):
                z = B.score(x, mid, B.width(w, x, mid, own, m))
                crossings(z, f, month, sums[i], counts[i])
        got = np.zeros((len(ways), 2, 2, LEVELS, len(HORIZONS), 3))
        for i in range(len(ways)):
            collect(sums[i], counts[i], STATE["late"], got[i])
        out.append(got.astype(np.float32))
    return np.concatenate(out)


LEAST = 200


def tstat(r: np.ndarray) -> np.ndarray:
    """t среднего хода с группировкой по месяцам. Меньше LEAST событий — NaN."""
    with np.errstate(all="ignore"):
        return np.where(r[..., 0] >= LEAST, r[..., 1] / np.sqrt(r[..., 2]), np.nan)


def follow(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Продолжение: ход после пробоя вверх минус ход после пробоя вниз. Разница и её t.

    Постоянный снос рынка в этой разнице сокращается.
    """
    n = r[..., 0]
    with np.errstate(all="ignore"):
        gap = r[:, 0, ..., 1] / n[:, 0] - r[:, 1, ..., 1] / n[:, 1]
        error = np.sqrt(r[:, 0, ..., 2] / n[:, 0] ** 2 + r[:, 1, ..., 2] / n[:, 1] ** 2)
        bad = (n[:, 0] < LEAST) | (n[:, 1] < LEAST)
        return np.where(bad, np.nan, gap), np.where(bad, np.nan, gap / error)


def brief(r: np.ndarray) -> dict[str, Any]:
    """Сводка рынка: наибольшие |t| по стороне и горизонту, сходство двух половин истории."""
    both = tstat(r.sum(1))
    first, second = tstat(r[:, 0]), tstat(r[:, 1])
    ok = np.isfinite(first) & np.isfinite(second)
    same = np.array(
        [
            [
                np.corrcoef(first[:, s, :, h][ok[:, s, :, h]], second[:, s, :, h][ok[:, s, :, h]])[
                    0, 1
                ]
                for h in range(6)
            ]
            for s in range(2)
        ]
    )
    gap, t = follow(r.sum(1).astype(float))
    c = configs()
    # Уровни 1–3 отклонения: внутри этой полосы событий много при любой настройке.
    middle = np.nanmean(t[:, 9:30], axis=1)
    groups = pd.DataFrame(middle).groupby([c.kind, c.width]).median()
    return {
        "follow_max": np.nanmax(t, axis=(0, 1)),
        "follow_min": np.nanmin(t, axis=(0, 1)),
        "follow_median": np.nanmedian(t, axis=(0, 1)),
        "follow_share": np.nanmean(np.where(np.isfinite(t), t > 1.96, np.nan), axis=(0, 1)),
        "follow_against": np.nanmean(np.where(np.isfinite(t), t < -1.96, np.nan), axis=(0, 1)),
        "follow_level": np.nanmedian(t, axis=0),
        "gap_level": np.nanmedian(gap, axis=0),
        "groups": groups,
        "max": np.nanmax(both, axis=(0, 2)),
        "min": np.nanmin(both, axis=(0, 2)),
        "share": np.nanmean(np.where(np.isfinite(both), np.abs(both) > 1.96, np.nan), axis=(0, 2)),
        "same": same,
    }


def main() -> None:
    frame, worlds = sys.argv[1], int((sys.argv[2:] or ["0"])[0])
    workers = int((sys.argv[3:] or ["4"])[0])
    rows = lines()
    lots = [rows[i : i + 6] for i in range(0, len(rows), 6)]
    with ProcessPoolExecutor(workers) as pool:
        if not (OUT / f"scan_{frame}.npy").exists():
            r = np.concatenate(list(pool.map(run, [(frame, 0, x) for x in lots])))
            np.save(OUT / f"scan_{frame}.npy", r)
            pd.to_pickle(brief(r), OUT / f"brief_{frame}.pkl")
            print(frame, r.shape, flush=True)
        done = OUT / f"luck_{frame}.pkl"
        luck = pd.read_pickle(done) if done.exists() else []
        for seed in range(len(luck) + 1, worlds + 1):
            r = np.concatenate(list(pool.map(run, [(frame, seed, x) for x in lots])))
            luck.append(brief(r))
            pd.to_pickle(luck, done)


if __name__ == "__main__":
    main()
