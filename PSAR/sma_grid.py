"""Полный перебор SMA на H4: период, стоп и тейк-профит. Только 2015–2023.

python PSAR/sma_grid.py — после psar_grid.py bars. Расчёт пишет в data/psar_h4.
После стопа или тейка новый вход — только при следующем пересечении средней.
"""

import itertools
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import talib
from h4_trades import OUT, TEAM, blocks
from numba import njit
from psar_grid import load
from psar_research import STEP, flat_mirror

PERIODS = [20, 30, 40, 50, 75, 100, 125, 150, 200, 250, 300, 400]
# 0 — без стопа или без тейка. Стоит последним: это предел очень далёкого уровня.
STOPS = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 0]
GOALS = [1, 2, 3, 4, 6, 8, 10, 15, 20, 0]
SHAPE = (len(PERIODS), len(STOPS), len(GOALS))
GRID = np.array(list(itertools.product(PERIODS, STOPS, GOALS)), float)
BASE = int(np.flatnonzero((GRID == [200, 0, 0]).all(1))[0])
CUT = pd.Timestamp("2024-01-01", tz="Europe/Moscow")
STATS = ["сделок", "прибыльных", "сумма прибылей", "сумма убытков", "баров", "стопов", "тейков"]


@njit(cache=True)
def play(
    raw, op, high, low, atr, move, cost, unit, roll, code, stop, goal, exact, out, stats, deals
):  # type: ignore[no-untyped-def]
    """Один вариант. Итог по дням в R, где R — ход в 3 ATR(14) при входе.

    exact = 0: выход на открытии следующего бара. exact = 1: по самому уровню внутри бара,
    при разрыве — по открытию; если бар задел оба уровня, считается стоп.
    """
    n = len(raw)
    side = wish = entry = size = risk = total = 0.0
    age = made = 0
    reason = 0
    for t in range(1, n - 1):
        # Решение принято на закрытии t-1, исполняется на открытии t.
        crossed = raw[t - 1] != 0 and t > 1 and raw[t - 1] != raw[t - 2]
        if crossed and np.isfinite(atr[t - 1]):
            wish = raw[t - 1]
        if side == 0 and wish != 0:
            side, entry, size, age, total = wish, op[t], atr[t - 1], 0, 0.0
            risk = 3 * size * unit[t]
            total -= cost[t] / risk
            out[code[t]] -= cost[t] / risk
        elif side != 0 and roll[t]:
            total -= 2 * cost[t] / risk
            out[code[t]] -= 2 * cost[t] / risk
        wish = 0.0
        if side == 0:
            continue
        age += 1
        gain = side * move[t] / risk
        worst = side * (entry - (low[t] if side > 0 else high[t]))
        best = side * ((high[t] if side > 0 else low[t]) - entry)
        reason = 0
        if stop > 0 and worst >= stop * size:
            reason = 1
        elif goal > 0 and best >= goal * size:
            reason = 2
        if reason and exact:
            level = entry + side * size * (goal if reason == 2 else -stop)
            ahead = side * (level - op[t])
            if (reason == 1 and ahead > 0) or (reason == 2 and ahead < 0):
                level = op[t]
            gain = side * (level - op[t]) * unit[t] / risk
        out[code[t]] += gain
        total += gain
        turned = raw[t] != raw[t - 1] and raw[t] != 0
        if reason or turned or t == n - 2:
            out[code[t]] -= cost[t] / risk
            total -= cost[t] / risk
            stats[0] += 1
            stats[1] += total > 0
            stats[2] += max(total, 0.0)
            stats[3] += min(total, 0.0)
            stats[4] += age
            stats[5] += reason == 1
            stats[6] += reason == 2
            if made < len(deals):
                deals[made] = total
            made += 1
            side = 0.0
    return made


def inputs(b: pd.DataFrame, step: float, fake: bool = False) -> dict[str, Any]:
    o, h, low, c = (b["s_" + k].to_numpy(float) for k in ("open", "high", "low", "close"))
    real = b.open.to_numpy(float)
    move = np.append(np.diff(o), c[-1] - o[-1])
    # На случайном рынке издержки — та же доля цены, что и на настоящем.
    cost, unit = step / real * o, np.ones(len(o))
    if not fake:
        # Ход и издержки в шагах фактической цены контракта, как в журнале сделок.
        following = np.where(
            np.append(b.roll.to_numpy()[1:], False), np.append(b.old_open[1:], 0), 0
        )
        following = np.where(following > 0, following, np.append(real[1:], b.close.iloc[-1]))
        move, cost, unit = (following - real) / step, np.ones(len(o)), real / o / step
    return {
        "bars": (o, h, low, talib.ATR(h, low, c, 14), move, cost, unit, b.roll.to_numpy(bool)),
        "close": c,
        "code": pd.factorize(b.index.date)[0],
        "days": pd.DatetimeIndex(sorted(set(b.index.date))),
    }


def sweep(
    a: dict[str, Any], exact: int = 0, grid: np.ndarray = GRID
) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros((len(grid), len(a["days"])))
    stats = np.zeros((len(grid), len(STATS)))
    ways = {
        k: np.nan_to_num(np.sign(a["close"] - talib.SMA(a["close"], int(k))))
        for k in set(grid[:, 0])
    }
    none = np.zeros(0)
    for i, (k, stop, goal) in enumerate(grid):
        play(ways[k], *a["bars"], a["code"], stop, goal, exact, out[i], stats[i], none)
    return out, stats


def past() -> dict[str, pd.DataFrame]:
    bars = load("H4")
    return {name: bars[name][bars[name].index < CUT] for name in TEAM}


def join(parts: dict[str, tuple[dict[str, Any], np.ndarray]]) -> pd.DataFrame:
    """Портфель: одинаковый риск на сделку, сумма по инструментам."""
    tables = [pd.DataFrame(x.T, a["days"]) for a, x in parts.values()]
    total: pd.DataFrame = pd.concat(tables).groupby(level=0).sum()
    return total


def sharpe(x: np.ndarray) -> np.ndarray:
    s: np.ndarray = np.sqrt(252) * x.mean(0) / np.maximum(x.std(0), 1e-12)
    return s


def plateau(score: np.ndarray) -> np.ndarray:
    """Средний Шарп настройки и всех соседних по трём осям."""
    cube = np.pad(score.reshape(SHAPE), 1, constant_values=np.nan)
    n, m, k = SHAPE
    near = [
        cube[i : i + n, j : j + m, q : q + k] for i, j, q in itertools.product(range(3), repeat=3)
    ]
    mean: np.ndarray = np.nanmean(np.stack(near), axis=0).ravel()
    return mean


def world(seed: int) -> tuple[float, float, float]:
    """Рынок без памяти: лучший, лучший по области и медианный Шарп того же перебора."""
    parts = {}
    for q, (name, b) in enumerate(past().items()):
        a = inputs(flat_mirror(b, np.random.default_rng([seed, q])), STEP[name], fake=True)
        parts[name] = a, sweep(a)[0]
    s = sharpe(join(parts).to_numpy())
    return float(s.max()), float(plateau(s).max()), float(np.median(s))


def superior(x: np.ndarray, base: np.ndarray | None = None) -> float:
    """Вероятность случайно получить такое преимущество лучшего варианта (SPA Хансена)."""
    v = x / x.std(0)
    if base is not None:
        v = np.delete(v - (base / base.std())[:, None], BASE, axis=1)
    n = len(v)
    mean, sd = v.mean(0), np.maximum(v.std(0), 1e-9)
    centre = np.where(mean / sd * np.sqrt(n) < -np.sqrt(2 * np.log(np.log(n))), 0, mean)
    weights = np.stack([np.bincount(i, minlength=n) for i in blocks(n, 2000)]) / n
    top = np.maximum(((weights @ v - centre) / sd).max(1), 0)
    return float((1 + (top >= (mean / sd).max()).sum()) / (len(top) + 1))


def overfit(x: np.ndarray, base: int) -> dict[str, float]:
    """12 кусков истории, все деления пополам: выбор на одной половине, проверка на другой."""
    cuts = np.array_split(np.arange(len(x)), 12)
    s1, s2 = (np.stack([(x[i] ** p).sum(0) for i in cuts]) for p in (1, 2))
    size = np.array([len(i) for i in cuts])
    worse, beaten, chosen, plain = [], [], [], []
    for pick in itertools.combinations(range(12), 6):
        got = []
        for part in (list(pick), [i for i in range(12) if i not in pick]):
            m = s1[part].sum(0) / size[part].sum()
            var = s2[part].sum(0) / size[part].sum() - m**2
            got.append(m / np.sqrt(np.maximum(var, 1e-12)) * np.sqrt(252))
        winner = int(plateau(got[0]).argmax())
        worse.append((got[1] < got[1][winner]).mean() < 0.5)
        beaten.append(got[1][winner] > got[1][base])
        chosen.append(got[1][winner])
        plain.append(got[1][base])
    return {
        "выбранный хуже медианы, % делений": float(np.mean(worse) * 100),
        "выбранный лучше SMA(200), % делений": float(np.mean(beaten) * 100),
        "Шарп выбранного на другой половине": float(np.mean(chosen)),
        "Шарп SMA(200) на другой половине": float(np.mean(plain)),
    }


def walk(x: pd.DataFrame) -> pd.DataFrame:
    """Каждые полгода выбор по прошлым трём годам, торговля следующие полгода."""
    rows = []
    for start in pd.date_range("2018-01-01", "2023-07-01", freq="6MS"):
        before = x[(x.index >= start - pd.DateOffset(years=3)) & (x.index < start)]
        ahead = x[(x.index >= start) & (x.index < start + pd.DateOffset(months=6))]
        best = int(plateau(sharpe(before.to_numpy())).argmax())
        rows.append(pd.DataFrame({"выбор": ahead[best], "SMA(200)": ahead[BASE], "номер": best}))
    return pd.concat(rows)


def main() -> None:
    parts, near, stats = {}, {}, {}
    for name, b in past().items():
        a = inputs(b, STEP[name])
        out, stats[name] = sweep(a)
        parts[name] = a, out
        near[name] = a, sweep(a, exact=1)[0]
    x = join(parts)
    with ProcessPoolExecutor() as run:
        luck = np.array(list(run.map(world, range(1, 201), chunksize=5)))
    v = x.to_numpy()
    result = {
        "daily": x,
        "exact": join(near),
        "assets": {k: pd.DataFrame(o.T, a["days"]) for k, (a, o) in parts.items()},
        "stats": stats,
        "luck": luck,
        "spa": superior(v),
        "spa_base": superior(v, v[:, BASE]),
        "overfit": overfit(v, BASE),
        "walk": walk(x),
    }
    pd.to_pickle(result, OUT / "sma_grid.pkl")
    s = sharpe(v)
    print(
        "SMA(200):",
        s[BASE],
        "выбор:",
        GRID[plateau(s).argmax()],
        "максимум:",
        GRID[s.argmax()],
        s.max(),
    )


if __name__ == "__main__":
    main()
