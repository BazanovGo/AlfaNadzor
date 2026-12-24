"""Остальные разделы отчёта PSAR: проверка на удачу, пары, жизнь фазы, фильтры, выходы, прогноз.

python PSAR/psar_extra.py all — после psar_grid.py. Отдельный расчёт: НАЗВАНИЕ [ТАЙМФРЕЙМ].
"""

import itertools
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import talib
from numba import njit
from psar_grid import FRAMES, OUT, PAIRS, book, load, plateau, scores, square, trend_of, unit
from psar_research import CORE, RULE, STEP, Asset, flat_mirror, heikin, pool, trail
from scipy import stats

from fw.features import _psar

ALL = [*CORE, "TTF", "COFFEE"]
WAYS = ["SAR 0,02 / 0,2", "Против SAR", "SAR по тренду", "Канал 50"]


def asset(frame: str, name: str) -> Asset:
    return Asset(load(frame)[name], STEP[name])


def years(x: Any) -> np.ndarray:
    return np.array([d.year for d in x.index])


def flips(side: np.ndarray) -> np.ndarray:
    out = np.append(0.0, np.where(side[1:] != side[:-1], side[1:], 0.0))
    out[1] = 0
    return out


def channel(a: Asset, n: int) -> np.ndarray:
    top = pd.Series(a.h).rolling(n).max().shift().to_numpy()
    low = pd.Series(a.l).rolling(n).min().shift().to_numpy()
    raw = np.where(a.c > top, 1.0, np.where(a.c < low, -1.0, np.nan))
    return pd.Series(raw).ffill().fillna(0).to_numpy()


def supertrend(a: Asset, n: int = 10, k: float = 3.0) -> np.ndarray:
    return bands(a.h, a.l, a.c, np.nan_to_num(talib.ATR(a.h, a.l, a.c, n), nan=1e9), k)


@njit(cache=True)
def bands(h, low, c, atr, k):  # type: ignore[no-untyped-def]
    out = np.zeros(len(c))
    up, down, side = 1e18, -1e18, 1.0
    for t in range(1, len(c)):
        middle = (h[t] + low[t]) / 2
        a, b = middle + k * atr[t], middle - k * atr[t]
        up = a if a < up or c[t - 1] > up else up
        down = b if b > down or c[t - 1] < down else down
        side = 1.0 if c[t] > up else (-1.0 if c[t] < down else side)
        out[t] = side
    return out


CONTROLS = {
    "канал 20": lambda a: channel(a, 20),
    "канал 50": lambda a: channel(a, 50),
    "канал 100": lambda a: channel(a, 100),
    "SMA(50)": lambda a: trend_of(a.c, 50),
    "SMA(200)": lambda a: trend_of(a.c, 200),
    "EMA 20 / 50": lambda a: np.nan_to_num(np.sign(talib.EMA(a.c, 20) - talib.EMA(a.c, 50))),
    "Supertrend 10 / 3": supertrend,
}


def way(a: Asset, name: str) -> np.ndarray:
    if name == WAYS[0]:
        return _psar(a.h, a.l, 0.02, 0.02, 0.2)[2]  # type: ignore[no-any-return]
    if name == WAYS[1]:
        return -_psar(a.h, a.l, 0.02, 0.02, 0.2)[2]  # type: ignore[no-any-return]
    return a.signal(RULE) if name == WAYS[2] else channel(a, 50)


def daily(a: Asset, signals: np.ndarray, costs: float = 1.0) -> tuple[pd.DataFrame, np.ndarray]:
    signals = signals.reshape(len(a.c), -1)
    out = np.zeros((int(a.code.max()) + 1, signals.shape[1]))
    sides = book(signals, a.move, a.roll, np.full(len(a.c), costs), a.code, out)
    return pd.DataFrame(out / a.scale[:, None], index=pd.Index(sorted(set(a.day)))), sides


def spread(x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    y = years(x)
    v = x.to_numpy(float)
    return scores(v[y < 2024]), scores(v[y >= 2024])


# --- 2. Что повторяет SAR


def same(frame: str) -> pd.DataFrame:
    rows = []
    for name in CORE:
        a = asset(frame, name)
        use = a.year < 2024
        level, _, side = (_psar(a.h, a.l, 0.02, 0.02, 0.2)[i] for i in (0, 1, 2))
        gap = (a.c - level) / a.atr
        n = pd.Series(a.c)
        other = {
            "канал 10 (стохастик)": talib.STOCHF(a.h, a.l, a.c, 10, 1)[0],
            "канал 20 (стохастик)": talib.STOCHF(a.h, a.l, a.c, 20, 1)[0],
            "(C − EMA(10)) / ATR": (a.c - talib.EMA(a.c, 10)) / a.atr,
            "(C − EMA(20)) / ATR": (a.c - talib.EMA(a.c, 20)) / a.atr,
            "(C − SMA(200)) / ATR": (a.c - talib.SMA(a.c, 200)) / a.atr,
            "RSI(14)": talib.RSI(a.c, 14),
            "MACD / ATR": talib.MACD(a.c)[0] / a.atr,
            "ход за 10 баров / ATR": n.diff(10).to_numpy() / a.atr,
            "Supertrend 10 / 3": supertrend(a),
            "ADX(14)": talib.ADX(a.h, a.l, a.c, 14),
            "ATR / C": a.atr / a.c,
        }
        for label, x in other.items():
            ok = use & np.isfinite(x) & np.isfinite(gap)
            centre = 50 if "стохастик" in label or "RSI" in label else 0
            agree = np.mean(np.sign(x[ok] - centre) == side[ok]) * 100
            if label in ("ADX(14)", "ATR / C"):
                agree = np.nan
            rows.append((label, frame, np.corrcoef(x[ok], gap[ok])[0, 1] ** 2, agree))
    return pd.DataFrame(rows, columns=["indicator", "tf", "r2", "agree"])


# --- 3. Ход после каждого положения SAR


def after_value(frame: str) -> pd.DataFrame:
    rows = []
    edges = np.array([-9, -5, -4, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 9])
    for seed, name in itertools.product((0, 1), CORE):
        b = load(frame)[name]
        if seed:
            b = flat_mirror(b, np.random.default_rng([3, len(b)]))
        a = Asset(b, STEP[name])
        size = unit(a)
        gap = (a.c - _psar(a.h, a.l, 0.02, 0.02, 0.2)[0]) / size
        for h in (5, 20):
            n = len(a.c) - h
            x = np.log(a.c[h:] / a.o[1 : n + 1]) / (size / a.c)[:n] / np.sqrt(h)
            zone = np.digitize(gap[:n], edges)
            for p, use in (("IS", a.year[:n] < 2024), ("после", a.year[:n] >= 2024)):
                ok = use & np.isfinite(x) & np.isfinite(gap[:n])
                centre = x[ok].mean()
                for z in range(1, len(edges)):
                    at = ok & (zone == z)
                    if at.sum():
                        middle = (edges[z - 1] + edges[z]) / 2
                        rows.append(
                            (
                                frame,
                                seed,
                                name,
                                h,
                                p,
                                middle,
                                x[at].sum() - centre * at.sum(),
                                at.sum(),
                            )
                        )
    cols = ["tf", "mirror", "asset", "h", "period", "gap", "total", "n"]
    return pd.DataFrame(rows, columns=cols)


def stretch(frame: str) -> pd.DataFrame:
    """Ход за 5 баров в сторону SAR, когда цена ушла от точки на 2–5 ATR. Ошибка — по месяцам."""
    rows = []
    for seed in (0, 1):
        parts = []
        for name in CORE:
            b = load(frame)[name]
            if seed:
                b = flat_mirror(b, np.random.default_rng([3, len(b)]))
            a = Asset(b, STEP[name])
            size, n = unit(a), len(a.c) - 5
            level, _, side = _psar(a.h, a.l, 0.02, 0.02, 0.2)[:3]
            far = np.abs((a.c - level) / size)[:n]
            raw = np.log(a.c[5:] / a.o[1 : n + 1])
            year = np.asarray(a.year)[:n]
            late = year >= 2024
            raw = raw - np.where(late, np.nanmean(raw[late]), np.nanmean(raw[~late]))
            at = (far >= 2) & (far < 5) & np.isfinite(raw)
            cost = 2 * a.percent[:n] * 100
            month = year * 12 + a.b.index.month.to_numpy()[:n]
            table = {"asset": name, "month": month, "late": late}
            table |= {
                "x": side[:n] * raw / (size / a.c)[:n] / np.sqrt(5),
                "bp": side[:n] * raw * 1e4,
            }
            parts.append(pd.DataFrame(table | {"cost": cost})[at])
        d = pd.concat(parts)
        for late_, q in d.groupby("late"):
            mean = q.x.mean()
            error = np.sqrt(((q.x - mean).groupby(q.month).sum() ** 2).sum()) / len(q)
            same_sign = int((np.sign(q.groupby("asset").x.mean()) == np.sign(mean)).sum())
            row = (frame, seed, "2024–2026" if late_ else "2015–2023", len(q), mean)
            low, high = mean - 1.96 * error, mean + 1.96 * error
            rows.append((*row, low, high, mean / error, same_sign, q.bp.mean(), q.cost.mean()))
    cols = ["tf", "mirror", "period", "n", "mean", "low", "high", "t", "assets", "bp", "cost"]
    return pd.DataFrame(rows, columns=cols)


# --- 6. Проверка на удачу


def validation(frame: str) -> dict[str, Any]:
    g = pd.read_pickle(OUT / f"grid_{frame}.pkl")["daily"]
    y = years(g)
    x = g[y < 2024].to_numpy(float)
    late = g[y >= 2024].to_numpy(float)
    first, second = scores(x), scores(late)
    best = int(first.argmax())
    n, rng = len(x), np.random.default_rng(6)
    mean, sd = x.mean(0), np.maximum(x.std(0), 1e-12)
    weights = np.zeros((1000, n), np.float32)
    for r in range(1000):
        i = (rng.integers(0, n, n // 20 + 1)[:, None] + np.arange(20)).ravel()[:n] % n
        weights[r] = np.bincount(i, minlength=n)

    def superior(v: np.ndarray) -> float:
        """SPA Хансена: вероятность случайно получить такое преимущество лучшей системы."""
        m, d = v.mean(0), np.maximum(v.std(0), 1e-12)
        centre = np.where(m / d * np.sqrt(n) < -np.sqrt(2 * np.log(np.log(n))), 0, m)
        boot = weights @ v.astype(np.float32) / n
        top = np.maximum(((boot - centre) / d).max(1), 0)
        return float((1 + (top >= (m / d).max()).sum()) / 1001)

    control = pd.read_pickle(OUT / f"candidates_{frame}.pkl")["cost1"]["все 7 контролей"]
    c = control[y < 2024].to_numpy(float)
    beta = (c @ x) / (c @ c)
    spa, spa_control = superior(x), superior(x - beta * c[:, None])
    blocks = np.array_split(np.arange(n), 12)
    s1 = np.stack([x[i].sum(0) for i in blocks])
    s2 = np.stack([(x[i] ** 2).sum(0) for i in blocks])
    size = np.array([len(i) for i in blocks])
    worse = []
    for pick in itertools.combinations(range(12), 6):
        rest = [i for i in range(12) if i not in pick]
        s = []
        for part in (list(pick), rest):
            m = s1[part].sum(0) / size[part].sum()
            s.append(m / np.sqrt(np.maximum(s2[part].sum(0) / size[part].sum() - m**2, 1e-12)))
        winner = s[0].argmax()
        worse.append((s[1] < s[1][winner]).mean() < 0.5)
    daily_sr = mean / sd
    trials = x.shape[1]
    z = stats.norm.ppf
    gamma = 0.5772
    level = daily_sr.std() * ((1 - gamma) * z(1 - 1 / trials) + gamma * z(1 - 1 / (trials * np.e)))
    w = x[:, best]
    skew, kurt = stats.skew(w), stats.kurtosis(w, fisher=False)
    top_sr = daily_sr[best]
    noise = np.sqrt(1 - skew * top_sr + (kurt - 1) / 4 * top_sr**2)
    dsr = stats.norm.cdf((top_sr - level) * np.sqrt(n - 1) / noise)
    index = pd.to_datetime(pd.Index(g.index))
    values = g.to_numpy(float)
    parts = []
    for start in pd.date_range("2018-01-01", "2026-07-01", freq="6MS"):
        past = (index >= start - pd.DateOffset(years=3)) & (index < start)
        ahead = (index >= start) & (index < start + pd.DateOffset(months=6))
        parts.append(
            pd.Series(values[ahead, int(scores(values[past]).argmax())], index=index[ahead])
        )
    walk = pd.concat(parts)
    pre = walk.index.year < 2024
    return {
        "tf": frame,
        "systems": trials,
        "spa": spa,
        "spa_control": spa_control,
        "pbo": float(np.mean(worse)),
        "dsr": float(dsr),
        "best": best,
        "first": first[best],
        "second": second[best],
        "wf_pre": float(np.sqrt(252) * walk[pre].mean() / walk[pre].std()),
        "wf_post": float(np.sqrt(252) * walk[~pre].mean() / walk[~pre].std()),
        "positive": float((first > 0).mean()),
        "positive_late": float((second > 0).mean()),
    }


def candidates(frame: str) -> dict[str, Any]:
    """Дневные ряды именованных систем и семи контрольных, до издержек, после и при двойных."""
    names = [*WAYS[:3], *CONTROLS]
    out: dict[str, Any] = {}
    parts: dict[float, list[pd.DataFrame]] = {0: [], 1: [], 2: []}
    sides = []
    for name in ALL:
        a = asset(frame, name)
        s = np.column_stack([way(a, w) for w in WAYS[:3]] + [f(a) for f in CONTROLS.values()])
        for cost, tables in parts.items():
            x, legs = daily(a, s, cost)
            tables.append(x)
        sides.append(legs / (len(x) / 252))
    for cost, tables in parts.items():
        x = pool(tables)
        x.columns = pd.Index(names)
        x["все 7 контролей"] = x[list(CONTROLS)].mean(axis=1)
        out[f"cost{cost}"] = x
    out["sides"] = dict(zip(names, np.mean(sides, axis=0), strict=True))
    out["tf"] = frame
    return out


# --- 7. Пары


def pairs(frame: str) -> dict[str, np.ndarray]:
    fast = np.round(np.geomspace(0.002, 0.1, 40), 4)
    lengths = np.unique(np.round(np.geomspace(5, 400, 40)).astype(int))
    stops = np.round(np.linspace(0.5, 10, 39), 2)
    blocks: dict[str, list[pd.DataFrame]] = {k: [] for k in ("sar", "sma", "atr", "split")}
    for name in ALL:
        a = asset(frame, name)
        side = np.column_stack([_psar(a.h, a.l, s, s, max(10 * s, 0.02))[2] for s in fast])
        n = len(fast)
        both = np.stack([np.where(side == side[:, [j]], side, 0) for j in range(n)], 2)
        blocks["sar"].append(daily(a, both.reshape(len(a.c), -1))[0])
        trend = np.column_stack([trend_of(a.c, int(k)) for k in lengths])
        both = np.stack([np.where(side == trend[:, [j]], side, 0) for j in range(len(lengths))], 2)
        blocks["sma"].append(daily(a, both.reshape(len(a.c), -1))[0])
        both = np.stack(
            [
                np.column_stack([trail(flips(side[:, i]), a.h, a.l, a.atr, k) for k in stops])
                for i in range(n)
            ],
            1,
        )
        blocks["atr"].append(daily(a, both.reshape(len(a.c), -1))[0])
        both = np.stack([in_out(side[:, i], side) for i in range(n)], 1)
        blocks["split"].append(daily(a, both.reshape(len(a.c), -1))[0])
    out = {"steps": fast, "lengths": lengths, "stops": stops}
    widths = {"sar": len(fast), "sma": len(lengths), "atr": len(stops), "split": len(fast)}
    for key, tables in blocks.items():
        for label, s in zip(("is", "late"), spread(pool(tables)), strict=True):
            out[f"{key}_{label}"] = s.reshape(len(fast), widths[key])
    return out


@njit(cache=True)
def in_out(enter, leave):  # type: ignore[no-untyped-def]
    """Вход при смене точек одного SAR, выход при смене точек другого против позиции."""
    n, k = leave.shape
    out = np.zeros((n, k), np.int8)
    for j in range(k):
        now = 0.0
        for t in range(2, n):
            if now != 0 and leave[t, j] == -now and leave[t - 1, j] == now:
                now = 0.0
            if enter[t] != enter[t - 1]:
                now = enter[t]
            out[t, j] = now
    return out


# --- 8. Жизнь фазы и 13. Память


def phases(a: Asset, step: float = 0.02, maximum: float = 0.2) -> pd.DataFrame:
    side = _psar(a.h, a.l, step, step, maximum)[2]
    at = np.flatnonzero(flips(side))
    first, last = at[:-1], at[1:]
    ok = last + 1 < len(a.c)
    first, last = first[ok], last[ok]
    way_ = side[first]
    move = np.log(a.o[last + 1] / a.o[first + 1]) * way_
    return pd.DataFrame(
        {
            "at": first,
            "year": a.year[first],
            "side": way_,
            "bars": last - first,
            "move": move / (unit(a) / a.c)[first],
        }
    ).dropna()


def life(frame: str) -> pd.DataFrame:
    rows = []
    for seed, name in itertools.product((0, 1), CORE):
        b = load(frame)[name]
        if seed:
            b = flat_mirror(b, np.random.default_rng([8, len(b)]))
        rows.append(phases(Asset(b, STEP[name])).assign(tf=frame, mirror=seed, asset=name))
    return pd.concat(rows, ignore_index=True)


def memory(frame: str) -> pd.DataFrame:
    """Помогает ли история прошлых фаз угадать следующую. Выигрыш в миллибитах на фазу."""
    rows = []
    p = life(frame)
    for seed, target in itertools.product((0, 1), ("ход", "длина")):
        q = p[p.mirror == seed].copy()
        middle = q[q.year < 2024].bars.median()
        q["win"], q["long"] = (q.move > 0).astype(int), (q.bars > middle).astype(int)
        y = q["win" if target == "ход" else "long"].to_numpy()
        code = (q.win * 2 + q.long).to_numpy()
        groups = q.asset.to_numpy()
        train = (q.year < 2024).to_numpy()
        base = y[train].mean()
        plain = np.where(y == 1, base, 1 - base)
        for order in range(1, 5):
            state = np.zeros(len(q), int)
            ok = np.ones(len(q), bool)
            for k in range(1, order + 1):
                state = state * 4 + np.append(np.zeros(k, int), code[:-k])
                ok &= np.append(np.full(k, ""), groups[:-k]) == groups
            hit = np.bincount(state[train & ok], y[train & ok], 4**order) + 20 * base
            seen = np.bincount(state[train & ok], minlength=4**order) + 20
            chance = (hit / seen)[state]
            use = ok & ~train
            gain = np.log2(np.where(y == 1, chance, 1 - chance) / plain)[use]
            rows.append((frame, target, "зеркало" if seed else "рынок", order, gain.mean() * 1000))
    return pd.DataFrame(rows, columns=["tf", "target", "kind", "order", "gain"])


# --- 9. Фильтры и искусственные ряды


def conditions(a: Asset) -> dict[str, np.ndarray]:
    """Что известно к закрытию бара. Знак: 1 — только Long, -1 — только Short, 2 — обе стороны."""
    c, h, low = a.c, a.h, a.l
    n = pd.Series(c)
    rank = (pd.Series(a.atr) / n).rolling(250).rank(pct=True).to_numpy()
    adx = talib.ADX(h, low, c, 14)
    ema = np.sign(c - talib.EMA(c, 200))
    up, _, down = talib.BBANDS(c, 20, 2, 2)
    macd, signal, _ = talib.MACD(c)
    er = (n.diff(20).abs() / n.diff().abs().rolling(20).sum()).to_numpy()
    span = pd.Series(h).rolling(14).max() - pd.Series(low).rolling(14).min()
    chop = (100 * np.log10(talib.SUM(talib.TRANGE(h, low, c), 14) / span) / np.log10(14)).to_numpy()
    top, bottom = pd.Series(h).rolling(50).max(), pd.Series(low).rolling(50).min()
    place = ((n - bottom) / (top - bottom)).to_numpy()
    rsi = talib.RSI(c, 14)
    last = pd.Series(c).groupby(a.day).last()
    known = np.append(np.nan, np.sign(last - last.rolling(20).mean()).to_numpy())[a.code]
    both = {
        "тренд: ER20 > 0,35": er > 0.35,
        "флет: ER20 < 0,15": er < 0.15,
        "ATR-перцентиль > 67": rank > 0.67,
        "ATR-перцентиль < 33": rank < 0.33,
        "ADX(14) > 25": adx > 25,
        "ADX(14) < 20": adx < 20,
        "ADX растёт": adx > np.append(np.nan, adx[:-1]),
        "внутри Боллинджера": (c < up) & (c > down),
        "Choppiness > 61,8": chop > 61.8,
        "Choppiness < 38,2": chop < 38.2,
        "вечерняя сессия": a.b.index.hour.to_numpy() >= 19,
    }
    sign = {
        "EMA(200)": ema,
        "дневная SMA(20)": known,
        "MACD": np.sign(macd - signal),
        "RSI от 50": np.sign(rsi - 50),
        "половина канала 50": np.sign(place - 0.5),
        "вчерашний ход": np.sign(n.diff(20).to_numpy()),
    }
    out = {k: np.where(v, 2.0, 0.0) for k, v in both.items()}
    for k, v in sign.items():
        out[f"по стороне: {k}"] = np.nan_to_num(v)
    return out


ENTRIES = {
    "SAR 0,02": lambda a: _psar(a.h, a.l, 0.02, 0.02, 0.2)[2],
    "SAR 0,01": lambda a: _psar(a.h, a.l, 0.01, 0.01, 0.1)[2],
    "SAR 0,005": lambda a: _psar(a.h, a.l, 0.005, 0.005, 0.05)[2],
    "SAR 0,05": lambda a: _psar(a.h, a.l, 0.05, 0.05, 0.5)[2],
    "против SAR": lambda a: -_psar(a.h, a.l, 0.02, 0.02, 0.2)[2],
    "SAR по тренду": lambda a: a.signal(RULE),
    "канал 50": lambda a: channel(a, 50),
}


def deals(a: Asset, signal: np.ndarray) -> pd.DataFrame:
    """Каждая сделка: бар сигнала, сторона, результат в дневных колебаниях, длительность, MFE, MAE."""
    gross, _, position = a.run(signal)
    change = np.flatnonzero(position != np.append(0.0, position[:-1]))
    edges = np.append(change, len(position))
    paid = np.append(0, np.cumsum(gross / a.scale[a.code]))
    points = np.append(0, np.cumsum(gross * a.percent))
    rolls = np.append(0, np.cumsum(a.roll))
    first, last = edges[:-1], edges[1:]
    keep = (position[first] != 0) & (first > 0)
    first, last = first[keep], last[keep]
    side = position[first]
    legs = 2 + 2 * (rolls[last] - rolls[np.minimum(first + 1, last)])
    net = paid[last] - paid[first] - legs / a.scale[a.code[first]]
    pct = points[last] - points[first] - legs * a.percent[first]
    best, worst = np.zeros(len(first)), np.zeros(len(first))
    for i, (f, t) in enumerate(zip(first, last, strict=True)):
        up, down = a.h[f:t].max() - a.o[f], a.o[f] - a.l[f:t].min()
        best[i], worst[i] = (up, down) if side[i] > 0 else (down, up)
    risk = unit(a)[first - 1]
    return pd.DataFrame(
        {
            "at": first - 1,
            "year": a.year[first],
            "day": a.day[first],
            "side": side,
            "net": net,
            "pct": pct,
            "bars": last - first,
            "mfe": best / risk,
            "mae": worst / risk,
        }
    )


def filters(frame: str) -> pd.DataFrame:
    """t прироста: сделки, прошедшие фильтр, против сделок, которые он отбросил."""
    store: dict[tuple[str, str, str], list[np.ndarray]] = {}
    for name in ALL:
        a = asset(frame, name)
        known = conditions(a)
        for entry, make in ENTRIES.items():
            d = deals(a, make(a))
            for label, mask in known.items():
                value = mask[d["at"]]
                keep = (value == 2) | (value == d.side)
                for period, use in (("IS", d.year < 2024), ("после", d.year >= 2024)):
                    x = np.column_stack([d.net[use], keep[use]])
                    store.setdefault((entry, label, period), []).append(x)
    rows = []
    for (entry, label, period), parts in store.items():
        x = np.concatenate(parts)
        yes, no = x[x[:, 1] == 1, 0], x[x[:, 1] == 0, 0]
        if min(len(yes), len(no)) < 30:
            rows.append((frame, entry, label, period, np.nan, np.nan, len(yes)))
            continue
        t = stats.ttest_ind(yes, no, equal_var=False).statistic
        rows.append((frame, entry, label, period, t, yes.mean(), len(yes)))
    return pd.DataFrame(rows, columns=["tf", "entry", "filter", "period", "t", "mean", "n"])


def synthetic() -> pd.DataFrame:
    """Ряды с известным устройством: на чём SAR вообще может заработать. Без издержек."""
    rows = []
    n = 30000
    for seed in range(12):
        rng = np.random.default_rng([9, seed])
        e = rng.standard_normal(n)
        vol = np.ones(n)
        for t in range(1, n):
            vol[t] = np.sqrt(0.05 + 0.1 * (e[t - 1] * vol[t - 1]) ** 2 + 0.85 * vol[t - 1] ** 2)
        plus, minus, back = np.zeros(n), np.zeros(n), np.zeros(n)
        price = 0.0
        for t in range(1, n):
            plus[t] = 0.05 * plus[t - 1] + e[t]
            minus[t] = -0.05 * minus[t - 1] + e[t]
            back[t] = -0.03 * price + e[t]
            price += back[t]
        regime = np.repeat(rng.choice([-0.15, 0, 0.15], n // 100), 100)
        made = {
            "случайное блуждание": e,
            "кластеры волатильности": e * vol,
            "автокорреляция +0,05": plus,
            "автокорреляция −0,05": minus,
            "режимы тренда": e + regime,
            "возврат к среднему": back,
        }
        for label, x in made.items():
            close = 1e4 + np.cumsum(x)
            start = np.append(1e4, close[:-1])
            extra = np.abs(rng.standard_normal((2, n))) * 0.5
            high = np.maximum(start, close) + extra[0]
            low = np.minimum(start, close) - extra[1]
            side = _psar(high, low, 0.02, 0.02, 0.2)[2]
            gain = side[:-2] * (start[2:] - start[1:-1])
            rows.append((label, seed, gain.mean() / gain.std() * np.sqrt(252 * 4)))
    return pd.DataFrame(rows, columns=["series", "seed", "sharpe"])


# --- 11. Выходы


@njit(cache=True)
def with_exits(raw, high, low, op, atr, stops, goals, hold, wait, delay):  # type: ignore[no-untyped-def]
    """Вход при смене знака raw. Выход по стопу, цели, сроку или противоположному сигналу."""
    n, k = len(raw), len(stops)
    out = np.zeros((n, k), np.int8)
    for j in range(k):
        position = entry = risk = 0.0
        since = age = 0
        fresh = np.int64(0)
        done = True
        for t in range(1, n):
            if raw[t] != raw[t - 1]:
                since, done = t, False
            if position != 0:
                if age == 0:
                    entry = op[t]
                age += 1
                gain = (high[t] - entry) if position > 0 else (entry - low[t])
                loss = (entry - low[t]) if position > 0 else (high[t] - entry)
                hit = stops[j] > 0 and loss >= stops[j] * risk
                hit = hit or (goals[j] > 0 and gain >= goals[j] * risk)
                if hit or (hold[j] > 0 and age >= hold[j]):
                    position = 0.0
                elif raw[t] != position and raw[t] != raw[t - 1]:
                    position = 0.0
            fresh = t - since
            if not done and raw[t] != 0 and fresh >= wait[j] + delay[j] and np.isfinite(atr[t]):
                position, risk, age, done = raw[t], atr[t], 0, True
            out[t, j] = position
    return out


def exits(frame: str) -> dict[str, Any]:
    """Те же входы, другой выход: 41 × 41 стоп и цель, срок 1–250 баров, задержка 0–20."""
    levels = np.arange(0, 10.01, 0.25)
    grid = np.array(list(itertools.product(levels, levels)))
    n = len(grid)
    zero = np.zeros(n)
    names = [*WAYS, *(f"случай {k}" for k in range(5))]
    parts: dict[tuple[str, str], list[pd.DataFrame]] = {}
    for q, name in enumerate(ALL):
        a = asset(frame, name)
        rng = np.random.default_rng([11, q])
        lots = [rng.choice([-1.0, 1.0], len(a.c) // 15 + 1) for _ in range(5)]
        chance = {f"случай {k}": np.repeat(x, 15)[: len(a.c)] for k, x in enumerate(lots)}
        for w in names:
            raw = chance[w] if w in chance else np.asarray(way(a, w), float)
            jobs = {
                "sltp": (grid[:, 0], grid[:, 1], zero, zero, zero),
                "hold": (zero[:250], zero[:250], np.arange(1, 251.0), zero[:250], zero[:250]),
                "delay": (zero[:21], zero[:21], zero[:21], zero[:21], np.arange(21.0)),
            }
            for key, args in jobs.items():
                for lot in np.array_split(np.arange(len(args[0])), max(1, len(args[0]) // 400)):
                    s = with_exits(raw, a.h, a.l, a.o, a.atr, *(v[lot] for v in args))
                    x = daily(a, s)[0].astype(np.float32)
                    x.columns = pd.Index(lot)
                    parts.setdefault((w, f"{key}:{lot[0]}"), []).append(x)
    out: dict[str, Any] = {"levels": levels}
    found: dict[tuple[str, str], list[np.ndarray]] = {}
    for (w, key), tables in parts.items():
        found.setdefault((w, key.split(":")[0]), []).append(np.stack(spread(pool(tables))))
    for (w, key), scores_ in found.items():
        x = np.concatenate(scores_, axis=1)
        out[w, key] = x.reshape(2, len(levels), len(levels)) if key == "sltp" else x
    for key in ("sltp", "hold", "delay"):
        out["Случайные входы", key] = np.mean([out.pop((w, key)) for w in names[4:]], axis=0)
    return out


# --- 12. Сколько в SAR информации о будущем и 17. Адаптивная модель


def features(a: Asset) -> dict[str, np.ndarray]:
    level, _, side = (_psar(a.h, a.l, 0.02, 0.02, 0.2)[i] for i in range(3))
    turn = flips(side) != 0
    index = np.arange(len(a.c))
    start = np.maximum.accumulate(np.where(turn, index, 0))
    age = np.log1p(index - start)
    gap = (a.c - level) / a.atr
    speed = pd.Series(level).diff().to_numpy() / a.atr
    many = [_psar(a.h, a.l, s, s, 10 * s) for s in (0.005, 0.01, 0.04)]
    several = np.column_stack([(a.c - m[0]) / a.atr for m in many] + [m[2] for m in many])
    done = phases(a)
    past = done.assign(end=done["at"] + done["bars"])
    move = pd.Series(past.move.to_numpy(), index=past.end).reindex(index)
    length = pd.Series(np.log(past.bars.to_numpy()), index=past.end).reindex(index)
    memory_ = [
        x.dropna().shift(k).reindex(index).ffill() for x in (move, length) for k in (0, 1, 2)
    ]
    c = pd.Series(a.c)
    log = np.log(c)
    price = [log.diff(k).to_numpy() / (a.atr / a.c) / np.sqrt(k) for k in (1, 2, 5, 10, 20, 50)]
    price += [(a.c - talib.SMA(a.c, k)) / a.atr for k in (20, 50, 200)]
    price += [np.log(talib.ATR(a.h, a.l, a.c, k) / a.atr) for k in (3, 50, 200)]
    price += [
        np.log(a.atr / a.c),
        a.b.index.hour.to_numpy(float),
        a.b.index.weekday.to_numpy(float),
    ]
    out = {
        "сторона SAR": side[:, None],
        "расстояние до SAR": gap[:, None],
        "возраст фазы": np.column_stack([age, side]),
        "скорость точек": np.column_stack([speed, side]),
        "весь SAR": np.column_stack([side, gap, age, speed]),
        "несколько SAR": several,
        "прошлые фазы": np.column_stack([*memory_, side]),
    }
    out["вся SAR-модель"] = np.column_stack(list(out.values()))
    out["только цена"] = np.column_stack(price)
    out["SAR-модель + цена"] = np.column_stack([out["вся SAR-модель"], out["только цена"]])
    return out


def targets(a: Asset, h: int = 5) -> dict[str, np.ndarray]:
    n = len(a.c)
    move = np.full(n, np.nan)
    move[: n - h - 1] = np.log(a.o[h + 1 : n] / a.o[1 : n - h])
    side = _psar(a.h, a.l, 0.02, 0.02, 0.2)[2]
    span = pd.Series(talib.TRANGE(a.h, a.l, a.c) / a.c)
    ahead = span.rolling(20).mean().shift(-20).to_numpy()
    behind = span.rolling(20).mean().to_numpy()
    c = pd.Series(a.c)
    er = (c.diff(20).abs() / c.diff().abs().rolling(20).sum()).shift(-20).to_numpy()
    out = {
        "рост\nцены": np.where(np.isfinite(move), move > 0, np.nan),
        "продолжение\nхода": np.where(np.isfinite(move), move * side > 0, np.nan),
        "рост\nволатильности": np.where(np.isfinite(ahead + behind), ahead > behind, np.nan),
        "появление\nтренда": np.where(np.isfinite(er), er > 0.3, np.nan),
    }
    return {k: v.astype(float) for k, v in out.items()}


def model(seed: int = 0) -> Any:
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.04, max_leaf_nodes=12, min_samples_leaf=200, random_state=seed
    )


def learn(x: np.ndarray, y: np.ndarray, most: int = 150_000) -> Any:
    """Обучение не больше чем на most случайных строках."""
    if len(y) > most:
        pick = np.random.default_rng(12).choice(len(y), most, replace=False)
        x, y = x[pick], y[pick]
    return model().fit(x, y)


def forecast(frame: str) -> dict[str, pd.DataFrame]:
    from sklearn.metrics import roc_auc_score

    data = [(a := asset(frame, name), features(a), targets(a)) for name in CORE]
    year = np.concatenate([a.year for a, _, _ in data])
    left = np.concatenate([np.arange(len(a.c))[::-1] for a, _, _ in data])
    day = np.concatenate([pd.to_datetime(pd.Series(a.day)).to_numpy() for a, _, _ in data])
    early = (year < 2024) & (day < np.datetime64("2023-12-01")) & (left > 25)
    rows, shares = [], []
    for goal in data[0][2]:
        y = np.concatenate([t[goal] for _, _, t in data])
        for label in data[0][1]:
            x = np.concatenate([f[label] for _, f, _ in data])
            ok = np.isfinite(y) & np.isfinite(x).all(1)
            fit = learn(x[ok & early], y[ok & early])
            for period, use in (("2024", year == 2024), ("2025–2026", year > 2024)):
                at = ok & use
                auc = roc_auc_score(y[at], fit.predict_proba(x[at])[:, 1])
                rows.append((frame, goal, label, period, auc))
            if label != "SAR-модель + цена" or goal[:4] != "рост":
                continue
            at = np.flatnonzero(ok & (year >= 2024))
            rng = np.random.default_rng(12)
            at = rng.choice(at, min(len(at), 20000), replace=False)
            full = roc_auc_score(y[at], fit.predict_proba(x[at])[:, 1])
            widths = [f.shape[1] for k, f in data[0][1].items() if k not in SKIP]
            names = [k for k in data[0][1] if k not in SKIP]
            edges = np.cumsum([0, *widths])
            for i, group in enumerate(names):
                z = x[at].copy()
                mix = rng.permutation(len(z))
                cols = slice(edges[i], edges[i + 1])
                z[:, cols] = z[mix][:, cols]
                loss = full - roc_auc_score(y[at], fit.predict_proba(z)[:, 1])
                shares.append((frame, goal.replace("\n", " "), group, loss))
    return {
        "auc": pd.DataFrame(rows, columns=["tf", "goal", "features", "period", "auc"]),
        "share": pd.DataFrame(shares, columns=["tf", "goal", "group", "loss"]),
    }


SKIP = ("вся SAR-модель", "SAR-модель + цена")


def adaptive(frame: str) -> pd.DataFrame:
    """Каждый год модель учится на прошлом и сама решает, следовать точкам SAR или идти против."""
    data = [(a := asset(frame, name), features(a), targets(a)["рост\nцены"]) for name in ALL]
    rows = []
    for label in ("вся SAR-модель", "только цена", "SAR-модель + цена"):
        chance = [np.full(len(a.c), np.nan) for a, _, _ in data]
        limits: dict[int, float] = {}
        for year in range(2018, 2027):
            xs, ys = [], []
            for a, f, y in data:
                use = (a.year < year) & np.isfinite(y) & np.isfinite(f[label]).all(1)
                use[np.flatnonzero(use)[-10:]] = False
                xs.append(f[label][use])
                ys.append(y[use])
            fit = learn(np.concatenate(xs), np.concatenate(ys))
            sample = np.concatenate(xs)[:: max(1, sum(map(len, xs)) // 50_000)]
            limits[year] = float(np.quantile(np.abs(fit.predict_proba(sample)[:, 1] - 0.5), 0.7))
            for q, (a, f, _) in enumerate(data):
                use = (a.year == year) & np.isfinite(f[label]).all(1)
                if use.any():
                    chance[q][use] = fit.predict_proba(f[label][use])[:, 1]
        for rule in ("знак", "порог 70%"):
            tables: dict[float, list[pd.DataFrame]] = {0: [], 1: []}
            for (a, _, _), p in zip(data, chance, strict=True):
                s = np.nan_to_num(np.sign(p - 0.5))
                if rule != "знак":
                    limit = pd.Series(a.year).map(limits).fillna(1).to_numpy()
                    s = np.where(np.abs(np.nan_to_num(p, nan=0.5) - 0.5) >= limit, s, 0)
                for cost, t in tables.items():
                    x = daily(a, s, cost)[0]
                    t.append(x[years(x) >= 2018])
            got = [spread(pool(t)) for t in tables.values()]
            ic = []
            for flag in (False, True):
                z = [
                    np.column_stack([p, y])[(a.year >= 2024) == flag]
                    for (a, _, y), p in zip(data, chance, strict=True)
                ]
                joined = np.concatenate(z)
                joined = joined[np.isfinite(joined).all(1)]
                ic.append(np.corrcoef(joined.T)[0, 1])
            values = [float(v[0]) for pair in got for v in pair]
            rows.append((frame, label, rule, *values, *ic))
    cols = [
        "tf",
        "model",
        "rule",
        "gross_pre",
        "gross_post",
        "net_pre",
        "net_post",
        "ic_pre",
        "ic_post",
    ]
    return pd.DataFrame(rows, columns=cols)


# --- 14. Метрики сделок


def metrics(frame: str) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(14)
    for w in WAYS:
        made = [(a := asset(frame, name), way(a, w)) for name in ALL]
        d = pd.concat([deals(a, np.asarray(s, float)) for a, s in made])
        x = pool([daily(a, np.asarray(s, float))[0] for a, s in made])[0]
        y = years(x)
        x = x * 10 / (np.sqrt(252) * x[y < 2024].std())
        for period, days, use in (
            ("2015–2023", x[y < 2024], d[d.year < 2024]),
            ("2024–2026", x[y >= 2024], d[d.year >= 2024]),
        ):
            total = days.cumsum()
            fall = np.maximum(total.cummax(), 0) - total
            under = (fall > 0).astype(int)
            longest = under.groupby((under == 0).cumsum()).sum().max()
            n = len(days)
            v = days.to_numpy()
            worst = []
            for _ in range(1000):
                i = (rng.integers(0, n, n // 20 + 1)[:, None] + np.arange(20)).ravel()[:n] % n
                s = np.cumsum(v[i])
                worst.append((np.maximum.accumulate(np.maximum(s, 0)) - s).max())
            net = np.sort(use.net.to_numpy())
            win, loss = net[net > 0], net[net <= 0]
            by_year = days.groupby(years(days)).sum()
            rows.append(
                {
                    "tf": frame,
                    "system": w,
                    "period": period,
                    "trades": len(net),
                    "year_pct": days.mean() * 252,
                    "exp": net.mean(),
                    "exp_bp": use.pct.mean() * 100,
                    "pf": win.sum() / -loss.sum(),
                    "win": len(win) / len(net) * 100,
                    "payoff": win.mean() / -loss.mean(),
                    "sharpe": np.sqrt(252) * days.mean() / days.std(),
                    "sortino": np.sqrt(252) * days.mean() / np.sqrt((np.minimum(v, 0) ** 2).mean()),
                    "dd": fall.max(),
                    "dd95": np.quantile(worst, 0.95),
                    "dd_days": int(longest),
                    "mfe": use.mfe.median(),
                    "mae": use.mae.median(),
                    "top5": net[: -max(1, int(len(net) * 0.05))].sum(),
                    "sum": net.sum(),
                    "years": f"{int((by_year > 0).sum())} из {len(by_year)}",
                }
            )
    return pd.DataFrame(rows)


# --- 16. Другие версии SAR


@njit(cache=True)
def sar_other(high, low, start, step, maximum, mode):  # type: ignore[no-untyped-def]
    """mode 0 — обычный, 1 — ускорение каждый бар, 2 — без ускорения, 3 — точка у цены входа."""
    n = len(high)
    out = np.ones(n)
    side, level, extreme, speed = 1.0, low[0], high[0], start
    for t in range(1, n):
        if (side > 0 and low[t] <= level) or (side < 0 and high[t] >= level):
            old = extreme
            side = -side
            extreme = high[t] if side > 0 else low[t]
            level = (old + extreme) / 2 if mode == 3 else old
            speed = start
            level = min(level, low[t]) if side > 0 else max(level, high[t])
        else:
            better = high[t] > extreme if side > 0 else low[t] < extreme
            if better:
                extreme = high[t] if side > 0 else low[t]
            if (better and mode != 2) or mode == 1:
                speed = min(speed + step, maximum)
        level += speed * (extreme - level)
        if side > 0:
            level = min(level, low[t], low[t - 1])
        else:
            level = max(level, high[t], high[t - 1])
        out[t] = side
    return out


@njit(cache=True)
def confirm(side, bars):  # type: ignore[no-untyped-def]
    out = np.zeros(len(side))
    now, run = 0.0, 0
    for t in range(1, len(side)):
        run = run + 1 if side[t] == side[t - 1] else 0
        if run >= bars:
            now = side[t]
        out[t] = now
    return out


def variants(frame: str) -> pd.DataFrame:
    """По каждой версии: лучшее плато 2015–2023 и что с ним стало потом. Сетка та же, 428 настроек."""
    made: dict[str, list[pd.DataFrame]] = {}
    for name in ALL:
        a = asset(frame, name)
        h, low, c, o = a.h, a.l, a.c, a.o

        def smooth(kind: Any, n: int, h: Any = h, low: Any = low) -> tuple[np.ndarray, np.ndarray]:
            x, y = kind(h, n), kind(low, n)
            return np.where(np.isfinite(x), x, h), np.where(np.isfinite(y), y, low)

        middle = (h + low) / 2
        source = {
            "обычный SAR": (h, low),
            "Heikin Ashi": heikin(o, h, low, c),
            "цена: close": (c, c),
            "цена: hl2": (middle, middle),
            "цена: hlc3": ((h + low + c) / 3,) * 2,
            "тело свечи": (np.maximum(o, c), np.minimum(o, c)),
            "EMA(3)": smooth(talib.EMA, 3),
            "EMA(5)": smooth(talib.EMA, 5),
            "EMA(10)": smooth(talib.EMA, 10),
            "EMA(20)": smooth(talib.EMA, 20),
            "WMA(5)": smooth(talib.WMA, 5),
            "SMA(5)": smooth(talib.SMA, 5),
            "KAMA(10)": smooth(talib.KAMA, 10),
        }
        lots: dict[str, list[np.ndarray]] = {}
        for s, m in PAIRS:
            for label, (x, y) in source.items():
                lots.setdefault(label, []).append(_psar(x, y, s, s, m)[2].astype(np.int8))
            base = lots["обычный SAR"][-1].astype(float)
            for k in (1, 2, 3, 5):
                lots.setdefault(f"подтверждение {k} бар.", []).append(
                    confirm(base, k).astype(np.int8)
                )
            for label, start, mode in (
                ("старт AF = 0", 0.0, 0),
                ("старт AF вдвое выше", 2 * s, 0),
                ("AF растёт каждый бар", s, 1),
                ("AF постоянный", s, 2),
                ("точка ближе к цене", s, 3),
            ):
                lots.setdefault(label, []).append(
                    sar_other(h, low, start, s, m, mode).astype(np.int8)
                )
        for label, sides in lots.items():
            made.setdefault(label, []).append(
                daily(a, np.column_stack(sides))[0].astype(np.float32)
            )
    rows = []
    for label, tables in made.items():
        maps = []
        for s in spread(pool(tables)):
            maps.append(plateau(square(np.repeat(s, 8)))[:, :, 0])
        at = np.unravel_index(np.nanargmax(maps[0]), maps[0].shape)
        middle_ = [float(np.nanmedian(m)) for m in maps]
        rows.append((frame, label, float(maps[0][at]), float(maps[1][at]), *middle_))
    return pd.DataFrame(
        rows, columns=["tf", "variant", "first", "second", "mid_first", "mid_second"]
    )


JOBS: dict[str, tuple[Any, list[str]]] = {
    "same": (same, ["M15", "H1", "H4", "D1"]),
    "value": (after_value, ["M5", "H1", "H4", "D1"]),
    "stretch": (stretch, list(FRAMES)),
    "validation": (validation, list(FRAMES)),
    "candidates": (candidates, list(FRAMES)),
    "pairs": (pairs, ["H1", "H4"]),
    "life": (life, ["M15", "H1", "H4", "D1"]),
    "memory": (memory, ["M15", "H1", "H4"]),
    "filters": (filters, ["H1", "H4"]),
    "exits": (exits, ["H1", "H4"]),
    "forecast": (forecast, ["M15", "H1", "D1"]),
    "adaptive": (adaptive, ["M15", "H1", "H4"]),
    "metrics": (metrics, list(FRAMES)),
    "variants": (variants, ["H1", "H4"]),
}


def main() -> None:
    name = sys.argv[1]
    if name == "all":
        for each in ("candidates", "synthetic", *(k for k in JOBS if k != "candidates")):
            subprocess.run([sys.executable, __file__, each], check=True)
        return
    if name == "synthetic":
        pd.to_pickle(synthetic(), OUT / "synthetic.pkl")
        return
    job, frames = JOBS[name]
    frames = sys.argv[2:] or frames
    with ProcessPoolExecutor(2) as run:
        for frame, x in zip(frames, run.map(job, frames), strict=True):
            pd.to_pickle(x, OUT / f"{name}_{frame}.pkl")
            print(name, frame, flush=True)


if __name__ == "__main__":
    main()
