"""События у границ канала: что было дальше на 1–100 барах. Только 2015–2023.

python "BB Cloud/bb_events.py" ТАЙМФРЕЙМ — пишет data/bb_cloud/events_*.pkl.

Событие известно на закрытии бара, отсчёт идёт от следующего открытия. Знак события — сторона, в которую
цена уже двигалась: плюс в таблицах значит продолжение, минус — разворот.
"""

import sys
from typing import Any

import bb_core as B
import numpy as np
import pandas as pd
from bb_data import OUT, bars
from bb_scan import forward, volatility
from numba import njit
from scipy import stats

LONGEST = 100
SHOWN = [1, 5, 10, 20, 50, 100]
# Девять линий, одинаково гладких на рынке: короткий набор как SMA(20), длинный — как SMA(100).
SCALES = {"короткий": 20, "длинный": 100}
NAMES = [
    "касание границы",
    "пробой границы",
    "возврат в канал",
    "пересечение центра",
    "отскок от центра",
    "3 бара за границей",
    "движение вдоль границы",
    "сужение канала",
    "расширение канала",
    "смена наклона центра",
    "рывок ширины",
    "расхождение каналов",
    "пересечение границ",
    "смена асимметрии",
]


def first(flag: np.ndarray) -> np.ndarray:
    """Только начало каждой серии."""
    flag = np.nan_to_num(flag).astype(bool)
    out: np.ndarray = flag & ~np.append(False, flag[:-1])
    return out


def place(x: np.ndarray, size: int = 250) -> np.ndarray:
    """Место значения среди последних 250 баров, от 0 до 1."""
    rank: np.ndarray = pd.Series(x).rolling(size).rank(pct=True).to_numpy()
    return rank


def ago(x: np.ndarray, n: int = 1) -> np.ndarray:
    return np.append(np.full(n, np.nan), x[:-n])


def channel(b: pd.DataFrame, cfg: tuple, way: str, m: int) -> dict[str, np.ndarray]:
    x, v = b.s_close.to_numpy(float), b.volume.to_numpy(float)
    mid, own = B.line(cfg[0], x, v, *cfg[1:])
    sd = B.width(way, x, mid, own, m)
    return {"x": x, "mid": mid, "sd": sd, "z": B.score(x, mid, sd)}


def found(b: pd.DataFrame, a: dict, slow: dict, m: int, k: float = 2.0) -> dict[str, np.ndarray]:
    """Массив со знаком +1, −1 или 0 на каждый бар для каждого события."""
    x, mid, sd, z = a["x"], a["mid"], a["sd"], a["z"]
    high, low = b.s_high.to_numpy(float), b.s_low.to_numpy(float)
    out: dict[str, np.ndarray] = {}

    def pair(up: np.ndarray, down: np.ndarray) -> np.ndarray:
        both: np.ndarray = first(up).astype(int) - first(down).astype(int)
        return both

    # Касание — внутри бара, поэтому граница берётся с прошлого закрытия: она была известна заранее.
    top, bottom = ago(mid + k * sd), ago(mid - k * sd)
    inside = np.abs(z) < k
    out["касание границы"] = pair((high >= top) & inside, (low <= bottom) & inside)
    out["пробой границы"] = pair(z >= k, z <= -k)
    was = ago(z)
    out["возврат в канал"] = ((was >= k) & inside).astype(int) - ((was <= -k) & inside).astype(int)
    out["пересечение центра"] = ((was <= 0) & (z > 0)).astype(int) - ((was >= 0) & (z < 0)).astype(
        int
    )
    held = pd.Series(np.sign(z)).rolling(5).sum().to_numpy()
    out["отскок от центра"] = pair((held == 5) & (low <= mid), (held == -5) & (high >= mid))
    for name, level, size, need in (
        ("3 бара за границей", k, 3, 3),
        ("движение вдоль границы", 1, 10, 8),
    ):
        above = pd.Series(z >= level).rolling(size).sum().to_numpy() >= need
        below = pd.Series(z <= -level).rolling(size).sum().to_numpy() >= need
        out[name] = pair(above, below)
    band = sd / x
    rank, side = place(band), np.sign(np.nan_to_num(z)).astype(int)
    out["сужение канала"] = first(rank <= 0.1) * side
    out["расширение канала"] = first(rank >= 0.9) * side
    slope = np.sign(mid - ago(mid, 5))
    out["смена наклона центра"] = np.where(ago(slope) * slope < 0, slope, 0).astype(int)
    out["рывок ширины"] = first(place(band / ago(band, 5)) >= 0.95) * side
    gap = (mid - slow["mid"]) / slow["sd"]
    out["расхождение каналов"] = pair(gap >= 1.5, gap <= -1.5)
    over = mid + k * sd > slow["mid"] + k * slow["sd"]
    under = mid - k * sd < slow["mid"] - k * slow["sd"]
    out["пересечение границ"] = pair(over, under)
    rest = x - mid
    up = B.rolling(np.where(np.isnan(rest), np.nan, np.maximum(rest, 0) ** 2), m)
    down = B.rolling(np.where(np.isnan(rest), np.nan, np.minimum(rest, 0) ** 2), m)
    share = np.sqrt(np.maximum(up, 0)) / (np.sqrt(np.maximum(up, 0)) + np.sqrt(np.maximum(down, 0)))
    out["смена асимметрии"] = pair(share >= 0.8, share <= 0.2)
    ok = np.isfinite(z) & np.isfinite(slow["z"])
    return {n: np.where(ok, out[n], 0) for n in NAMES}


def regimes(b: pd.DataFrame) -> dict[str, np.ndarray]:
    """Состояние рынка по данным, известным на закрытии бара."""
    x = np.log(b.s_close.to_numpy(float))
    sigma = volatility(x)
    way = (x - ago(x, 200)) / (sigma * np.sqrt(200))
    trend = np.where(way > 0.7, 1, np.where(way < -0.7, -1, 0))
    rank = place(sigma, 2000)
    d = pd.Series(np.append(np.nan, np.diff(x)))
    quick = np.sqrt((d * d).rolling(20).mean()).to_numpy() / sigma
    push = np.abs(x - ago(x, 5)) / (sigma * np.sqrt(5))
    changed = pd.Series(trend != ago(trend)).rolling(20).max().to_numpy() == 1
    return {
        "тренд вверх": trend == 1,
        "тренд вниз": trend == -1,
        "боковик": trend == 0,
        "низкая волатильность": rank < 1 / 3,
        "высокая волатильность": rank > 2 / 3,
        "волатильность растёт": quick > 1.2,
        "волатильность падает": quick < 0.8,
        "импульс": push > 2,
        "смена режима": changed,
    }


@njit(cache=True)
def after(at, side, o, high, low, close, mid, sd, sigma, level):  # type: ignore[no-untyped-def]
    """Путь цены после события: лучший и худший ход, волатильность, возврат к центру и другая граница."""
    n = len(at)
    good = np.zeros((n, LONGEST), np.float32)
    bad, rough = np.zeros_like(good), np.zeros_like(good)
    back, other, peak = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n)
    for i in range(n):
        t, s = at[i], side[i]
        start, unit = o[t + 1], sigma[t] * o[t + 1]
        most = worst = square = 0.0
        for h in range(1, LONGEST + 1):
            q = t + h
            top = s * ((high[q] if s > 0 else low[q]) - start) / unit
            dip = s * ((low[q] if s > 0 else high[q]) - start) / unit
            if top > most:
                most, peak[i] = top, h
            worst = min(worst, dip)
            square += (np.log(close[q] / close[q - 1]) / sigma[t]) ** 2
            root = np.sqrt(h)
            good[i, h - 1], bad[i, h - 1] = most / root, -worst / root
            rough[i, h - 1] = np.sqrt(square / h)
            if np.isnan(back[i]) and low[q] <= mid[q - 1] <= high[q]:
                back[i] = h
            edge = mid[q - 1] - s * level * sd[q - 1]
            if np.isnan(other[i]) and s * ((low[q] if s > 0 else high[q]) - edge) <= 0:
                other[i] = h
    return good, bad, rough, back, other, peak


def cluster(values: np.ndarray, month: np.ndarray) -> np.ndarray:
    """t среднего, сделки одного месяца считаются зависимыми."""
    ok = np.isfinite(values)
    filled = np.where(ok, values, 0)
    total = np.zeros((108, values.shape[1]))
    np.add.at(total, month, filled)
    t: np.ndarray = filled.sum(0) / np.sqrt((total**2).sum(0))
    return t


def gather(frame: str, fast: tuple, slow: tuple, way: str = "A", details: bool = True) -> Any:
    """Все события одного канала на пяти инструментах."""
    m = SCALES["короткий"]
    rows: dict[str, list] = {n: [] for n in NAMES}
    base = []
    for q, (_, b) in enumerate(bars(frame).items()):
        a, c = channel(b, fast, way, m), channel(b, slow, way, SCALES["длинный"])
        h = np.arange(1, LONGEST + 1) if details else np.array(SHOWN)
        future = forward(b, h).astype(np.float32)
        month = ((b.index.year - 2015) * 12 + b.index.month - 1).to_numpy()
        sigma = volatility(np.log(a["x"]))
        price = [b[f"s_{k}"].to_numpy(float) for k in ("open", "high", "low")]
        state = np.stack(list(regimes(b).values()), axis=1)
        marks = found(b, a, c, m)
        last = len(b) - LONGEST - 1
        usable = np.isfinite(sigma) & np.isfinite(a["z"]) & (np.arange(len(b)) < last)
        if details:
            # Безусловный рынок: каждый 7-й бар, обе стороны.
            at = np.flatnonzero(usable)[::7]
            both = [
                after(at, np.full(len(at), s), *price, a["x"], a["mid"], a["sd"], sigma, 2.0)
                for s in (1, -1)
            ]
            base.append((q, at, future[at], both))
        for event, side in marks.items():
            at = np.flatnonzero((side != 0) & usable)
            s = side[at].astype(np.int64)
            path = after(at, s, *price, a["x"], a["mid"], a["sd"], sigma, 2.0) if details else None
            rows[event].append(
                (
                    q,
                    s,
                    future[at] * s[:, None],
                    month[at],
                    state[at],
                    b.index.year.to_numpy()[at],
                    path,
                )
            )
    return rows, base


def table(rows: dict, base: list) -> pd.DataFrame:
    """События × горизонт: средний ход, медиана, вероятности, путь — рядом с обычным рынком."""
    out = []
    pick = np.array(SHOWN) - 1
    usual_good, usual_bad, usual_rough = (
        np.array([np.mean([p[k][:, pick].mean(0) for p in x[3]], axis=0) for x in base])
        for k in (0, 1, 2)
    )
    usual = {
        k: np.array([np.mean([np.mean(p[k] <= h) for p in x[3] for h in [20]]) for x in base])
        for k in (3, 4)
    }
    usual_up = np.array([(x[2][:, pick] > 0).mean(0) for x in base])
    for event, parts in rows.items():
        who = np.concatenate([np.full(len(p[1]), p[0]) for p in parts])
        s, f, month, year = (np.concatenate([p[i] for p in parts]) for i in (1, 2, 3, 5))
        good, bad, rough, back, other, peak = (
            np.concatenate([p[6][i] for p in parts]) for i in range(6)
        )
        for label, use in (("обе", s != 0), ("вверх", s > 0), ("вниз", s < 0)):
            if use.sum() < 100:
                continue
            v = f[use][:, pick]
            t, early, late = cluster(v, month[use]), v[year[use] < 2020], v[year[use] >= 2020]
            up = np.where(s[use, None] > 0, usual_up[who[use]], 1 - usual_up[who[use]])
            for j, h in enumerate(SHOWN):
                x = v[:, j]
                out.append(
                    {
                        "событие": event,
                        "сторона": label,
                        "горизонт": h,
                        "событий": int(use.sum()),
                        "средний ход, σ√h": np.nanmean(x),
                        "медиана, σ√h": np.nanmedian(x),
                        "t": t[j],
                        "p": 2 * stats.norm.sf(abs(t[j])),
                        "продолжение, %": np.mean(x > 0) * 100,
                        "обычно, %": up[:, j].mean() * 100,
                        "2015–2019": np.nanmean(early[:, j]),
                        "2020–2023": np.nanmean(late[:, j]),
                        "лучший ход": good[use][:, h - 1].mean(),
                        "обычно лучший": usual_good[who[use], j].mean(),
                        "худший ход": bad[use][:, h - 1].mean(),
                        "обычно худший": usual_bad[who[use], j].mean(),
                        "волатильность": rough[use][:, h - 1].mean(),
                        "обычная волатильность": usual_rough[who[use], j].mean(),
                        "баров до лучшей точки": np.median(peak[use]),
                        "баров до центра": np.nanmedian(
                            np.where(np.isnan(back[use]), 101, back[use])
                        ),
                        "другая граница за 20, %": np.mean(other[use] <= 20) * 100,
                        "обычно другая, %": usual[4][who[use]].mean() * 100,
                    }
                )
    d = pd.DataFrame(out)
    d["p с поправкой"] = stats.false_discovery_control(d.p, method="by")
    return d


def curves(rows: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Средний ход на каждом горизонте 1–100 и его t."""
    out = {}
    for event, parts in rows.items():
        f, month = (np.concatenate([p[i] for p in parts]) for i in (2, 3))
        out[event] = np.nanmean(f, axis=0), cluster(f, month)
    return out


def by_state(rows: dict, horizon: int = 10) -> pd.DataFrame:
    out = []
    names = list(regimes(next(iter(bars("H4").values()))))
    for event, parts in rows.items():
        f = np.concatenate([p[2] for p in parts])
        f = f[:, [horizon - 1 if f.shape[1] == LONGEST else SHOWN.index(horizon)]]
        month, state = (np.concatenate([p[i] for p in parts]) for i in (3, 4))
        for j, name in enumerate(names):
            use = state[:, j]
            if use.sum() >= 100:
                t = cluster(f[use], month[use])[0]
                out.append((event, name, int(use.sum()), float(np.nanmean(f[use])), float(t)))
    return pd.DataFrame(out, columns=["событие", "режим", "событий", "ход, σ√h", "t"])


def by_asset(rows: dict) -> pd.DataFrame:
    out = []
    for event, parts in rows.items():
        for (_, _, f, month, *_), name in zip(parts, bars("H4"), strict=True):
            v = f[:, [h - 1 for h in SHOWN]]
            t = cluster(v, month)
            out += [
                (event, name, h, len(v), np.nanmean(v[:, j]), t[j]) for j, h in enumerate(SHOWN)
            ]
    return pd.DataFrame(
        out, columns=["событие", "инструмент", "горизонт", "событий", "ход, σ√h", "t"]
    )


def main() -> None:
    frame = sys.argv[1]
    rows, base = gather(frame, ("SMA", 20), ("SMA", 100))
    result = {
        "table": table(rows, base),
        "curves": curves(rows),
        "state": {h: by_state(rows, h) for h in (1, 10, 50)},
        "asset": by_asset(rows),
    }
    # Те же события на линиях, одинаково гладких на этом таймфрейме.
    from bb_lines import equal, noise_of

    data = bars(frame)
    sets = [equal(noise_of("SMA", (n,), data), data) for n in SCALES.values()]
    lines, states = [], []
    for name in sets[0]:
        if name == "PWMA 500":
            continue
        for way in ("A", "C", "D"):
            got, _ = gather(
                frame, (name, *sets[0][name]), (name, *sets[1][name]), way, details=False
            )
            for event, parts in got.items():
                f, month = (np.concatenate([p[i] for p in parts]) for i in (2, 3))
                t = cluster(f, month)
                lines += [
                    (name, way, event, h, len(f), np.nanmean(f[:, j]), t[j])
                    for j, h in enumerate(SHOWN)
                ]
            if way == "A":
                states.append(by_state(got).assign(линия=name))
    names = ["линия", "ширина", "событие", "горизонт", "событий", "ход, σ√h", "t"]
    result["lines"] = pd.DataFrame(lines, columns=names)
    result["line_state"] = pd.concat(states, ignore_index=True)
    result["equal"] = sets
    pd.to_pickle(result, OUT / f"events_{frame}.pkl")
    print(frame, "готово", flush=True)


if __name__ == "__main__":
    main()
