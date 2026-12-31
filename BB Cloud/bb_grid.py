"""Перебор пробоя канала SMA, фильтр по длинному движению и стоп. Только 2015–2023.

python "BB Cloud/bb_grid.py" — после bb_trade.py, пишет data/bb_cloud/grid.pkl.
"""

import itertools
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import bb_core as B
import bb_trade as T
import numpy as np
import pandas as pd
from bb_answers import breakout
from bb_data import OUT, bars
from bb_events import ago
from numba import njit
from psar_research import STEP, Asset

SIZES = list(range(50, 201, 5))
LEVELS = [round(1.5 + i / 10, 1) for i in range(11)]
HOLDS = [5, 10, 15, 20, 25, 30]
STOPS = [0.0, 1.0, 2.0, 3.0, 4.0]
GRID = list(itertools.product(SIZES, LEVELS, HOLDS))
SHAPE = (len(SIZES), len(LEVELS), len(HOLDS))
YEARS = range(2018, 2024)
SHIFTS = 100
RNG = 31


@njit(cache=True)
def trade(signal, hold, stop, atr, unit, o, h, low, move, roll, code, days, cost=1.0):  # type: ignore[no-untyped-def]
    """Доход по дням в шагах и список сделок (сигнал, результат, баров, сработал ли стоп).

    Стоп — в ATR от цены входа. Если бар открылся за стопом, выход по открытию, иначе по цене стопа.
    """
    pnl = np.zeros(days)
    out = []
    n, free = len(signal), 0
    for t in range(n - hold - 2):
        side = signal[t]
        if t < free or side == 0:
            continue
        level = o[t + 1] - side * stop * atr[t] if stop > 0 else -np.inf * side
        total, bars_, hit = -cost, 0, False
        pnl[code[t + 1]] -= cost
        for i in range(t + 1, t + 1 + hold):
            if i > t + 1 and roll[i]:
                total -= 2 * cost
                pnl[code[i]] -= 2 * cost
            gone = o[i] if side * (o[i] - level) <= 0 else level
            touch = low[i] if side > 0 else h[i]
            hit = stop > 0 and side * (touch - level) <= 0
            got = side * ((gone - o[i]) / unit[i] if hit else move[i])
            total += got
            pnl[code[i]] += got
            bars_ += 1
            if hit:
                break
        last = t + bars_
        total -= cost
        pnl[code[last]] -= cost
        # После стопа бар выхода ещё не закрыт: его сигнал уже можно брать.
        free = last
        out.append((float(t), total, float(bars_), 1.0 if hit else 0.0))
    return pnl, out


class Desk:
    """Инструменты одного таймфрейма, готовые к быстрому счёту."""

    def __init__(self, frame: str, data: dict[str, pd.DataFrame] | None = None):
        data = bars(frame) if data is None else data
        self.assets = {n: Asset(b, STEP[n]) for n, b in data.items()}
        self.x = {n: b.s_close.to_numpy(float) for n, b in data.items()}
        self.args, self.risk, at = {}, {}, {}
        for n, a in self.assets.items():
            unit = a.o / a.b.open.to_numpy(float) * STEP[n]
            atr = np.nan_to_num(a.atr)
            self.args[n] = (atr, unit, a.o, a.h, a.l, a.move, a.roll, a.code, len(a.scale))
            self.risk[n] = 3 * atr[:-1] / unit[1:]
            at[n] = pd.to_datetime(pd.unique(a.day))
        self.days = at[max(at, key=lambda k: len(at[k]))]
        for v in at.values():
            self.days = self.days.union(v)
        self.at = {n: self.days.get_indexer(v) for n, v in at.items()}
        self.alive = sum(np.bincount(v, minlength=len(self.days)) for v in self.at.values())

    def channel(self, size: int) -> dict[str, np.ndarray]:
        out = {}
        for n, x in self.x.items():
            mid, own = B.line("SMA", x, None, size)
            out[n] = B.score(x, mid, B.width("A", x, mid, own, size))
        return out

    def run(
        self, sig: dict[str, np.ndarray], hold: int, stop: float = 0, cost: float = 1
    ) -> tuple[Any, Any]:
        """Дневной ряд портфеля и сделки."""
        total = np.zeros(len(self.days))
        trades = {}
        for n, s in sig.items():
            pnl, out = trade(s, hold, stop, *self.args[n], cost)
            total[self.at[n]] += pnl / self.assets[n].scale
            trades[n] = out
        return total / self.alive, trades

    def table(self, trades: dict[str, list]) -> pd.DataFrame:
        rows = []
        for n, out in trades.items():
            for t, net, length, hit in out:
                rows.append((n, int(t), net / self.risk[n][int(t)], int(length), bool(hit)))
        return pd.DataFrame(rows, columns=["asset", "signal", "r", "bars", "стоп"])


def grid(frame: str) -> tuple[np.ndarray, pd.DataFrame, pd.DatetimeIndex]:
    """Дневные ряды всех настроек и краткие характеристики."""
    desk = Desk(frame)
    days, rows = [], []
    for size in SIZES:
        z = desk.channel(size)
        for k in LEVELS:
            sig = {n: breakout(v, k) for n, v in z.items()}
            for hold in HOLDS:
                x, trades = desk.run(sig, hold)
                r = desk.table(trades).r
                days.append(x)
                rows.append(
                    (
                        size,
                        k,
                        hold,
                        len(r),
                        (r > 0).mean() * 100,
                        r.mean(),
                        T.sharpe(desk.run(sig, hold, 0, 2)[0]),
                    )
                )
    cols = [
        "период",
        "множитель",
        "выход",
        "сделок",
        "в плюсе, %",
        "средняя, R",
        "Шарп, издержки вдвое",
    ]
    return np.array(days), pd.DataFrame(rows, columns=cols), desk.days


def ratios(x: np.ndarray) -> np.ndarray:
    out: np.ndarray = x.mean(1) / x.std(1) * np.sqrt(T.YEAR)
    return out


def around(v: np.ndarray) -> np.ndarray:
    """Среднее по соседям в кубе 3 × 3 × 3: ровная область важнее отдельного пика."""
    box = np.pad(v.reshape(SHAPE), 1, constant_values=np.nan)
    parts = [np.roll(box, s, (0, 1, 2)) for s in itertools.product((-1, 0, 1), repeat=3)]
    out: np.ndarray = np.nanmean(parts, axis=0)[1:-1, 1:-1, 1:-1].ravel()
    return out


def forward(x: np.ndarray, days: pd.DatetimeIndex) -> dict[str, Any]:
    """Каждый год торгуется настройкой, выбранной только по прошлым годам."""
    year = days.year.to_numpy()
    base = GRID.index((100, 2.0, 10))
    parts: dict[str, list] = {"по соседям": [], "лучшая": [], "без подбора": [], "вся сетка": []}
    rows = []
    for y in YEARS:
        past = ratios(x[:, year < y])
        now = x[:, year == y]
        best, calm = int(past.argmax()), int(around(past).argmax())
        for key, v in (
            ("по соседям", now[calm]),
            ("лучшая", now[best]),
            ("без подбора", now[base]),
            ("вся сетка", now.mean(0)),
        ):
            parts[key].append(v)
        rank = (ratios(now) < ratios(now)[calm]).mean() * 100
        rows.append((y, *GRID[calm], *(T.sharpe(p[-1]) for p in parts.values()), rank))
    cols = ["год", "период", "множитель", "выход", *parts, "место среди всех, %"]
    return {
        "years": pd.DataFrame(rows, columns=cols),
        "total": {k: T.sharpe(np.concatenate(v)) for k, v in parts.items()},
        "days": pd.DataFrame(
            {k: np.concatenate(v) for k, v in parts.items()}, index=days[year >= YEARS[0]]
        ),
    }


def overfit(x: np.ndarray, blocks: int = 12) -> dict[str, Any]:
    """Вероятность переобучения: лучшая на одной половине кусков против медианы на другой."""
    cut = np.array_split(np.arange(x.shape[1]), blocks)
    one = np.array([x[:, c].sum(1) for c in cut])
    two = np.array([(x[:, c] ** 2).sum(1) for c in cut])
    size = np.array([len(c) for c in cut])
    place, late = [], []
    for part in itertools.combinations(range(blocks), blocks // 2):
        rest = [i for i in range(blocks) if i not in part]
        score = []
        for use in (list(part), rest):
            n = size[use].sum()
            mean = one[use].sum(0) / n
            score.append(mean / np.sqrt(two[use].sum(0) / n - mean**2) * np.sqrt(T.YEAR))
        best = score[0].argmax()
        place.append((score[1] < score[1][best]).mean())
        late.append((score[0][best], score[1][best], np.median(score[1])))
    return {"pbo": float((np.array(place) < 0.5).mean()), "late": np.array(late).mean(0)}


def lucky(job: tuple[str, int, int]) -> np.ndarray:
    """Шарп всей сетки, когда сигналы сдвинуты во времени."""
    frame, seed, count = job
    desk = Desk(frame)
    rng = np.random.default_rng((RNG, seed))
    part = rng.uniform(0.05, 0.95, count)
    out = np.empty((count, len(GRID)))
    j = 0
    for size in SIZES:
        z = desk.channel(size)
        for k in LEVELS:
            sig = {n: breakout(v, k) for n, v in z.items()}
            moved = [{n: np.roll(s, int(p * len(s))) for n, s in sig.items()} for p in part]
            for hold in HOLDS:
                for i in range(count):
                    out[i, j] = T.sharpe(desk.run(moved[i], hold)[0])
                j += 1
    return out


def describe(x: np.ndarray, d: pd.DataFrame, days: pd.DatetimeIndex) -> dict[str, Any]:
    early = days.year < 2020
    total = np.cumsum(x) / (x.std() * np.sqrt(T.YEAR)) * 10
    return {
        "сделок": len(d),
        "в плюсе, %": (d.r > 0).mean() * 100,
        "средняя, R": d.r.mean(),
        "худшая, R": d.r.min(),
        "Шарп": T.sharpe(x),
        "2015–2019": T.sharpe(x[early]),
        "2020–2023": T.sharpe(x[~early]),
        "просадка при 10%, %": (np.maximum(np.maximum.accumulate(total), 0) - total).max(),
    }


def compare(rows: list[dict], series: list[np.ndarray], base: list[int]) -> pd.DataFrame:
    """Разница Шарпа с исходным правилом: бутстреп кусками по 60 дней."""
    d = pd.DataFrame(rows)
    boot = T.resample(np.array(series).T)
    low, high, p = [], [], []
    for i, b in enumerate(base):
        q = boot[:, i] - boot[:, b]
        low.append(np.percentile(q, 2.5))
        high.append(np.percentile(q, 97.5))
        p.append(np.nan if i == b else 2 * max(min((q > 0).mean(), (q < 0).mean()), 1 / len(q)))
    d["разница"] = d["Шарп"] - d["Шарп"].iloc[base].to_numpy()
    d["от"], d["до"], d["p"] = low, high, p
    return d


def extras(frame: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Фильтр по движению 200 баров и стоп — два отдельных расчёта."""
    desk = Desk(frame)
    trend = {}
    for n, x in desk.x.items():
        log = np.log(x)
        trend[n] = np.sign(np.nan_to_num(log - ago(log, 200)))
    rows, series, base = [], [], []
    for size, rule in itertools.product(T.SIZES, T.RULES[:2]):
        sig = T.signals(frame, size)[rule]
        base += [len(rows)] * 2
        for label in ("без фильтра", "по движению"):
            s = {
                n: np.where(v == trend[n], v, 0) if label == "по движению" else v
                for n, v in sig.items()
            }
            x, trades = desk.run(s, 10)
            rows.append(
                {"ТФ": frame, "канал": size, "вход": rule, "фильтр": label}
                | describe(x, desk.table(trades), desk.days)
            )
            series.append(x)
    filters = compare(rows, series, base)
    rows, series, base = [], [], []
    sig = T.signals(frame, 100)["пробой"]
    for hold in (10, 30):
        first = len(rows)
        for stop in STOPS:
            x, trades = desk.run(sig, hold, stop)
            d = desk.table(trades)
            rows.append(
                {
                    "ТФ": frame,
                    "выход": hold,
                    "стоп, ATR": stop,
                    "по стопу, %": d["стоп"].mean() * 100,
                }
                | describe(x, d, desk.days)
                | {"Шарп, издержки вдвое": T.sharpe(desk.run(sig, hold, stop, 2)[0])}
            )
            series.append(x)
            base.append(first)
    return filters, compare(rows, series, base)


def main() -> None:
    result: dict[str, Any] = {}
    with ProcessPoolExecutor(4) as pool:
        grids = pool.map(grid, T.FRAMES)
        more = pool.map(extras, T.FRAMES)
        jobs = [(f, s, SHIFTS // 4) for f in T.FRAMES for s in range(4)]
        luck = pool.map(lucky, jobs)
        for frame, (x, table, days) in zip(T.FRAMES, grids, strict=True):
            early = days.year < 2020
            table["Шарп"] = ratios(x)
            table["2015–2019"], table["2020–2023"] = ratios(x[:, early]), ratios(x[:, ~early])
            table["Шарп с соседями"] = around(ratios(x))
            result[frame] = {
                "table": table,
                "all": {
                    "Шарп": T.sharpe(x.mean(0)),
                    "2015–2019": T.sharpe(x[:, early].mean(0)),
                    "2020–2023": T.sharpe(x[:, ~early].mean(0)),
                },
                "forward": forward(x, days),
                "overfit": overfit(x),
            }
        filters, stops = zip(*more, strict=True)
        done = list(luck)
    for i, frame in enumerate(T.FRAMES):
        fake = np.vstack(done[i * 4 : i * 4 + 4])
        real = result[frame]["table"]["Шарп"].to_numpy()
        mean, std = fake.mean(0), fake.std(0)
        top = ((fake - mean) / std).max(1)
        result[frame]["luck"] = fake.max(1)
        result[frame]["table"]["p с поправкой"] = [
            (1 + (top >= v).sum()) / (len(top) + 1) for v in (real - mean) / std
        ]
    result["filters"] = pd.concat(filters, ignore_index=True)
    result["stops"] = pd.concat(stops, ignore_index=True)
    pd.to_pickle(result, OUT / "grid.pkl")


if __name__ == "__main__":
    main()
