"""Журналы сделок «SAR по тренду» и SMA(200) на H4 и характеристики систем по Ральфу Винсу.

python PSAR/h4_trades.py — после psar_grid.py bars. Расчёт пишет в data/psar_h4,
журналы сделок — в notebooks/PSAR_H4/trades и notebooks/SMA_H4/trades.
"""

from typing import Any

import numpy as np
import pandas as pd
import talib
from psar_extra import ALL, asset
from psar_research import HERE, RULE, STEP, Asset
from scipy import optimize, stats

from fw.features import _psar
from fw.research.patterns import corr, vince_z

OUT = HERE.parent / "data/psar_h4"
TEAM = ["BR", "NG", "GOLD", "Si", "MXI"]
WORST = 0.2
PARTS = {"2015–2023": (2015, 2023), "2024–2026": (2024, 2026), "вся история": (2015, 2026)}
RNG = 17
SMA: tuple = ("sma", 0, 0, 200, 0)
# Правило, имя файлов расчёта, папка журнала, название и раздел в README.
SYSTEMS: dict[str, tuple[tuple, str, str, str, str]] = {
    "SAR": (RULE, "", "PSAR_H4", "SAR по тренду", "часть-2-разбор-стратегии-sar-по-тренду-на-h4"),
    "SMA": (SMA, "sma_", "SMA_H4", "SMA(200) без SAR", "часть-3-sma200-без-sar-нужен-ли-здесь-sar"),
}


def journal(name: str, rule: tuple = RULE) -> pd.DataFrame:
    """Все сделки инструмента: фактические цены, контракты, издержки, путь цены, условия входа."""
    a = asset("H4", name)
    b, step = a.b, STEP[name]
    gross, _, position = a.run(a.signal(rule))
    change = np.flatnonzero(position != np.append(0.0, position[:-1]))
    edges = np.append(change, len(position))
    known = conditions(a)
    opens, old = b.open.to_numpy(float), b.old_open.to_numpy(float)
    factor = b.s_open.to_numpy(float) / opens
    rows = []
    for first, last in zip(edges[:-1], edges[1:], strict=True):
        side = position[first]
        if side == 0 or first == 0:
            continue
        rolls = int(a.roll[first + 1 : last + 1].sum())
        points = float(gross[first:last].sum())
        out = old[last] if a.roll[last] else opens[last]
        start = opens[first]
        # Стоп 3 ATR в ценах контракта, известный в момент сигнала.
        risk = 3 * a.atr[first - 1] / factor[first] / step
        path = side * np.cumsum(a.move[first:last])
        up = side * (a.h[first:last] - a.o[first]) / factor[first] / step
        down = side * (a.l[first:last] - a.o[first]) / factor[first] / step
        # Переход в день выхода не оплачивается дважды: позиция закрыта в старом контракте.
        paid = 2 + 2 * int(a.roll[first + 1 : last].sum())
        net = points - paid
        row: dict[str, Any] = {
            "asset": name,
            "entry": b.index[first],
            "exit": b.index[last],
            "side": int(side),
            "contract": b.secid.iloc[first],
            "contract_out": b.secid.iloc[last - 1],
            "price_in": start,
            "price_out": out,
            "rolls": rolls - int(a.roll[last]),
            "reason": "конец данных"
            if last >= len(b) - 2
            else ("разворот" if position[last] == -side else "стоп"),
            "bars": int(last - first),
            "gross": points,
            "cost": paid,
            "net": net,
            "pct": net * step / start * 100,
            "r": net / risk,
            "risk_pct": risk * step / start * 100,
            "mfe": float(np.maximum(up, down).max() / risk),
            "mae": float(-np.minimum(up, down).min() / risk),
            "after5": float(path[min(4, len(path) - 1)] / risk),
        }
        rows.append(row | {k: v[first - 1] for k, v in known.items()})
    d = pd.DataFrame(rows)
    d["year"] = d.entry.dt.year
    d["hour"] = d.entry.dt.hour
    d["weekday"] = d.entry.dt.weekday
    # История сделок, известная к моменту входа.
    d["прошлая сделка, R"] = d.r.shift()
    d["убытков подряд перед входом"] = streak(d.r.to_numpy())
    d["пауза после прошлой сделки, дней"] = (d.entry - d.exit.shift()).dt.total_seconds() / 86400
    total = d.r.cumsum()
    d["просадка перед входом, R"] = (np.maximum(total.cummax(), 0) - total).shift()
    d["длина прошлой сделки, баров"] = d.bars.shift()
    d["прошлая в ту же сторону"] = (
        (d.side == d.side.shift()).astype(float).where(d.side.shift().notna())
    )
    d["Long"] = (d.side > 0).astype(float)
    d["вечер (вход с 16:00)"] = (d.hour >= 16).astype(float)
    d["час входа"], d["день недели"] = d.hour.astype(float), d.weekday.astype(float)
    for k in ("расстояние до SMA(200), ATR", "наклон SMA(200), ATR", "ход за 20 баров, ATR"):
        d[k] *= d.side
    return d


def streak(r: np.ndarray) -> np.ndarray:
    out, now = np.zeros(len(r)), 0
    for i, v in enumerate(r):
        out[i] = now
        now = 0 if v > 0 else now + 1
    return out


def conditions(a: Asset) -> dict[str, np.ndarray]:
    """Что было известно на закрытии сигнального бара."""
    c, atr = a.c, a.atr
    average = talib.SMA(c, 200)
    side = _psar(a.h, a.l, RULE[1], RULE[1], RULE[2])[2]
    phase = np.zeros(len(c))
    ended = np.zeros(len(c))
    for t in range(1, len(c)):
        new = side[t] != side[t - 1]
        phase[t] = 0 if new else phase[t - 1] + 1
        ended[t] = phase[t - 1] + 1 if new else ended[t - 1]
    log = pd.Series(np.log(c))
    path = log.diff().abs().rolling(50).sum()
    return {
        "расстояние до SMA(200), ATR": (c - average) / atr,
        "наклон SMA(200), ATR": (average - np.roll(average, 20)) / atr,
        "ход за 20 баров, ATR": (c - np.roll(c, 20)) / atr,
        "ADX(14)": talib.ADX(a.h, a.l, c, 14),
        "ровность хода за 50 баров": (log.diff(50).abs() / path).to_numpy(),
        "волатильность: место за 250 баров": (
            pd.Series(atr / c).rolling(250).rank(pct=True)
        ).to_numpy(),
        "волатильность: ATR(14) / ATR(100)": atr / talib.ATR(a.h, a.l, c, 100),
        "длина прошлой фазы SAR, баров": ended,
        "размах сигнального бара, ATR": (a.h - a.l) / atr,
    }


FEATURES = [
    "Long",
    "час входа",
    "вечер (вход с 16:00)",
    "день недели",
    "расстояние до SMA(200), ATR",
    "наклон SMA(200), ATR",
    "ход за 20 баров, ATR",
    "ADX(14)",
    "ровность хода за 50 баров",
    "волатильность: место за 250 баров",
    "волатильность: ATR(14) / ATR(100)",
    "длина прошлой фазы SAR, баров",
    "размах сигнального бара, ATR",
    "прошлая сделка, R",
    "убытков подряд перед входом",
    "просадка перед входом, R",
    "пауза после прошлой сделки, дней",
    "длина прошлой сделки, баров",
    "прошлая в ту же сторону",
]


# --- Оптимальное f


def growth(x: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Среднее геометрическое HPR = 1 + f · сделка / |худшая сделка| для каждого f."""
    h = 1 + np.outer(np.asarray(f, float), x / -x.min())
    with np.errstate(divide="ignore"):
        g: np.ndarray = np.exp(np.log(np.maximum(h, 0)).mean(1))
    return g


def best_f(x: np.ndarray) -> float:
    if x.mean() <= 0:
        return 0.0
    if x.min() >= 0:
        return 1.0
    y = x / -x.min()
    # Логарифм роста вогнут по f, поэтому максимум один: ищем ноль производной.
    slope = lambda f: float((y / (1 + f * y)).mean())  # noqa: E731
    return float(optimize.brentq(slope, 0, 1 - 1e-9)) if slope(1 - 1e-9) < 0 else 1.0


def normal_f(x: np.ndarray) -> float:
    """Параметрическое f Винса: сделки заменены нормальным распределением в пределах трёх сигм."""
    z = np.linspace(-3, 3, 241)
    p = stats.norm.pdf(z)
    p /= p.sum()
    v = x.mean() + z * x.std()
    if x.mean() <= 0 or v.min() >= 0:
        return 0.0
    y = v / -v.min()
    slope = lambda f: float((p * y / (1 + f * y)).sum())  # noqa: E731
    return float(optimize.brentq(slope, 0, 1 - 1e-9))


def fall(h: np.ndarray) -> np.ndarray:
    """Худшая просадка капитала, доля. h — множители сделок, последняя ось — время."""
    w = np.cumprod(h, axis=-1)
    top = np.maximum(np.maximum.accumulate(w, axis=-1), 1)
    out: np.ndarray = (1 - w / top).max(-1)
    return out


def safe_f(
    x: np.ndarray, trades: int, limit: float = 0.2, chance: float = 0.1, draws: int = 4000
) -> float:
    """Наибольшее f, при котором просадка больше limit случается не чаще чем в chance случаев."""
    if x.mean() <= 0 or x.min() >= 0:
        return 0.0
    y = x / -x.min()
    pick = y[np.random.default_rng(RNG).integers(0, len(y), (draws, trades))]
    low, high = 0.0, 1.0
    for _ in range(16):
        f = (low + high) / 2
        if (fall(1 + f * pick) > limit).mean() > chance:
            high = f
        else:
            low = f
    return low


def longest(flag: np.ndarray) -> int:
    best = now = 0
    for v in flag:
        now = now + 1 if v else 0
        best = max(best, now)
    return best


def vince(d: pd.DataFrame, column: str = "pct") -> dict[str, float]:
    """Характеристики системы по Винсу. Сделка — в процентах цены входа или в R."""
    x = d[column].to_numpy(float)
    n = len(x)
    win, loss = x[x > 0], x[x <= 0]
    p, payoff = len(win) / n, win.mean() / -loss.mean()
    f = best_f(x)
    h = 1 + f * x / -x.min()
    ahpr, sd = h.mean(), h.std()
    g = float(np.exp(np.log(h).mean()))
    unit = -x.min() / f if f else np.nan
    gat = (g - 1) * unit if f else np.nan
    span = max((d.exit.max() - d.entry.min()).days / 365.25, 0.1)
    rng = np.random.default_rng(RNG)
    again = [x[rng.integers(0, n, n)] for _ in range(2000)]
    means = np.array([v.mean() for v in again])
    fs = np.array([best_f(v) for v in again])
    kelly = max(((payoff + 1) * p - 1) / payoff, 0)
    total = x.cumsum()
    return {
        "сделок": n,
        "сделок в год": n / span,
        "прибыльных, %": p * 100,
        "средняя прибыль": win.mean(),
        "средний убыток": loss.mean(),
        "прибыль / убыток": payoff,
        "лучшая сделка": x.max(),
        "худшая сделка": x.min(),
        "фактор прибыли": win.sum() / -loss.sum(),
        "математическое ожидание": x.mean(),
        "ожидание, R": d.r.mean(),
        "ожидание, шагов цены": d.net.mean(),
        "ожидание: нижняя граница 95%": np.percentile(means, 2.5),
        "ожидание: верхняя граница 95%": np.percentile(means, 97.5),
        "вероятность ожидания > 0, %": (means > 0).mean() * 100,
        "ожидание на единицу риска (1 + B)·P − 1": (1 + payoff) * p - 1,
        "стандартное отклонение": x.std(ddof=1),
        "асимметрия": stats.skew(x),
        "эксцесс": stats.kurtosis(x),
        "прибылей подряд, максимум": longest(x > 0),
        "убытков подряд, максимум": longest(x <= 0),
        "просадка без реинвестирования": float(
            (np.maximum(np.maximum.accumulate(total), 0) - total).max()
        ),
        "без лучшей сделки: ожидание": np.sort(x)[:-1].mean(),
        "доля Келли": kelly,
        "оптимальное f": f,
        "f: нижняя граница 95%": np.percentile(fs, 2.5),
        "f: верхняя граница 95%": np.percentile(fs, 97.5),
        "f по нормальному распределению": normal_f(x),
        "f$: капитал на 100 денег позиции": unit if column == "pct" else np.nan,
        "плечо при оптимальном f": f / -x.min() * (100 if column == "pct" else 1),
        "AHPR": ahpr,
        "SD HPR": sd,
        "среднее геометрическое G": g,
        "EGM = √(AHPR² − SD²)": float(np.sqrt(max(ahpr**2 - sd**2, 0))),
        "TWR": g**n,
        "GAT: средняя геометрическая сделка": gat,
        "порог перехода к реинвестированию T": x.mean() / gat * unit if f else np.nan,
        "сделок до удвоения": np.log(2) / np.log(g) if g > 1 else np.nan,
        "просадка при оптимальном f, %": float(fall(h)) * 100,
        "f при риске просадки 20% не выше 10%": safe_f(x, max(int(round(3 * n / span)), 10)),
    }


# --- Зависимость сделок


def turning(x: np.ndarray) -> tuple[float, float]:
    """Тест точек поворота: Z и число поворотов."""
    n = len(x)
    a, b, c = x[:-2], x[1:-1], x[2:]
    k = float((((b > a) & (b > c)) | ((b < a) & (b < c))).sum())
    return (k - 2 * (n - 2) / 3) / np.sqrt((16 * n - 29) / 90), k


def shuffle_p(x: np.ndarray, value: Any, draws: int = 4000) -> float:
    """Двусторонняя вероятность получить такую же зависимость при случайном порядке сделок."""
    rng = np.random.default_rng(RNG)
    real = value(x)
    worlds = np.array([value(rng.permutation(x)) for _ in range(draws)])
    middle = worlds.mean()
    return float((1 + (np.abs(worlds - middle) >= abs(real - middle) - 1e-12).sum()) / (draws + 1))


def dependence(d: pd.DataFrame) -> dict[str, float]:
    x = d.r.to_numpy(float)
    n = len(x)
    if n < 30:
        return {"сделок": n}
    wins = x > 0
    count = int(wins.sum())
    z = vince_z(x)
    z = np.nan if z is None else z
    ranks = stats.rankdata(x)
    tz, _ = turning(x)
    size = lambda v: corr(np.abs(v), 1)  # noqa: E731
    runs = lambda v: float(np.count_nonzero((v[1:] > 0) != (v[:-1] > 0)))  # noqa: E731
    return {
        "сделок": n,
        "серий": 1 + int(np.count_nonzero(wins[1:] != wins[:-1])),
        "серий ожидалось": 1 + 2 * count * (n - count) / n,
        "Z": z,
        "доверие Z, %": (2 * stats.norm.cdf(abs(z)) - 1) * 100,
        "p серий": shuffle_p(x, runs),
        "корреляция соседних": corr(x, 1),
        "p корреляции": shuffle_p(x, lambda v: corr(v, 1)),
        "корреляция рангов": corr(ranks, 1),
        "p рангов": shuffle_p(ranks, lambda v: corr(v, 1)),
        "корреляция размеров": size(x),
        "p размеров": shuffle_p(x, size),
        "Z точек поворота": tz,
        "p точек поворота": float(2 * stats.norm.sf(abs(tz))),
        "убытков подряд": longest(~wins),
        "убытков подряд ожидалось": float(
            np.mean(
                [longest(np.random.default_rng([RNG, k]).permutation(~wins)) for k in range(1000)]
            )
        ),
    }


def by(p: np.ndarray) -> np.ndarray:
    """Поправка Бенджамини–Йекутиели на число проверок."""
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    out[ok] = stats.false_discovery_control(p[ok], method="by")
    return out


def patterns(d: pd.DataFrame, draws: int = 4000) -> pd.DataFrame:
    """Связь результата сделки с условиями до входа: Спирмен внутри инструмента и общий.

    Случайный порядок перемешивает результаты только внутри одного инструмента.
    """
    rng = np.random.default_rng(RNG)
    early = d[d.year < 2024]
    names = [n for n in ALL if (early.asset == n).sum() >= 50]
    rows = []
    for feature in FEATURES:
        sums, weight = np.zeros(draws + 1), 0
        signs = []
        for name in names:
            x = early.loc[early.asset == name, [feature, "r"]].dropna()
            a, b = (stats.rankdata(x[c]) for c in (feature, "r"))
            if np.ptp(a) == 0:
                continue
            a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
            n = len(a)
            order = np.argsort(rng.random((draws, n)), axis=1)
            all_ = np.append(a @ b / n, b[order] @ a / n)
            p = (1 + (np.abs(all_[1:]) >= abs(all_[0]) - 1e-12).sum()) / (draws + 1)
            rows.append((feature, name, n, all_[0], p))
            sums += all_ * n
            weight += n
            signs.append(np.sign(all_[0]))
        p = (1 + (np.abs(sums[1:]) >= abs(sums[0]) - 1e-12).sum()) / (draws + 1)
        rows.append((feature, "все вместе", weight, sums[0] / weight, p))
    out = pd.DataFrame(rows, columns=["условие", "инструмент", "сделок", "связь", "p"])
    out["p с поправкой"] = by(out.p.to_numpy())
    return out


def path_table(d: pd.DataFrame) -> pd.DataFrame:
    """Что говорит начало сделки о её остатке. Для сделок длиннее 5 баров."""
    x = d[(d.year < 2024) & (d.bars > 5)]
    rest = x.r - x.after5
    zone = pd.cut(x.after5, [-9, -0.5, -0.25, 0, 0.25, 0.5, 99])
    names = ["хуже −0,5 R", "−0,5 … −0,25", "−0,25 … 0", "0 … 0,25", "0,25 … 0,5", "лучше 0,5 R"]
    g = pd.DataFrame({"z": zone.cat.rename_categories(names), "rest": rest, "win": x.r > 0})
    g = g.groupby("z", observed=True).agg(
        n=("rest", "size"), win=("win", "mean"), rest=("rest", "mean"), sd=("rest", "std")
    )
    g["t"] = g["rest"] / g["sd"] * np.sqrt(g["n"])
    g["win"] *= 100
    return g.drop(columns="sd").reset_index()


def monthly(d: pd.DataFrame, column: str = "pct") -> pd.DataFrame:
    """Результат закрытых за месяц сделок по инструментам."""
    month = d.exit.dt.tz_localize(None).dt.to_period("M")
    out = d.pivot_table(index=month, columns="asset", values=column, aggfunc="sum")
    first = {n: month[d.asset == n].min() for n in ALL}
    out = out.reindex(pd.period_range(month.min(), month.max(), freq="M"))[list(ALL)].fillna(0.0)
    for n, start in first.items():
        out.loc[out.index < start, n] = np.nan
    return out


def forward(d: pd.DataFrame, share: float = 1.0) -> pd.DataFrame:
    """f и худшая сделка взяты из 2015–2023, капитал растёт или падает на сделках 2024–2026."""
    rows = []
    for name in ALL:
        x = d[d.asset == name]
        a, b = (x[u].pct.to_numpy() for u in (x.year < 2024, x.year >= 2024))
        if len(a) < 50:
            continue
        f, worst = best_f(a) * share, -a.min()
        h = np.maximum(1 + f * b / worst, 0)
        own = best_f(b)
        rows.append(
            (
                name,
                f,
                worst,
                -b.min(),
                f / worst * 100,
                h.prod(),
                fall(h) * 100,
                own / -b.min() * 100,
            )
        )
    cols = [
        "инструмент",
        "f",
        "худший убыток тогда, %",
        "худший убыток потом, %",
        "плечо",
    ]
    return pd.DataFrame(
        rows, columns=[*cols, "TWR потом", "просадка потом, %", "лучшее плечо потом"]
    )


def joint(m: pd.DataFrame, names: list[str]) -> np.ndarray:
    """Совместные плечи инструментов, при которых капитал растёт быстрее всего (по месяцам)."""
    x = m[names].dropna().to_numpy() / 100

    def loss(w: np.ndarray) -> float:
        h = 1 + x @ w
        return 1e3 - 1e3 * h.min() if h.min() <= 1e-6 else float(-np.log(h).mean())

    best = min(
        (
            optimize.minimize(
                loss, np.full(len(names), k), bounds=[(0, 60)] * len(names), method="Powell"
            )
            for k in (0.3, 1.0, 2.0)
        ),
        key=lambda r: r.fun,
    )
    out: np.ndarray = best.x
    return out


NAMES = {
    "entry": "вход",
    "exit": "выход",
    "side": "сторона",
    "contract": "контракт входа",
    "contract_out": "контракт выхода",
    "price_in": "цена входа",
    "price_out": "цена выхода",
    "rolls": "переходов между контрактами",
    "reason": "причина выхода",
    "bars": "баров H4",
    "gross": "результат до издержек, шагов",
    "cost": "издержки, шагов",
    "net": "результат, шагов",
    "pct": "результат, % цены",
    "r": "результат, R",
    "risk_pct": "стоп при входе, % цены",
    "mfe": "лучший ход, R",
    "mae": "худший ход, R",
}


def summary(d: pd.DataFrame, period: str, column: str = "pct") -> pd.DataFrame:
    low, high = PARTS[period]
    lots = {n: d[(d.asset == n) & d.year.between(low, high)] for n in ALL}
    return pd.DataFrame({n: vince(x, column) for n, x in lots.items() if len(x) >= 15})


def tests(d: pd.DataFrame, period: str) -> pd.DataFrame:
    low, high = PARTS[period]
    lots = {n: d[(d.asset == n) & d.year.between(low, high)] for n in ALL}
    return pd.DataFrame({n: dependence(x) for n, x in lots.items() if len(x) >= 30})


# --- Размер позиции под допустимую просадку


def daily(d: pd.DataFrame, rule: tuple = RULE) -> pd.DataFrame:
    """Результат каждого дня в R, вместе с открытыми сделками. Сумма равна сумме сделок."""
    out = {}
    for name in ALL:
        a, x = asset("H4", name), d[d.asset == name]
        gross = a.run(a.signal(rule))[0]
        index = a.b.index
        r = np.zeros(len(index))
        begin, end = index.get_indexer(x.entry), index.get_indexer(x.exit)
        for i, j, t in zip(begin, end, x.itertuples(), strict=True):
            v = gross[i:j].copy()
            v[0] -= 1
            v[-1] -= t.cost - 1
            r[i:j] += v / (t.risk_pct / 100 * t.price_in / STEP[name])
        s = pd.Series(r, index.tz_localize(None).normalize()).groupby(level=0).sum()
        if abs(s.sum() - x.r.sum()) > 1e-6:
            raise ValueError(name)
        out[name] = s
    return pd.DataFrame(out)


def shared() -> pd.DataFrame:
    """Результат SMA(200) по дням: бары, когда правило с SAR тоже в рынке, и бары без него.

    Прибыль до издержек, в обычных дневных колебаниях инструмента.
    """
    rows = []
    for name in TEAM:
        a = asset("H4", name)
        sar, (gross, _, sma) = a.run(a.signal(RULE))[2], a.run(a.signal(SMA))
        value = gross / a.scale[a.code]
        both, alone = (sar == sma) & (sma != 0), (sar == 0) & (sma != 0)
        rows.append(
            pd.DataFrame(
                {
                    "day": a.day,
                    "year": a.year,
                    "asset": name,
                    "both": np.where(both, value, 0),
                    "both_bars": both,
                    "alone": np.where(alone, value, 0),
                    "alone_bars": alone,
                }
            )[np.isfinite(value)]
        )
    return pd.concat(rows)


def blocks(n: int, draws: int = 4000, block: int = 20) -> np.ndarray:
    start = np.random.default_rng(RNG).integers(0, n, (draws, n // block + 1))
    at: np.ndarray = (start[:, :, None] + np.arange(block)) % n
    return at.reshape(draws, -1)[:, :n]


def together(days: pd.DataFrame, names: list[str]) -> pd.Series:
    """Все инструменты с одинаковым риском на сделку."""
    total: pd.Series = days[names].dropna(how="all").fillna(0).sum(axis=1)
    return total


def worlds(s: pd.Series, draws: int = 4000, years: int = 3, block: int = 20) -> np.ndarray:
    """Случайные трёхлетия из кусков истории по 20 дней."""
    v = s.to_numpy()
    size = 252 * years
    start = np.random.default_rng(RNG).integers(0, len(v), (draws, size // block + 1))
    at = (start[:, :, None] + np.arange(block)) % len(v)
    out: np.ndarray = v[at.reshape(draws, -1)[:, :size]]
    return out


def allowed(s: pd.Series, limit: float = WORST, chance: float = 0.1) -> float:
    """Наибольший риск на сделку, при котором просадка глубже limit бывает не чаще chance."""
    many = worlds(s)
    low, high = 0.0, 0.3
    for _ in range(14):
        risk = (low + high) / 2
        if (fall(np.maximum(1 + risk * many, 0)) > limit).mean() > chance:
            high = risk
        else:
            low = risk
    return low


def outcome(s: pd.Series, risk: float) -> tuple[float, float, float]:
    """Во сколько раз вырос капитал, процент в год и худшая просадка."""
    h = 1 + risk * s.to_numpy()
    span = (s.index[-1] - s.index[0]).days / 365.25
    grown = float(h.prod())
    return grown, (grown ** (1 / span) - 1) * 100, float(fall(h)) * 100


def split(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    s = s.dropna()
    return s[s.index.year < 2024], s[s.index.year >= 2024]


def journals(d: pd.DataFrame, system: str = "SAR") -> None:
    """CSV и страница со всеми сделками каждого инструмента."""
    _, _, place, label, anchor = SYSTEMS[system]
    folder = HERE.parent / "notebooks" / place / "trades"
    back = f"[← К исследованию](../../../PSAR/README.md#{anchor})"
    folder.mkdir(parents=True, exist_ok=True)
    comma = lambda v, k: f"{v:.{k}f}".replace(".", ",").replace("-", "−")  # noqa: E731
    lines = [
        f"# Все сделки «{label}» на H4",
        "",
        "| Инструмент | Сделок | Первая | Последняя | Файлы |",
    ]
    lines.append("|---|---|---|---|---|")
    for name in ALL:
        x = d[d.asset == name].reset_index(drop=True)
        t = x[list(NAMES)].rename(columns=NAMES)
        t["вход"], t["выход"] = (t[c].dt.strftime("%Y-%m-%d %H:%M") for c in ("вход", "выход"))
        t["сторона"] = t["сторона"].map({1: "Long", -1: "Short"})
        t.insert(0, "№", range(1, len(t) + 1))
        for c in ("цена входа", "цена выхода"):
            t[c] = t[c].map("{:.10g}".format)
        t.round(4).to_csv(folder / f"{name}.csv", index=False, encoding="utf-8")
        page = [f"# {name}: все сделки «{label}» на H4", ""]
        page.append(f"{back} · [CSV со всеми столбцами]({name}.csv)")
        page += [
            "",
            "Время московское. Цены — фактические цены контракта. R — результат, делённый на",
        ]
        page[-1] += (
            " 3 ATR(14) при входе. Издержки учтены: один шаг цены на сторону. Стрелка в столбце контракта — позицию перенесли в следующий контракт; разница цен между контрактами в результат не входит."
        )
        page += [
            "",
            "| № | Сторона | Контракт | Вход | Цена | Выход | Цена | Баров | % цены | R | Выход по |",
        ]
        page.append("|--:|---|---|---|--:|---|--:|--:|--:|--:|---|")
        for v in t.to_dict("records"):
            contract = v["контракт входа"].split("_")[0]
            if v["контракт выхода"] != v["контракт входа"]:
                contract += " → " + v["контракт выхода"].split("_")[0]
            page.append(
                f"| {v['№']} | {v['сторона']} | {contract} | {v['вход']} | {v['цена входа']} "
                f"| {v['выход']} | {v['цена выхода']} | {v['баров H4']} "
                f"| {comma(v['результат, % цены'], 2)} | {comma(v['результат, R'], 2)} | {v['причина выхода']} |"
            )
        (folder / f"{name}.md").write_text("\n".join(page) + "\n", encoding="utf-8")
        lines.append(
            f"| {name} | {len(t)} | {t['вход'].iloc[0][:10]} | {t['вход'].iloc[-1][:10]} "
            f"| [таблица]({name}.md) · [CSV]({name}.csv) |"
        )
    lines += [
        "",
        back,
    ]
    (folder / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for system, (rule, file, *_) in SYSTEMS.items():
        made = pd.concat([journal(name, rule) for name in ALL], ignore_index=True)
        pd.to_pickle(made, OUT / f"{file}trades.pkl")
        pd.to_pickle(daily(made, rule), OUT / f"{file}days.pkl")
        journals(made, system)
        print(system, made.groupby("asset", sort=False).size().to_dict())


if __name__ == "__main__":
    main()
