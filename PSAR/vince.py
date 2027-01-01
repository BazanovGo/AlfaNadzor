"""Сделки, оптимальное f, Monte Carlo и счёт в рублях по Ральфу Винсу для систем проекта.

python PSAR/vince.py --fetch — курс USD/RUB с открытого сервера ISS, один раз, без ключа.
python PSAR/vince.py — расчёт, около двух минут. Нужен data/bb_cloud/bars_oos.pkl из bb_oos.py.
Настройки — configs/vince.yaml. Итог — data/vince/vince.pkl, его читают ноутбуки.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numba import njit, prange
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("PSAR", "BB Cloud", "MA")]

CFG = yaml.safe_load((ROOT / "configs/vince.yaml").read_text(encoding="utf-8"))
OUT = ROOT / "data/vince"
CFG_END = "2026-12-31"
TEAM: list[str] = CFG["team"]
STEP: dict[str, float] = {k: v["step"] for k, v in CFG["contracts"].items()}
SYSTEMS: list[str] = list(CFG["systems"])
GROUPS = {s: [s] for s in SYSTEMS} | {"BB": ["BB_H1", "BB_H4"], "ALL": SYSTEMS}
CUT, SEED, YEAR = pd.Timestamp(CFG["oos_from"]), CFG["seed"], 252
CASH = float(CFG["account"]["cash"])
RISKS = np.array(CFG["account"]["risks"]) / 100
FEE, FLAT = CFG["broker"]["fee"], CFG["broker"]["flat"]
MONTHLY = CFG["broker"]["monthly"] * 12 / YEAR  # руб. в торговый день
# На сторону: шагов проскальзывания, биржевых сборов (биржа + брокер), рублей сверху.
COSTS = {
    "до издержек": (0.0, 0.0, 0.0),
    "шаг цены, без комиссий": (1.0, 0.0, 0.0),
    "Альфа по PDF: шаг + 2 сбора": (1.0, 1 + FEE, 0.0),
    "Альфа по обзору: шаг + сбор + 2 ₽": (1.0, 1.0, FLAT),
    "вдвое дороже": (2.0, 2 * (1 + FEE), 0.0),
}
BASE = "Альфа по PDF: шаг + 2 сбора"  # пустое имя издержек в расчётах означает BASE
# Когда прибыль и убыток входят в размер сделок: каждый день или в начале квартала (63 торговых дня).
HOLD = {"день": 1, "квартал": 63}
REINVEST = "день"
MIXES = {1: "бутстреп", 2: "блоки по 20 дней", 3: "стационарный", 5: "по режимам волатильности"}


# --- Сделки


@cache
def bars(frame: str, name: str) -> Any:
    from psar_research import Asset

    return Asset(pd.read_pickle(ROOT / "data/bb_cloud/bars_oos.pkl")[frame][name], STEP[name])


@cache
def usdrub() -> pd.Series:
    x = pd.read_csv(OUT / "usdrub.csv", index_col=0, parse_dates=True).usdrub
    y: pd.Series = x.reindex(pd.date_range("2015-01-01", CFG_END)).ffill().bfill()
    return y


def contract(name: str) -> dict[str, float]:
    """Номинал в рублях и доли номинала: обеспечение и один биржевой сбор."""
    c = CFG["contracts"][name]
    full = c["price"] / STEP[name] * c["value"]
    return {**c, "full": full, "margin_share": c["margin"] / full, "fee_share": c["fee"] / full}


def step_value(name: str, days: pd.DatetimeIndex) -> np.ndarray:
    """Рублей за шаг цены в каждый день: у BR, NG и GOLD зависит от курса доллара."""
    c = CFG["contracts"][name]
    if "usd" not in c:
        return np.full(len(days), float(c["value"]))
    return np.asarray(c["usd"] * usdrub().reindex(days).to_numpy())


@njit(cache=True)
def _timed(signal, hold, stop, atr, unit, o, h, low, move, roll):  # type: ignore[no-untyped-def]
    """Правило BB Cloud: удержание hold баров или стоп. Порядок действий как в bb_grid.trade."""
    n = len(signal)
    gross, legs = np.zeros(n), np.zeros(n)
    rows = []
    free = 0
    for t in range(n - hold - 2):
        side = signal[t]
        if t < free or side == 0:
            continue
        level = o[t + 1] - side * stop * atr[t]
        legs[t + 1] += 1
        count, hit = 0, False
        for i in range(t + 1, t + 1 + hold):
            if i > t + 1 and roll[i]:
                legs[i] += 2
            gone = o[i] if side * (o[i] - level) <= 0 else level
            hit = side * ((low[i] if side > 0 else h[i]) - level) <= 0
            gross[i] += side * ((gone - o[i]) / unit[i] if hit else move[i])
            count += 1
            if hit:
                break
        free = t + count
        legs[free] += 1
        rows.append((t + 1, free + 1, side))
    return gross, legs, rows


def signal(system: str, a: Any, p: dict[str, Any]) -> np.ndarray:
    if system.startswith("BB"):
        import bb_core as B
        from bb_answers import breakout

        x, size = a.b.s_close.to_numpy(float), p["period"]
        mid, own = B.line("SMA", x, None, size)
        return np.asarray(breakout(B.score(x, mid, B.width("A", x, mid, own, size)), p["mult"]))
    if system == "SAR_H4":
        return np.asarray(a.signal(("atr", p["step"], p["maximum"], p["sma"], p["trail"])), float)
    if system == "SMA_H4":
        return np.asarray(a.signal(("sma", 0, 0, p["sma"], 0)), float)
    if system == "EMA_H4":
        from trend_ma import pair_position

        return np.asarray(pair_position(a.c, a.atr, p["fast"], p["slow"], p["band"]), float)
    from fw.regimes import economy, indicators

    n, one, zero = p["window"], np.ones(len(a.o)), 0.0
    b = indicators.Bars(a.o, a.h, a.l, a.c, one, a.code)
    top = indicators.lag(indicators.top(b.high, n), 1)
    low = indicators.lag(indicators.low(b.low, n), 1)
    cross = np.where(a.c > top, 1.0, np.where(a.c < low, -1.0, 0.0))
    level = indicators.adx(b, p["adx"])["level"] * 100
    out = economy._managed(
        cross, a.c, b.atr(14), level, one, np.zeros(len(a.o)), p["bars"], zero, zero, zero
    )
    return np.asarray(out, float)


def build(job: tuple[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Сделки одной системы на одном инструменте и их результат по дням, в R до издержек."""
    import talib

    system, name = job
    p, a = CFG["systems"][system], bars(system[-2:], name)
    index, opens = a.b.index, a.b.open.to_numpy(float)
    unit, late = a.o / opens * STEP[name], np.asarray(index.tz_localize(None) >= CUT)
    s = signal(system, a, p)
    if system.startswith("BB"):
        atr = np.nan_to_num(talib.ATR(a.h, a.l, a.c, p["atr"]))
        x = [
            _timed(
                np.where(use, s, 0), p["hold"], p["stop"], atr, unit, a.o, a.h, a.l, a.move, a.roll
            )
            for use in (~late, late)
        ]  # периоды считаются отдельно, как в замороженной проверке
        gross, legs, rows = x[0][0] + x[1][0], x[0][1] + x[1][1], [*x[0][2], *x[1][2]]
    else:
        gross, _, side = a.run(s)
        legs, rows = np.zeros(len(side)), []
        edges = np.append(np.flatnonzero(side != np.append(0.0, side[:-1])), len(side))
        for f, e in zip(edges[:-1], edges[1:], strict=True):
            if side[f] == 0 or f == 0:
                continue
            legs[f] += 1
            legs[e - 1] += 1
            legs[np.arange(f + 1, e)[a.roll[f + 1 : e]]] += 2
            rows.append((f, e, side[f]))
    day = index.tz_localize(None).normalize()
    day += pd.to_timedelta(np.array([0, 0, 0, 0, 0, 2, 1])[day.dayofweek], unit="D")
    known, share = np.nan_to_num(a.atr), contract(name)["fee_share"]
    table, parts = [], []
    for k, (f, e, way) in enumerate(rows):
        r = 3 * known[f - 1] / unit[f]  # 1 R — три ATR(14) на входе, в шагах цены
        table.append((system, name, k, int(way), index[f], index[e - 1], opens[f], r, late[f]))
        d = {"trade": k, "day": day[f:e], "gross": gross[f:e] / r, "legs": legs[f:e] / r}
        d["fee"] = d["legs"] * share * opens[f:e] / STEP[name]
        parts.append(pd.DataFrame(d).groupby(["trade", "day"], as_index=False).sum())
    cols = ["system", "asset", "trade", "side", "entry", "exit", "price", "risk", "oos"]
    x = pd.concat(parts).assign(system=system, asset=name)
    x["value"] = step_value(name, pd.DatetimeIndex(x.day))
    return pd.DataFrame(table, columns=cols), x


def priced(p: pd.DataFrame, cost: str = "") -> pd.Series:
    """Результат дня сделки после издержек, в R."""
    slip, fees, rub = COSTS[cost or BASE]
    out: pd.Series = p.gross - (slip + rub / p.value) * p.legs - fees * p.fee
    return out


class Book:
    """Все сделки. row связывает строки по дням со сделкой."""

    def __init__(self) -> None:
        jobs = [(s, a) for s in SYSTEMS for a in TEAM]
        with ProcessPoolExecutor(4) as run:
            made = list(run.map(build, jobs))
        t = pd.concat([m[0] for m in made], ignore_index=True)
        p = pd.concat([m[1] for m in made], ignore_index=True)
        key = t.reset_index().set_index(["system", "asset", "trade"])["index"]
        p["row"] = key.reindex(pd.MultiIndex.from_frame(p[["system", "asset", "trade"]])).to_numpy()
        self.t, self.p = t, p.sort_values(["day", "row"], ignore_index=True)
        # Календарь инструмента: дни без сделок тоже дни.
        self.days = pd.DatetimeIndex(sorted(self.p.day.unique()))

    def trades(self, group: str, cost: str = "") -> pd.DataFrame:
        r = priced(self.p, cost).groupby(self.p["row"]).sum()
        t = self.t.assign(r=r)
        out: pd.DataFrame = t[t.system.isin(GROUPS[group])].sort_values("exit", ignore_index=True)
        return out

    def daily(self, group: str, cost: str = "") -> pd.Series:
        """Сумма результатов за день в R при равном риске на каждую сделку."""
        use = self.p.system.isin(GROUPS[group])
        x = priced(self.p, cost)[use].groupby(self.p.day[use]).sum()
        out: pd.Series = x.reindex(self.days[self.days >= x.index[0]]).fillna(0)
        return out


# --- Оптимальное f


def growth(x: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Средний логарифм роста, если на 1 R ставить долю q капитала. HPR = 1 + q·R."""
    return np.array([np.log(np.maximum(1 + v * x, 1e-12)).mean() for v in np.atleast_1d(q)])


@njit(cache=True)
def best_f(x):  # type: ignore[no-untyped-def]
    """Оптимальное f: доля, при которой TWR наибольший. Корень производной суммы логарифмов."""
    big = -x.min()
    if x.mean() <= 0 or big <= 0:
        return 0.0
    y = x / big
    low, high = 0.0, 1 - 1e-9
    for _ in range(45):
        f = (low + high) / 2
        s = 0.0
        for v in y:
            s += v / (1 + f * v)
        if s > 0:
            low = f
        else:
            high = f
    return (low + high) / 2


def best_risk(x: np.ndarray) -> float:
    """Тот же оптимум в долях капитала на 1 R."""
    return float(best_f(x) / -x.min())


def drawdown(w: np.ndarray) -> np.ndarray:
    top = np.maximum.accumulate(np.maximum(w, w[0]))
    return np.asarray(1 - w / top)


def sharpe(x: np.ndarray) -> float:
    return float(x.mean() / x.std(ddof=1) * YEAR**0.5)


# --- Случайность


@njit(cache=True)
def rnd(state):  # type: ignore[no-untyped-def]
    """splitmix64: число от 0 до 1, свой счётчик у каждого пути."""
    state[0] += np.uint64(0x9E3779B97F4A7C15)
    z = state[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) * 1.1102230246251565e-16


def seeds(draws: int, shift: int) -> np.ndarray:
    return np.random.SeedSequence(SEED + shift).generate_state(draws, np.uint64)


@njit(cache=True, parallel=True)
def _paths(x, days, method, seed, state, stay, marks, hold):  # type: ignore[no-untyped-def]
    n, draws, block = len(x), len(seed), 20
    deep, wealth = np.empty(draws), np.empty((draws, len(marks)))
    pool0, pool1 = np.flatnonzero(state == 0), np.flatnonzero(state == 1)
    for d in prange(draws):
        st = np.array([seed[d]], dtype=np.uint64)
        w = top = base = 1.0
        dd, at, left, mode, m = 0.0, int(rnd(st) * n), 0, 0, 0
        for i in range(days):
            if method == 1:
                v = x[int(rnd(st) * n)]
            elif method == 2:
                if left == 0:
                    at, left = int(rnd(st) * n), block
                v = x[at]
                at, left = (at + 1) % n, left - 1
            elif method == 3:
                v = x[at]
                at = int(rnd(st) * n) if rnd(st) < 1 / block else (at + 1) % n
            else:
                if rnd(st) > stay[mode]:
                    mode = 1 - mode
                pool = pool1 if mode else pool0
                v = x[pool[int(rnd(st) * len(pool))]]
            if i % hold == 0:
                base = w
            w = max(w + base * v, 0.0)
            top = max(top, w)
            dd = max(dd, 1 - w / top)
            if m < len(marks) and i + 1 == marks[m]:
                wealth[d, m] = w
                m += 1
        deep[d] = dd
    return deep, wealth


def paths(x: np.ndarray, years: float, method: int, draws: int, points: int = 1) -> tuple[Any, Any]:
    """Просадка каждого пути и капитал в points равных отметках. x — дневная доходность."""
    days = int(YEAR * years)
    late = np.lib.stride_tricks.sliding_window_view(np.append(np.zeros(20), x), 20)[: len(x)]
    vol = late.std(axis=1)
    state = (vol > np.median(vol)).astype(np.int64)
    stay = np.array([float((state[1:][state[:-1] == s] == s).mean()) for s in (0, 1)])
    marks = np.linspace(0, days, points + 1)[1:].astype(np.int64)
    out: tuple[Any, Any] = _paths(
        x, days, method, seeds(draws, method), state, stay, marks, HOLD[REINVEST]
    )
    return out


def spread(x: np.ndarray, how: Any, draws: int = 2000, block: int = 20) -> tuple[float, float]:
    """95% интервал: дни перемешиваются блоками случайной длины."""
    rng, n = np.random.default_rng(SEED), len(x)
    out = []
    for _ in range(draws):
        fresh = np.append(True, rng.random(n - 1) < 1 / block)
        start = np.flatnonzero(fresh)
        at = rng.integers(n, size=len(start))[np.cumsum(fresh) - 1]
        out.append(how(x[(at + np.arange(n) - start[np.cumsum(fresh) - 1]) % n]))
    low, high = np.percentile(out, [2.5, 97.5])
    return float(low), float(high)


# --- Счёт в рублях


@njit(cache=True)
def _account(
    day,
    trade,
    pnl,
    first,
    last,
    unit,
    margin,
    days,
    cash,
    size,
    reserve,
    still,
    lots,
    fixed,
    period,
):  # type: ignore[no-untyped-def]
    """Целые контракты, обеспечение, свободный резерв. Размер — от капитала на начало периода.

    period — номер периода каждого дня. Обеспечения должно хватать на сегодняшний капитал.
    still — всегда считать размер от начальной суммы: так видна доходность счёта именно этой величины.
    lots — дробные контракты запрещены; fixed — size это число контрактов.
    """
    n = np.zeros(len(unit))
    wealth, used = np.full(days, cash), np.zeros(days)
    equity, held, today, freed, peak = cash, 0.0, 0.0, 0.0, 0.0
    now, cut, turn, base = -1, 0, -1, cash
    for i in range(len(day)):
        if day[i] != now:
            if now >= 0:
                equity += today
                held -= freed
                wealth[now : day[i]] = equity
                used[now] = peak
            now, today, freed, peak = day[i], 0.0, 0.0, held
            if not still and period[now] != turn:
                turn, base = period[now], max(equity, 0.0)
        k = trade[i]
        money = cash if still else max(equity, 0.0)
        if first[i]:
            c = size[k] if fixed else base * size[k] / unit[k]
            most = max(money * (1 - reserve) - held, 0.0) / margin[k]
            if lots:
                c, most = np.floor(c), np.floor(most)
            if c > most:
                c = most
                cut += 1
            n[k] = c
            held += c * margin[k]
            peak = max(peak, held)
        today += n[k] * pnl[i]
        if last[i]:
            freed += n[k] * margin[k]
    if now >= 0:
        wealth[now:] = equity + today
        used[now] = peak
    return wealth, used, n, cut


class Account:
    """Сделки группы за один период, готовые к счёту при любых размерах."""

    def __init__(self, book: Book, group: str, oos: bool, cost: str = ""):
        t = book.t[book.t.system.isin(GROUPS[group]) & (book.t.oos == oos)]
        p = book.p[book.p["row"].isin(t.index)]
        d = book.days[(book.days >= p.day.min()) & (book.days <= p.day.max())]
        self.days, self.t = d, t
        self.day = d.get_indexer(pd.DatetimeIndex(p.day))
        self.trade = pd.Series(np.arange(len(t)), t.index).reindex(p["row"]).to_numpy()
        self.first = ~p["row"].duplicated().to_numpy()
        self.last = ~p["row"].duplicated(keep="last").to_numpy()
        self.pnl = (priced(p, cost) * p["row"].map(t.risk) * p.value).to_numpy()
        value = p.value.to_numpy()[self.first][np.argsort(self.trade[self.first])]
        self.risk = t.risk.to_numpy() * value  # руб. на контракт за 1 R
        self.full = t.price.to_numpy() / t.asset.map(STEP).to_numpy() * value
        self.margin = self.full * t.asset.map(lambda a: contract(a)["margin_share"]).to_numpy()

    def run(
        self, size: float, cash: float = CASH, reserve: float = CFG["account"]["reserve"],
        still: bool = False, mode: str = "риск", lots: bool = True, stress: float = 1.0, reinvest: str = "",
    ) -> dict[str, Any]:  # fmt: skip
        unit = self.full if mode == "номинал" else self.risk
        quarter = (reinvest or REINVEST) == "квартал"
        period = pd.factorize(self.days.to_period("Q"))[0] if quarter else np.arange(len(self.days))
        w, used, n, cut = _account(
            self.day, self.trade, self.pnl, self.first, self.last, unit, self.margin * stress,
            len(self.days), cash, np.full(len(unit), float(size)), reserve, still, lots, mode == "контракты", period,
        )  # fmt: skip
        w = w - MONTHLY * np.arange(1, len(w) + 1) * (cash / CASH if still else 1)
        before = np.append(cash, w[:-1])
        years = (self.days[-1] - self.days[0]).days / 365.25
        return {
            "w": pd.Series(w, self.days), "n": n, "r": np.diff(np.append(cash, w)) / cash,
            "CAGR": (max(w[-1], 1) / cash) ** (1 / years) - 1, "просадка": float(drawdown(np.append(cash, w)).max()),
            "ГО": float(np.percentile(used / np.maximum(before, 1), 99)), "урезано": cut / len(n), "без контракта": float((n == 0).mean()),
        }  # fmt: skip


def plan(book: Book, group: str) -> dict[str, Any]:
    """Риск для счёта: наибольший, при котором просадка глубже допустимой редка и рост ещё растёт.

    На самой истории счёт тоже не должен падать глубже допустимого.

    Решение принимается только по данным до границы. Новые данные показываются рядом.
    """
    a = CFG["account"]
    old, new = Account(book, group, False), Account(book, group, True)
    rows = []
    for q in RISKS:
        flat = old.run(q, still=True)
        deep, med = [], []
        for method in MIXES:
            d, w = paths(flat["r"], a["years"], method, 10_000)
            deep.append(float((d > a["drawdown"]).mean()))
            med.append(float(np.median(w[:, -1])) ** (1 / a["years"]) - 1)
        i, o = old.run(q), new.run(q)
        rows.append({"риск": q, "P": max(deep), "рост": min(med)} | {f"{k}: {t}": v[k] for t, v in (("было", i), ("стало", o))
                     for k in ("CAGR", "просадка", "ГО", "урезано", "без контракта")})  # fmt: skip
    x = pd.DataFrame(rows)
    ok = x[(x.P <= a["chance"]) & (x["просадка: было"] <= a["drawdown"])]
    ok = ok[ok.index <= x["рост"].idxmax()]
    q = float(ok["риск"].max())
    flat = old.run(q, still=True)["r"]
    d, w = paths(flat, a["years"], 3, 20_000, 36)
    hard = [
        (f"ГО ×{k:g}".replace(".", ","), *(100 * x.run(q, stress=k)[v] for x in (old, new) for v in ("CAGR", "просадка", "урезано")))
        for k in (1, 1.5, 2)
    ]  # fmt: skip
    old_, new_ = old.run(q), new.run(q)
    t = pd.concat([old.t.assign(n=old_["n"]), new.t.assign(n=new_["n"])])
    return {"grid": x, "q": q, "deep": d, "fan": w, "was": old_["w"], "now": new_["w"], "n": t, "hard": hard,
            "models": models(old, new, q, best_risk(book.daily(group)[: CUT - pd.Timedelta(days=1)].to_numpy()))}  # fmt: skip


def models(old: Account, new: Account, q: float, star: float) -> pd.DataFrame:
    """Пять способов выбрать размер на одном счёте. Подгонка к риску — только по старым данным."""
    lots = max(1.0, float(np.floor(np.median(CASH * q / old.risk))))
    share = float(np.median(q * old.full / old.risk))
    jobs = [
        ("одно и то же число контрактов", "контракты", lots),
        ("доля номинала", "номинал", share),
        ("выбранный риск", "риск", q),
        ("четверть оптимального f", "риск", star / 4),
        ("половина оптимального f", "риск", star / 2),
        ("полное оптимальное f", "риск", star),
    ]
    rows = []
    for name, mode, size in jobs:
        i, o = old.run(size, mode=mode), new.run(size, mode=mode)
        what = ru_size(mode, size)
        rows.append(
            (
                name,
                what,
                *(100 * v[k] for v in (i, o) for k in ("CAGR", "просадка")),
                100 * i["урезано"],
            )
        )
    cols = ["модель", "размер", "CAGR, % (2015–23)", "просадка, %", "CAGR, % (2024–26)", "просадка, % ", "урезано из-за ГО, %"]  # fmt: skip
    return pd.DataFrame(rows, columns=cols)


def ru_size(mode: str, size: float) -> str:
    if mode == "контракты":
        return f"{size:.0f} шт."
    return f"{size * 100:.2f}% {'на 1 R' if mode == 'риск' else 'счёта'}".replace(".", ",")


# --- Сводка группы


def chains(t: pd.DataFrame) -> list[np.ndarray]:
    """Сделки подряд внутри одной системы и инструмента: только у них есть «предыдущая»."""
    return [x.r.to_numpy() for _, x in t.sort_values("entry").groupby(["system", "asset"])]


def memory(t: pd.DataFrame, draws: int = 2000) -> dict[str, float]:
    """Помнят ли сделки прошлую. p — доля перемешанных историй с такой же или большей связью."""
    rng, series = np.random.default_rng(SEED), [x - x.mean() for x in chains(t)]
    z = []
    for x in chains(t):
        s = x > 0
        n, w = len(s), int(s.sum())
        c = 2.0 * w * (n - w)
        if c > n > 2:
            k = 1 + int((s[1:] != s[:-1]).sum())
            z.append((n * (k - 0.5) - c) / np.sqrt(c * (c - n) / (n - 1)))
    power = sum(float((x * x).sum()) for x in series)

    def link(rows: list[np.ndarray]) -> float:
        return sum(float(x[1:] @ x[:-1]) for x in rows) / power

    fact = link(series)
    luck = np.array([link([rng.permutation(x) for x in series]) for _ in range(draws)])
    total = float(np.sum(z) / len(z) ** 0.5)
    return {
        "Z серий": total, "p серий": 2 * float(stats.norm.sf(abs(total))),
        "связь соседних сделок": fact, "p связи": float((1 + (np.abs(luck) >= abs(fact)).sum()) / (draws + 1)),
    }  # fmt: skip


def longest(flag: np.ndarray) -> int:
    best = now = 0
    for v in flag:
        now = now + 1 if v else 0
        best = max(best, now)
    return best


def gone(r: np.ndarray) -> float:
    """Какую долю лучших сделок надо убрать, чтобы прибыль исчезла."""
    left = r.sum() - np.append(0, np.cumsum(np.sort(r)[::-1]))[:-1]
    return float(np.argmax(left <= 0) / len(r) * 100) if left[0] > 0 else float("nan")


def features(book: Book, group: str) -> pd.DataFrame:
    out = {}
    t, d = book.trades(group), book.daily(group)
    for label, late in (("2015–2023", False), ("2024–2026", True)):
        r, x = t.r[t.oos == late].to_numpy(), d[(d.index >= CUT) == late].to_numpy()
        win, loss = r[r > 0], -r[r <= 0]
        low, high = spread(x, sharpe)
        out[label] = {
            "сделок": len(r), "ожидание на сделку, R": r.mean(),
            "ожидание, 95%: от": (m := spread(r, np.mean, block=5))[0], "ожидание, 95%: до": m[1],
            "в плюсе, %": len(win) / len(r) * 100, "средняя прибыль, R": win.mean(), "средний убыток, R": loss.mean(),
            "Payoff": win.mean() / loss.mean(), "Profit Factor": win.sum() / loss.sum(),
            "Шарп": sharpe(x), "Шарп, 95%: от": low, "Шарп, 95%: до": high,
            "наибольший убыток, R": -r.min(), "асимметрия": float(stats.skew(r)), "эксцесс": float(stats.kurtosis(r)),
            "убытков подряд, максимум": longest(r <= 0),
            "без скольких лучших сделок прибыли нет, %": gone(r),
        } | memory(t[t.oos == late])  # fmt: skip
    return pd.DataFrame(out)


def optimum(book: Book, group: str) -> pd.DataFrame:
    """Оптимальное f по дням группы и по каждому инструменту отдельно. Только 2015–2023."""
    rows = []
    x = book.daily(group)
    x = x[x.index < CUT].to_numpy()
    low, high = spread(x, best_risk)
    star = best_risk(x)
    dd = drawdown(np.exp(np.append(0, np.cumsum(np.log1p(star * x))))).max()
    rows.append(("вместе, по дням", best_f(x), -x.min(), star, low, high, dd))
    t = book.trades(group)
    for (s, a), y in t[~t.oos].groupby(["system", "asset"], sort=False):
        r = y.r.to_numpy()
        q = best_risk(r)
        lo, hi = spread(r, best_risk, 1000, 5)
        dd = drawdown(np.exp(np.append(0, np.cumsum(np.log1p(q * r))))).max()
        rows.append((f"{s} · {a}", best_f(r), -r.min(), q, lo, hi, dd))
    cols = ["ряд", "f", "худший исход, R", "риск на 1 R, %", "от, %", "до, %", "просадка при f, %"]
    d = pd.DataFrame(rows, columns=cols)
    d[cols[3:]] *= 100
    return d


def costs(book: Book, group: str) -> pd.DataFrame:
    rows = []
    for c in COSTS:
        t, x = book.trades(group, c), book.daily(group, c)
        row: list[Any] = [c]
        for late in (False, True):
            row += [t.r[t.oos == late].mean(), sharpe(x[(x.index >= CUT) == late].to_numpy())]
        rows.append(row)
    return pd.DataFrame(rows, columns=["издержки на сторону", "R на сделку, 2015–23", "Шарп, 2015–23", "R на сделку, 2024–26", "Шарп, 2024–26"])  # fmt: skip


def after(book: Book, group: str) -> pd.DataFrame:
    """Что было дальше после серии из k одинаковых исходов подряд, 2015–2023."""
    t = book.trades(group)
    series, rows = chains(t[~t.oos]), []
    for name, sign in (("убытков", -1), ("прибылей", 1)):
        for k in (1, 2, 3, 5):
            now = []
            for r in series:
                flag = r > 0 if sign > 0 else r <= 0
                if len(r) > k:
                    now.append(r[k:][np.convolve(flag, np.ones(k), "valid")[:-1] == k])
            y = np.concatenate(now)
            if len(y) > 5:
                rows.append((f"{k} {name} подряд", len(y), y.mean(), y.std(ddof=1) / len(y) ** 0.5, (y > 0).mean() * 100))  # fmt: skip
    cols = ["перед сделкой было", "случаев", "средний результат, R", "± ошибка, R", "в плюсе, %"]
    return pd.DataFrame(rows, columns=cols)


def lots_today(book: Book, group: str, q: float) -> pd.DataFrame:
    """Сколько контрактов взять сейчас. 1 R — среднее по пяти последним сделкам."""
    rows = []
    for s in GROUPS[group]:
        for a in TEAM:
            c = contract(a)
            t = book.t[(book.t.system == s) & (book.t.asset == a)].sort_values("entry").tail(5)
            one = float(t.risk.mean() * c["value"])
            n = int(CASH * q // one)
            rows.append((s, a, c["code"], one, n, n * one, n * c["margin"], 2 * n * c["fee"] * (1 + FEE), 2 * n * c["value"]))  # fmt: skip
    cols = ["система", "инструмент", "контракт", "1 R на контракт, ₽", "контрактов", "риск сделки, ₽", "ГО, ₽", "комиссии за вход и выход, ₽", "проскальзывание, ₽"]  # fmt: skip
    return pd.DataFrame(rows, columns=cols)


def study(book: Book, group: str) -> dict[str, Any]:
    begin = time.time()
    x = book.daily(group)
    out = {
        "trades": book.trades(group), "daily": x, "features": features(book, group),
        "optimum": optimum(book, group), "costs": costs(book, group), "after": after(book, group),
        "plan": (p := plan(book, group)), "lots": lots_today(book, group, p["q"]),
        "star": best_risk(x[x.index < CUT].to_numpy()),
    }  # fmt: skip
    print(f"{group}: риск {p['q'] * 100:.2f}% на 1 R, {time.time() - begin:.0f} с", flush=True)
    return out


def fetch() -> None:
    import httpx

    from fw.sources.moex import context

    url = "https://iss.moex.com/iss/statistics/engines/futures/markets/indicativerates/securities/USD/RUB.json"
    with httpx.Client(verify=context(), timeout=40) as client, ThreadPoolExecutor(6) as run:

        def part(a: pd.Timestamp) -> pd.DataFrame:
            b = a + pd.offsets.MonthEnd(0)
            q = {"iss.meta": "off", "from": f"{a:%Y-%m-%d}", "till": f"{b:%Y-%m-%d}"}
            for wait in (1, 2, 4, 0):
                try:
                    j = client.get(url, params=q).raise_for_status().json()["securities"]
                    return pd.DataFrame(j["data"], columns=j["columns"])
                except httpx.HTTPError:
                    if not wait:
                        raise
                    time.sleep(wait)
            raise RuntimeError(str(a))

        x = pd.concat(run.map(part, pd.date_range("2015-01-01", CFG_END, freq="MS")))
    x = x[x.clearing == "mc"].drop_duplicates("tradedate").set_index("tradedate").rate.astype(float)
    OUT.mkdir(parents=True, exist_ok=True)
    x.sort_index().rename("usdrub").to_csv(OUT / "usdrub.csv")
    print(len(x), "дней курса")


def load(group: str) -> dict[str, Any]:
    out: dict[str, Any] = pd.read_pickle(OUT / "vince.pkl")[group]
    return out


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    cli.add_argument("--fetch", action="store_true", help="скачать курс USD/RUB")
    if cli.parse_args().fetch:
        fetch()
        return
    book = Book()
    pd.to_pickle({g: study(book, g) for g in GROUPS}, OUT / "vince.pkl")


if __name__ == "__main__":
    main()
