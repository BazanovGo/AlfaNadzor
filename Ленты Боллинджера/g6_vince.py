"""G6 по методикам Ральфа Винса: оптимальное f, серии, Monte Carlo и счёт 1 млн ₽.

python "Ленты Боллинджера/g6_vince.py" — после g6.py, около двух минут.
Формулы общие с другими системами проекта — PSAR/vince.py. Итог — data/g6/study.pkl.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "PSAR")]

import g6  # noqa: E402
import vince as V  # noqa: E402

V.GROUPS["G6"] = ["G6"]
# На счёте нет комиссий: ни биржевой, ни брокерской, ни платы в месяц. Остаётся шаг цены на сторону.
STEP, TWO, ALFA = "шаг цены, без комиссий", "два шага, без комиссий", "Альфа по PDF: шаг + 2 сбора"
V.COSTS = {k: V.COSTS[k] for k in ("до издержек", STEP)} | {
    TWO: (2.0, 0.0, 0.0),
    ALFA: V.COSTS[ALFA],
}
V.BASE, V.MONTHLY = STEP, 0.0
V.REINVEST = "квартал"  # размер сделок меняется только в начале квартала
Array = np.ndarray
OLD, NEW = "2015–2023", "2024–2026"


def by_days(t: pd.DataFrame, k: g6.Market) -> pd.DataFrame:
    """Результат каждой части по торговым дням: пункты, стороны сделок и цена для комиссии."""
    day, c, step = k.day, k.c, k.step
    share = V.contract(k.asset)["fee_share"]
    edge = np.r_[np.flatnonzero(day[1:] != day[:-1]), len(day) - 1]  # последний бар каждого дня
    roll = np.flatnonzero(k.b.roll.to_numpy())
    out = []
    for z in t.itertuples():
        f, e = z.bar, z.end_bar
        if z.d < 0 and not z.closing:
            e = min(e + 1, len(c) - 1)
        events = [(f, 0.0, 1.0)]  # бар, доля закрытия, сторон
        half = z.half_bar if z.half_bar > 0 else None
        marks = edge[np.searchsorted(edge, f) : np.searchsorted(edge, e)]
        at = np.r_[marks, e]
        price = np.r_[c[marks], z.exit]
        move = z.d * np.diff(np.r_[z.entry, price])
        if half is not None:
            # Половина закрыта на открытии бара half: дальше работает вторая половина.
            i = int(np.searchsorted(at, half))
            last = z.entry if i == 0 else price[i - 1]
            move[i] = z.d * ((z.partial_price - last) + 0.5 * (price[i] - z.partial_price))
            move[i + 1 :] *= 0.5
            events.append((half, 0.0, 0.5))
        events.append((e, 0.0, 1.0 if half is None else 0.5))
        for r in roll[(roll > f) & (roll <= e)]:
            events.append((r, 0.0, 2.0 if half is None or r <= half else 1.0))
        legs = np.zeros(len(at))
        fee = np.zeros(len(at))
        for b, _, n in events:
            j = min(int(np.searchsorted(at, b)), len(at) - 1)
            legs[j] += n
            fee[j] += n * share * k.raw_open[b] / step
        out.append(
            pd.DataFrame(
                {"row": z.Index, "day": day[at], "gross": move / step, "legs": legs, "fee": fee}
            )
        )
    return pd.concat(out, ignore_index=True)


class Book:
    """Тот же вид, что у vince.Book. Строка — часть позиции, сделка — кампания целиком.

    1 R = 3 ATR первого сигнала. Часть с весом w берёт w единиц риска.
    """

    def __init__(self, legs: pd.DataFrame, ks: dict[str, g6.Market]):
        t = legs.reset_index(drop=True)
        p = pd.concat([by_days(t[t.asset == a], k) for a, k in ks.items()], ignore_index=True)
        steps = t.asset.map(g6.STEP).to_numpy()
        self.plain = 3 * t.atr0.to_numpy() / steps
        self.raw = np.array([ks[a].raw_open[b] for a, b in zip(t.asset, t.bar, strict=True)])
        self.t = pd.DataFrame({
            "system": "G6", "asset": t.asset, "trade": t.groupby(["asset", "first"]).ngroup(), "side": t.d,
            "entry": t.start, "exit": t.finish, "price": self.raw, "risk": self.plain / t.weight,
            "oos": t.start >= V.CUT, "weight": t.weight, "leg": t.leg,
        })  # fmt: skip
        r = self.t.risk.to_numpy()[p["row"]]
        for c in ("gross", "legs", "fee"):
            p[c] /= r
        p["system"], p["asset"] = "G6", t.asset.to_numpy()[p["row"]]
        p["value"] = 0.0
        for a, g in p.groupby("asset"):
            p.loc[g.index, "value"] = V.step_value(str(a), pd.DatetimeIndex(g.day))
        self.p = p.sort_values(["day", "row"], ignore_index=True)
        self.days = pd.DatetimeIndex(
            sorted(set().union(*(set(k.day[k.day >= p.day.min()]) for k in ks.values())))
        )
        self.scale = (
            self.plain * steps / g6.unit_points(t) * g6.CFG["scale"]
        )  # из 3 ATR в R журнала

    def legs(self, cost: str = "") -> pd.Series:
        out: pd.Series = V.priced(self.p, cost).groupby(self.p["row"]).sum()
        return out

    def trades(self, group: str = "G6", cost: str = "") -> pd.DataFrame:
        t = self.t.assign(r=self.legs(cost))
        g = t.groupby("trade").agg(
            system=("system", "first"), asset=("asset", "first"), side=("side", "first"), entry=("entry", "min"),
            exit=("exit", "max"), oos=("oos", "first"), parts=("leg", "size"), r=("r", "sum"),
        )  # fmt: skip
        out: pd.DataFrame = g.sort_values("exit", ignore_index=True)
        return out

    def daily(self, group: str = "G6", cost: str = "") -> pd.Series:
        x = V.priced(self.p, cost).groupby(self.p.day).sum()
        out: pd.Series = x.reindex(self.days).fillna(0)
        return out

    def ledger(self, cost: str) -> pd.Series:
        """Дни в R исходного журнала: пункты на постоянную единицу рынка."""
        x = (V.priced(self.p, cost) * self.scale[self.p["row"]]).groupby(self.p.day).sum()
        out: pd.Series = x.reindex(self.days).fillna(0)
        return out


# --- Методики Винса


def family(x: Array, name: str) -> dict[str, Any]:
    """Числа из книги для одного ряда исходов в R: f, TWR, средние HPR и средняя геометрическая сделка."""
    f, big = V.best_f(x), -x.min()
    hpr = 1 + f * x / big
    a, g = hpr.mean(), np.exp(np.log(hpr).mean())
    s = np.cumsum(np.log(hpr))
    w = np.exp(np.r_[0, s])
    return {
        "ряд": name, "исходов": len(x), "худший, R": -big, "f": f, "риск на 1 R, %": f / big * 100,
        "AHPR": a, "сигма HPR": hpr.std(), "GHPR": g, "EGM": float(np.sqrt(max(a * a - hpr.var(), 0))),
        "средняя сделка, R": x.mean(), "геом. сделка, R": (g - 1) * big / f if f > 0 else np.nan,
        "log10 TWR": s[-1] / np.log(10), "просадка при f, %": V.drawdown(w).max() * 100,
    }  # fmt: skip


def wealth(x: Array, q: float) -> Array:
    return np.asarray(np.exp(np.r_[0, np.cumsum(np.log(np.maximum(1 + q * x, 1e-9)))]))


def year_rate(x: Array, q: float) -> float:
    return float(np.exp(V.growth(x, np.array([q]))[0] * V.YEAR) - 1)


def joint(d: pd.DataFrame) -> tuple[Array, Array]:
    """Пространство рычагов: свой риск каждого рынка, при котором общий капитал рос быстрее всего."""
    x = d.to_numpy()

    def loss(q: Array) -> tuple[float, Array]:
        h = 1 + x @ q
        if h.min() <= 1e-6:
            return 1e3 * (1 - h.min()), -1e3 * x[h.argmin()]
        return -float(np.log(h).mean()), -(x / h[:, None]).mean(axis=0)

    got = minimize(
        loss,
        np.full(x.shape[1], 0.01),
        jac=True,
        bounds=[(0, None)] * x.shape[1],
        method="L-BFGS-B",
    )
    return got.x, x


def spaces(book: Book) -> pd.DataFrame:
    """Подобранные риски рынков против равных: выбор на старых данных, проверка на новых."""
    v = V.priced(book.p)
    d = (
        v.groupby([book.p.day, book.p.asset])
        .sum()
        .unstack(fill_value=0)
        .reindex(book.days)
        .fillna(0)[g6.TEAM]
    )
    late = d.index >= V.CUT
    best, _ = joint(d[~late])
    same = V.best_risk(d[~late].sum(axis=1).to_numpy())
    rows = []
    for name, q in (
        ("свой риск у каждого рынка, полный", best), ("он же, четверть", best / 4),
        ("один риск на всех, полный", np.full(5, same)), ("он же, четверть", np.full(5, same / 4)),
    ):  # fmt: skip
        row: dict[str, Any] = {"способ": name} | {
            a: w * 100 for a, w in zip(g6.TEAM, q, strict=True)
        }
        for label, use in ((OLD, ~late), (NEW, late)):
            x = d[use].to_numpy() @ q
            row[f"рост в год, % ({label})"] = year_rate(x, 1) * 100
            row[f"просадка, % ({label})"] = V.drawdown(wealth(x, 1)).max() * 100
        rows.append(row)
    return pd.DataFrame(rows)


def drift(x: pd.Series) -> pd.DataFrame:
    """Оптимальный риск, каким его увидел бы трейдер: по всей прошлой истории и по двум годам."""
    out = {}
    for day in pd.date_range("2017-01-01", x.index[-1], freq="QS"):
        past = x[x.index < day]
        out[day] = (
            V.best_risk(past.to_numpy()),
            V.best_risk(past[past.index >= day - pd.DateOffset(years=2)].to_numpy()),
        )
    return pd.DataFrame(out, index=["вся история", "два года"]).T * 100


# --- Честность


def chance(job: tuple[dict[str, g6.Market], int]) -> tuple[float, float]:
    """Портфель со случайными входами: те же годы, стороны и число кандидатов, те же выходы и лимит."""
    ks, seed = job
    rng = np.random.default_rng([g6.CFG["seed"], seed + 1])
    parts = []
    for k in ks.values():
        real = k.cand
        ahead = np.r_[k.raw_open[1:], np.nan]
        open_ = (np.arange(len(real)) >= 269) & (k.atr > 0)
        fake = np.zeros_like(real)
        year = k.day.year.to_numpy()
        if seed < 0:
            fake = real
        else:
            for y in np.unique(year):
                for d in (1, -1):
                    n = int(((year == y) & (real == d)).sum())
                    pool = np.flatnonzero(
                        open_ & (year == y) & (d * (ahead - k.line) > 1e-8) & (fake == 0)
                    )
                    fake[rng.choice(pool, min(n, len(pool)), replace=False)] = d
        k.cand = fake
        cut = int((k.day < g6.SPLIT).sum())
        parts += [g6.legs(k, 0, cut), g6.legs(k, cut, len(k.c))]
        k.cand = real
    t = pd.concat(parts, ignore_index=True)
    ok = g6.admit(t, g6.CFG["limit"], halves=True)
    r = g6.points(t, ks, True, 0.0) / g6.unit_points(t) * g6.CFG["scale"]
    return float(r[ok].sum()), float(ok.sum())


def honest(ks: dict[str, g6.Market]) -> bool:
    """Прошлые сигналы не меняются, если отрезать будущее."""
    for a, k in ks.items():
        for share in (0.35, 0.8):
            n = int(len(k.c) * share)
            b, m = k.b.iloc[:n], k.m[k.m.bar < n]
            cut = g6.Market(a, (b.copy(), m.copy()))
            same = (cut.cand[: n - 1] == k.cand[: n - 1]).all() and np.array_equal(
                cut.hit[:n], k.hit[:n]
            )
            same &= np.allclose(cut.x[: n - 1], k.x[: n - 1], equal_nan=True)
            if not same:
                return False
    return True


def cleaned(ks: dict[str, g6.Market]) -> dict[str, g6.Market]:
    """Те же данные без одиночной печати в клиринг 08.06.2018: в эту минуту рынок стоял."""
    out = dict(ks)
    for asset, minute in g6.CFG["suspect"].items():
        k, at = ks[asset], pd.Timestamp(minute, tz="Europe/Moscow")
        b, m = k.b.copy(), k.m[k.m.begin != at]
        i = int(k.m.bar[k.m.begin == at].iloc[0])
        y = m[m.bar == i]
        b.loc[i, ["begin", "open", "low"]] = [y.begin.iloc[0], y.open.iloc[0], y.low.min()]
        if not b.roll[i]:
            b.loc[i, "old_open"] = b.open[i]
        out[asset] = g6.Market(asset, (b, m))
    return out


def luck(x: Array, trials: tuple[int, ...] = (1, 100, 1000, 10_000, 100_000)) -> pd.DataFrame:
    """Какой Шарп дала бы лучшая из N бесполезных систем и надёжность нашего после поправки (DSR)."""
    n, s = len(x), x.mean() / x.std(ddof=1)
    z = (x - x.mean()) / x.std()
    err = np.sqrt((1 - (z**3).mean() * s + ((z**4).mean() - 1) / 4 * s * s) / (n - 1))
    g = 0.5772156649
    rows = []
    for k in trials:
        top = (
            0.0
            if k == 1
            else ((1 - g) * norm.ppf(1 - 1 / k) + g * norm.ppf(1 - 1 / (k * np.e))) / np.sqrt(n)
        )
        rows.append((k, top * V.YEAR**0.5, float(norm.cdf((s - top) / err))))
    return pd.DataFrame(rows, columns=["проверено вариантов", "Шарп удачи", "DSR"])


def flat(x: V.Account, q: float, cash: float = V.CASH) -> float:
    """Доход в год в долях начального счёта, если размер не растёт вместе с прибылью."""
    w = x.run(q, still=True, cash=cash)["w"]
    return float(w.iloc[-1] / cash - 1) / ((w.index[-1] - w.index[0]).days / 365.25)


def habits(book: Book, q: float) -> pd.DataFrame:
    """Один и тот же риск, если прибыль добавлять каждый день, раз в квартал или никогда."""
    rows = []
    for name, how in (
        ("никогда", {"still": True}),
        ("каждый квартал", {"reinvest": "квартал"}),
        ("каждый день", {"reinvest": "день"}),
    ):
        row: list[Any] = [name]
        for late in (False, True):
            x = V.Account(book, "G6", late)
            got = x.run(q, **how)  # type: ignore[arg-type]
            rate = flat(x, q) if name == "никогда" else got["CAGR"]
            row += [rate * 100, got["просадка"] * 100, got["w"].iloc[-1] / 1e6, got["n"].max()]
        rows.append(row)
    cols = [f"{k} ({p})" for p in (OLD, NEW) for k in ("доход в год, %", "просадка, %", "счёт в конце, млн ₽", "больше всего контрактов")]  # fmt: skip
    return pd.DataFrame(rows, columns=["когда добавляем прибыль", *cols])


def main() -> None:
    with ProcessPoolExecutor(4) as run:
        ks = dict(zip(g6.TEAM, run.map(g6.Market, g6.TEAM), strict=True))
    t = g6.backtest(ks)
    book = Book(t, ks)
    check = (book.legs("шаг цены, без комиссий") * book.scale).to_numpy()
    print("сумма по дням равна сумме частей:", np.allclose(check, t.r), flush=True)
    if not honest(ks):
        raise RuntimeError("Сигналы зависят от будущего")
    print("будущее не влияет на сигналы", flush=True)
    saved = g6.OUT / "chance.pkl"  # самая долгая часть, полторы минуты
    if saved.exists() and "--fast" in sys.argv:
        draws = pd.read_pickle(saved)
    else:
        with ProcessPoolExecutor(4) as run:
            draws = list(run.map(chance, [(ks, s) for s in range(-1, 200)], chunksize=5))
        pd.to_pickle(draws, saved)
    print(
        "случайные входы:",
        draws[0],
        np.percentile([d[0] for d in draws[1:]], [5, 50, 95]),
        flush=True,
    )
    d = V.study(book, "G6")
    plain = Book(t, ks)
    plain.t["risk"] = plain.plain
    d["lots"] = V.lots_today(plain, "G6", d["plan"]["q"]).drop(
        columns="комиссии за вход и выход, ₽"
    )
    d["flat"] = {
        n: flat(V.Account(book, "G6", late), d["plan"]["q"])
        for n, late in ((OLD, False), (NEW, True))
    }
    d["habits"] = habits(book, d["plan"]["q"])
    x = book.daily()
    old = x[x.index < V.CUT].to_numpy()
    c = d["trades"]
    kc = cleaned(ks)
    clean = Book(g6.backtest(kc), kc)
    d["clean"] = {
        "plan": V.plan(clean, "G6"),
        "features": V.features(clean, "G6"),
        "daily": clean.daily(),
    }
    rows = [
        family(old, "портфель, по дням"),
        family(clean.daily()[lambda v: v.index < V.CUT].to_numpy(), "он же без печати 08.06.2018"),
    ]
    rows += [
        family(c.r[~c.oos & (c.side == s)].to_numpy(), n)
        for s, n in ((1, "Long, сделки"), (-1, "Short, сделки"))
    ]
    rows += [family(c.r[~c.oos & (c.asset == a)].to_numpy(), f"{a}, сделки") for a in g6.TEAM]
    d |= {
        "family": pd.DataFrame(rows), "family_new": family(x[x.index >= V.CUT].to_numpy(), "портфель"),
        "spaces": spaces(book), "drift": drift(x), "chance": draws, "compare": g6.compare(t), "legs": t,
        "luck": {k: luck(v) for k, v in (("всё", x.to_numpy()), (OLD, old))},
        "ledger": {k: book.ledger(k) for k in V.COSTS}, "daily_cost": {k: book.daily("G6", k) for k in V.COSTS},
        "by_asset": {k: book.trades("G6", k).groupby("asset").r.sum() for k in V.COSTS},
        "sides": {s: V.priced(book.p)[book.t.side.to_numpy()[book.p["row"]] == s].groupby(book.p.day).sum().reindex(book.days).fillna(0) for s in (1, -1)},
    }  # fmt: skip
    six = V.Book()
    d["others"] = {
        g: {"plan": V.plan(six, g), "features": V.features(six, g), "daily": six.daily(g)}
        for g in ("BB", *V.SYSTEMS)
    }
    pd.to_pickle(d, g6.OUT / "study.pkl")
    pd.set_option("display.width", 220, "display.max_columns", 40)
    for k in ("features", "family", "costs", "after", "spaces"):
        print(d[k].round(3).to_string(), "\n")
    print(
        d["plan"]["grid"].round(3).to_string(),
        d["plan"]["q"],
        "\n",
        d["plan"]["models"].round(1).to_string(),
    )
    print(
        "без печати:",
        d["clean"]["plan"]["q"],
        d["clean"]["plan"]["grid"].iloc[1:8].round(3).to_string(),
        d["clean"]["features"].loc["Шарп"].to_dict(),
    )
    print(
        d["luck"]["всё"].round(4).to_string(),
        "\n",
        d["lots"].round(0).to_string(),
        "\n",
        d["plan"]["hard"],
    )


if __name__ == "__main__":
    main()
