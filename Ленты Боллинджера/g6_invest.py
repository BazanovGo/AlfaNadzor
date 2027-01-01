"""Доказательства и портфель для презентации G6.

python "Ленты Боллинджера/g6_invest.py" [tests|portfolio] — после g6_vince.py, по минуте на часть.
Настройки здесь меняют, чтобы проверить устойчивость, а не чтобы выбрать лучшие.
"""

import copy
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import g6
import g6_vince as W  # первым: добавляет пути
import numpy as np
import pandas as pd
import vince as V

Array = np.ndarray
# Каждое число правила сдвинуто примерно на четверть в обе стороны, по одному.
SHIFTS: list[tuple[str, str, str, tuple[float, float]]] = [
    ("период средней и полос", "bands", "period", (15, 25)),
    ("ширина полос, σ", "bands", "width", (1.5, 2.5)),
    ("порог наклона", "entry", "slope", (0.0375, 0.0625)),
    ("порог узкого канала", "entry", "rank", (0.075, 0.125)),
    ("объём кульминации", "entry", "climax_volume", (1.5, 2.5)),
    ("дневная средняя", "daily", "period", (15, 25)),
    ("период ATR", "", "atr", (15, 25)),
    ("период ADX", "", "adx", (10, 18)),
    ("рост ADX для добавления", "add", "adx", (1.5, 2.5)),
    ("откат до добавления", "add", "mae", (0.19, 0.31)),
    ("защита прибыли, ATR", "protect", "atr", (4.5, 7.5)),
    ("продление Short, баров", "short", "extend", (4, 8)),
    ("лимит портфеля", "", "limit", (4, 6)),
]
SYSTEMS = ["G6", *V.SYSTEMS]
LIMITS = (0.15, 0.50)
GRID = np.r_[
    np.arange(2, 16) * 0.00025, V.RISKS[V.RISKS > 0.004]
]  # мелкий шаг внизу, выше — как в отчёте по Винсу


def shifted(job: tuple[str, str, float]) -> tuple[float, float, float, float, int]:
    """Шарп и средняя сделка после тарифа, если изменить одно число правила."""
    group, key, value = job
    saved = copy.deepcopy(g6.CFG)
    try:
        if key:
            (g6.CFG[group] if group else g6.CFG)[key] = value
        ks = {a: g6.Market(a) for a in g6.TEAM}
        book = W.Book(g6.backtest(ks, limit=g6.CFG["limit"]), ks)
    finally:
        g6.CFG.clear()
        g6.CFG.update(saved)
    x, t = book.daily(), book.trades()
    old = x.index < V.CUT
    return (
        V.sharpe(x[old].to_numpy()),
        V.sharpe(x[~old].to_numpy()),
        V.sharpe(x.to_numpy()),
        float(t.r.mean()),
        len(t),
    )


def tests() -> None:
    jobs = [("", "", 0.0)] + [(g, k, v) for _, g, k, pair in SHIFTS for v in pair]
    with ProcessPoolExecutor(4) as run:
        got = list(run.map(shifted, jobs))
    names = [("исходные настройки", "")] + [
        (n, f"{v:g}".replace(".", ",")) for n, _, _, pair in SHIFTS for v in pair
    ]
    d = pd.DataFrame(
        [(*n, *g) for n, g in zip(names, got, strict=True)],
        columns=[
            "число",
            "значение",
            "Шарп 2015–23",
            "Шарп 2024–26",
            "Шарп",
            "R на сделку",
            "сделок",
        ],
    )
    d.to_pickle(g6.OUT / "shifts.pkl")
    print(d.round(3).to_string())


# --- Портфель


class Mix:
    """G6 и шесть систем проекта одной книгой. Вес системы — обратный её колебаниям на 2015–2023."""

    def __init__(self) -> None:
        ks = {a: g6.Market(a) for a in g6.TEAM}
        one, six = W.Book(pd.read_pickle(g6.OUT / "legs.pkl"), ks), V.Book()
        days = pd.DatetimeIndex(sorted(set(one.days) | set(six.days)))
        raw = {"G6": one.daily()} | {s: six.daily(s) for s in V.SYSTEMS}
        self.raw = pd.DataFrame(raw).reindex(days).fillna(0)
        w = 1 / self.raw[self.raw.index < V.CUT].std()
        self.w = w / w["G6"]
        shift = len(six.t)
        p = pd.concat([six.p, one.p.assign(row=one.p["row"] + shift)], ignore_index=True)
        self.t = pd.concat([six.t, one.t], ignore_index=True)
        k = self.t.system.map(self.w).to_numpy()
        self.t["risk"] = self.t.risk / k
        for c in ("gross", "legs", "fee"):
            p[c] *= k[p["row"]]
        self.p, self.days = p.sort_values(["day", "row"], ignore_index=True), days


def choose(book: Any, group: str, limit: float, cash: float) -> dict[str, Any]:
    """Наибольший риск под предел просадки. Решение — только по 2015–2023."""
    old, new = V.Account(book, group, False), V.Account(book, group, True)
    rows = []
    for q in GRID:
        flat = old.run(q, still=True, cash=cash)["r"]
        deep, grow = [], []
        for method in V.MIXES:
            d, w = V.paths(flat, 3, method, 10_000)
            deep.append(float((d > limit).mean()))
            grow.append(float(np.median(w[:, -1])))
        i, o = old.run(q, cash=cash), new.run(q, cash=cash)
        rows.append(
            {"риск": q, "P": max(deep), "рост": min(grow)}
            | {
                f"{k}: {n}": v[k]
                for n, v in (("было", i), ("стало", o))
                for k in ("CAGR", "просадка", "урезано", "без контракта")
            }
        )
    x = pd.DataFrame(rows)
    ok = x[(x.P <= V.CFG["account"]["chance"]) & (x["просадка: было"] <= limit)]
    ok = ok[ok.index <= x["рост"].idxmax()]
    if ok.empty:
        return {"grid": x, "q": None}
    q = float(ok["риск"].max())
    return {
        "grid": x,
        "q": q,
        "flat": {n: W.flat(a, q, cash) for n, a in (("было", old), ("стало", new))},
        "row": x.set_index("риск").loc[q],
        "was": old.run(q, cash=cash)["w"] / cash,
        "now": new.run(q, cash=cash)["w"] / cash,
    }


def portfolio() -> None:
    V.GROUPS |= {"G6": ["G6"], "шесть": V.SYSTEMS, "семь": SYSTEMS}
    mix = Mix()
    out: dict[str, Any] = {"raw": mix.raw, "w": mix.w, "plans": {}}
    for g in ("G6", "шесть", "семь"):
        for cash in (1e6, 1e7):
            for limit in LIMITS:
                out["plans"][g, cash, limit] = r = choose(mix, g, limit, cash)
                print(
                    g,
                    f"{cash:.0e}",
                    limit,
                    r["q"],
                    "" if r["q"] is None else r["row"].round(3).to_dict(),
                    flush=True,
                )
    x = mix.raw * mix.w
    for g, use in (("G6", ["G6"]), ("шесть", V.SYSTEMS), ("семь", SYSTEMS)):
        s = x[use].sum(axis=1)
        print(
            g,
            [
                round(V.sharpe(s[u].to_numpy()), 2)
                for u in (s.index < V.CUT, s.index >= V.CUT, s.index >= s.index[0])
            ],
        )
    print(mix.w.round(2).to_dict(), "\n", x.corr().round(2).to_string())
    pd.to_pickle(out, g6.OUT / "portfolio.pkl")


if __name__ == "__main__":
    what = sys.argv[1:] or ["tests", "portfolio"]
    if "tests" in what:
        tests()
    if "portfolio" in what:
        portfolio()
