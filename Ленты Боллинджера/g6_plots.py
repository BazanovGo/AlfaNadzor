"""Графики и таблицы ноутбука G6_Vince_report. Данные — data/g6/study.pkl, см. g6_vince.py."""

import sys
from functools import cache
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "PSAR")]

import g6  # noqa: E402
import vince as V  # noqa: E402
import vince_plots as P  # noqa: E402
from plots import table  # noqa: E402
from psar_charts import BLUE, GRAY, INK, ORANGE, SOFT, ru, title  # noqa: E402

V.GROUPS["G6"] = ["G6"]
P.NAMES["G6"] = "G6, ленты Боллинджера"
OLD, NEW = P.OLD, P.NEW
STEP_ONLY, TWICE = "шаг цены, без комиссий", "два шага, без комиссий"
BASE, ALFA = STEP_ONLY, "Альфа по PDF: шаг + 2 сбора"


@cache
def study() -> dict[str, Any]:
    out: dict[str, Any] = pd.read_pickle(g6.OUT / "study.pkl")
    return out


V.load = lambda g: study() if g == "G6" else study()["others"][g]


def rows_() -> pd.DataFrame:
    out = {}
    for g in ("G6", "BB", "BB_H1", "BB_H4", "SAR_H4", "SMA_H4", "EMA_H4", "ADX_H1"):
        p = V.load(g)["plan"]
        out[g] = p["grid"].set_index("риск", drop=False).loc[p["q"]]
    return pd.DataFrame(out).T.astype(float)


P.compare_rows = rows_


def t_lots(_: str) -> Any:
    d = study()["lots"].drop(columns="система")
    for c in d:
        d[c] = d[c].map(lambda v: (v if isinstance(v, str) else ru(v, 0)).replace(" ", "\u00a0"))
    return table(d)


P.t_lots = t_lots


def fig_match() -> None:
    """Наш расчёт против опубликованного журнала."""
    d = study()
    p = pd.read_csv(g6.LEDGER / "portfolio_daily.csv", parse_dates=["day"]).set_index("day").net_R
    x = d["ledger"][STEP_ONLY]
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.6), width_ratios=[1.4, 1], layout="constrained")
    title(fig, "Независимый расчёт против журнала исследования, R журнала")
    a.plot(p.index, p.cumsum(), color=ORANGE, lw=3.5, label=f"журнал: {ru(p.sum(), 1)} R")
    a.plot(x.index, x.cumsum(), color=BLUE, lw=1.3, label=f"наш расчёт: {ru(x.sum(), 1)} R")
    a.axhline(0, color=INK, lw=0.7)
    a.legend(frameon=False, loc="upper left")
    a.set_ylabel("сумма, R")
    c = d["compare"].iloc[1:]
    y = np.arange(len(c))[::-1]
    for k, name, color, s in (
        ("R журнала", "журнал", ORANGE, 0.19),
        ("R у нас", "наш расчёт", BLUE, -0.19),
    ):
        b.barh(y + s, c[k], 0.34, color=color, label=name)
        for i, v in zip(y, c[k], strict=True):
            b.text(v, i + s, f" {ru(v, 0)}", va="center", fontsize=9)
    b.set_yticks(y, c["рынок"])
    b.grid(axis="y", visible=False)
    b.margins(x=0.1)
    b.set_xlabel("итог рынка, R")


def fig_costs() -> None:
    """Сколько съедают издержки."""
    d = study()["daily_cost"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.6), width_ratios=[1.4, 1], layout="constrained")
    title(fig, "Цена исполнения: одни и те же сделки при разных издержках, 1 R = 3 ATR")
    names = {
        "до издержек": "без издержек",
        STEP_ONLY: "1 шаг цены: наш расчёт",
        TWICE: "2 шага цены",
        ALFA: "для сравнения: тариф Альфы",
    }
    colors = {"до издержек": GRAY, STEP_ONLY: BLUE, TWICE: ORANGE, ALFA: INK}
    for k, name in names.items():
        s = d[k].cumsum()
        a.plot(s.index, s, color=colors[k], lw=2.4 if k == BASE else 1.5, label=name)
        a.annotate(
            ru(s.iloc[-1], 0),
            (s.index[-1], s.iloc[-1]),
            (4, 0),
            textcoords="offset points",
            va="center",
        )
    P.shade(a, d[BASE].index[-1])
    a.margins(x=0.04)
    a.legend(frameon=False, loc="upper left")
    a.set_ylabel("сумма, R")
    y = np.arange(5)[::-1]
    book = study()["by_asset"]
    for (k, name), s in zip(
        [(STEP_ONLY, "1 шаг цены"), (TWICE, "2 шага цены")], (0.19, -0.19), strict=True
    ):
        v = book[k].reindex(g6.TEAM)
        b.barh(y + s, v, 0.34, color=colors[k], label=name)
        for i, z in zip(y, v, strict=True):
            b.text(max(z, 0), i + s, f" {ru(z, 0)}", va="center", fontsize=9)
    b.axvline(0, color=INK, lw=0.7)
    b.set_yticks(y, g6.TEAM)
    b.grid(axis="y", visible=False)
    b.margins(x=0.1)
    b.set_xlabel("итог рынка за 2015–2026, R")
    b.legend(frameon=False, loc="best")


def fig_sides() -> None:
    d = study()
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.3), width_ratios=[1.2, 1, 1], layout="constrained"
    )
    title(fig, "Кто приносит деньги: стороны, случайность и длина серий")
    a, b, c = axes
    for s, name, color in ((1, "Long", BLUE), (-1, "Short", ORANGE)):
        x = d["sides"][s].cumsum()
        a.plot(x.index, x, color=color, lw=1.8, label=f"{name}: {ru(x.iloc[-1], 0)} R")
    P.shade(a, x.index[-1])
    a.legend(frameon=False, loc="upper left")
    a.set_ylabel("сумма после издержек, R")
    r = np.array([v[0] for v in d["chance"]])
    b.hist(r[1:], 24, color=GRAY, label="200 портфелей\nсо случайным входом")
    b.axvline(r[0], color=BLUE, lw=2.2)
    b.text(r[0], b.get_ylim()[1] * 0.9, f"G6: {ru(r[0], 0)} R ", ha="right", color=INK)
    b.set_xlabel("итог до издержек, R журнала")
    b.legend(frameon=False, loc="center right", bbox_to_anchor=(0.97, 0.55))
    t = d["trades"].sort_values("entry")
    runs: list[int] = []
    for _, g in t.groupby("asset"):
        lose = (g.r <= 0).to_numpy()
        edge = np.flatnonzero(np.r_[True, lose[1:] != lose[:-1], True])
        runs += [int(n) for n, f in zip(np.diff(edge), edge[:-1], strict=True) if lose[f]]
    n = np.bincount(runs)[1:]
    share = float((t.r <= 0).mean())
    k = np.arange(1, len(n) + 1)
    c.bar(k, n, color=ORANGE, width=0.75, label="в истории")
    c.plot(
        k,
        n.sum() * (1 - share) * share ** (k - 1),
        "o-",
        color=INK,
        ms=3.5,
        lw=1,
        label="если бы сделки не помнили прошлого",
    )
    c.set_yscale("log")
    c.set_ylim(0.5, n.max() * 2)
    c.set_xlabel("убытков подряд на одном рынке")
    c.set_ylabel("сколько раз")
    c.legend(frameon=False, loc="upper right")


def fig_drift() -> None:
    d = study()
    x = d["drift"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.4), layout="constrained")
    title(fig, "Оптимум видно только задним числом, а общий размер надёжнее подбора по рынкам")
    a.step(
        x.index, x["два года"], color=ORANGE, lw=1.8, where="post", label="по двум прошлым годам"
    )
    a.step(
        x.index, x["вся история"], color=BLUE, lw=2.2, where="post", label="по всей прошлой истории"
    )
    a.axhline(d["plan"]["q"] * 100, color=INK, lw=1.2, label="выбрано для счёта")
    a.set_ylabel("оптимальный риск на 1 R, %")
    a.set_ylim(0)
    a.legend(frameon=False, loc="best")
    s = d["spaces"]
    y = np.arange(len(s))[::-1]
    for k, color, shift, name in (
        (f"рост в год, % ({NEW})", BLUE, 0.19, "рост в год, %"), (f"просадка, % ({NEW})", ORANGE, -0.19, "просадка, %"),
    ):  # fmt: skip
        v = s[k].clip(-100, 160)
        b.barh(y + shift, v, 0.34, color=color, label=name)
        for i, z, real in zip(y, v, s[k], strict=True):
            b.text(max(z, 0), i + shift, f" {ru(real, 0)}%", va="center", fontsize=9)
    b.axvline(0, color=INK, lw=0.7)
    b.set_yticks(y, [v.replace(", ", ",\n") for v in s["способ"]])
    b.set_xlim(-110, 200)
    b.grid(axis="y", visible=False)
    b.set_xlabel(f"что вышло в {NEW}, риски подобраны на {OLD}")
    b.legend(frameon=False, loc="lower right")


def t_habits() -> Any:
    """Сводка: доход, просадка и итог счёта при разной частоте реинвестирования."""
    return table(study()["habits"], 0, c3=1, c7=1)


def t_match() -> Any:
    d = study()["compare"].copy()
    for c in ("выход совпал", "вес совпал"):
        d[c] *= 100
    d = d.rename(
        columns={
            "в журнале": "частей в журнале",
            "у нас": "частей у нас",
            "выход совпал": "выход совпал, %",
            "вес совпал": "вес совпал, %",
        }
    )
    return table(d.drop(columns=["R общих: журнал", "R общих: мы"]), 1, c1=0, c2=0, c3=0)


def t_family() -> Any:
    d = study()["family"].copy()
    d["исходов"] = d["исходов"].astype(int)
    d = d.drop(columns=["сигма HPR"])
    return table(d, 2, c1=0, c5=4, c6=4, c7=4, c8=3, c9=3, c11=0)


def t_spaces() -> Any:
    d = study()["spaces"].rename(columns=lambda c: c if c not in g6.TEAM else f"{c}, %")
    return table(d, 0, **{f"c{i}": 1 for i in range(1, 6)})


def t_luck() -> Any:
    d = study()["luck"]
    x = d["всё"].merge(d[OLD], on="проверено вариантов", suffixes=(" (весь период)", f" ({OLD})"))
    return table(x, 2, c0=0)


def t_sides() -> Any:
    t = study()["trades"]
    rows = []
    for name, use in (
        ("Long", t.side > 0),
        ("Short", t.side < 0),
        *((a, t.asset == a) for a in g6.TEAM),
    ):
        row: list[Any] = [name]
        for late in (False, True):
            r = t.r[use & (t.oos == late)]
            row += [len(r), r.mean(), r[r > 0].sum() / -r[r <= 0].sum(), r.sum()]
        rows.append(row)
    cols = [f"{k} ({p})" for p in (OLD, NEW) for k in ("сделок", "R на сделку", "PF", "итог, R")]
    return table(pd.DataFrame(rows, columns=["срез", *cols]), 2, c1=0, c2=3, c4=0, c5=0, c6=3, c8=0)


def hero() -> None:
    """Одна картинка для README: деньги, счёт и место среди систем."""
    d = study()
    p = d["plan"]
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.5), width_ratios=[1.25, 1, 1], layout="constrained"
    )
    title(fig, "G6 на счёте 1 млн ₽: сделки, размер и просадка")
    a, b, c = axes
    for k, name, color in ((BASE, "1 шаг цены на сторону", BLUE), (TWICE, "2 шага цены", ORANGE)):
        s = d["daily_cost"][k].cumsum()
        a.plot(s.index, s, color=color, lw=1.9, label=name)
    P.shade(a, s.index[-1])
    a.set_ylabel("сумма, R")
    a.set_title("сумма сделок, 1 R = 3 ATR")
    a.legend(frameon=False, loc="upper left")
    x = p["grid"]
    for ax, k, name in ((b, "CAGR", "доход в год, %"), (c, "просадка", "наибольшая просадка, %")):
        ax.plot(x["риск"] * 100, x[f"{k}: было"] * 100, "o-", color=BLUE, lw=2, label=OLD)
        ax.plot(x["риск"] * 100, x[f"{k}: стало"] * 100, "s--", color=ORANGE, lw=2, label=NEW)
        ax.axvline(p["q"] * 100, color=INK, lw=1.2, zorder=0)
        ax.set_title(name)
        ax.set_xlabel("риск на 1 R, % счёта")
        ax.set_ylim(0)
        ax.legend(frameon=False, loc="upper left")
    b.text(p["q"] * 100, b.get_ylim()[1] * 0.02, f" выбрано {ru(p['q'] * 100)}%", color=INK)
    c.axhline(50, color=SOFT, lw=1, ls=":")
