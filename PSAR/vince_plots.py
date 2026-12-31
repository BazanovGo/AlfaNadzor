"""Графики и таблицы ноутбуков о размере позиции. Данные — data/vince/vince.pkl, см. vince.py."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import vince as V
from plots import table
from psar_charts import BLUE, GRAY, HEAT, INK, ORANGE, SOFT, ru, title

NAMES = {
    "BB_H1": "Канал H1", "BB_H4": "Канал H4", "BB": "Канал H1 + H4", "SAR_H4": "SAR по тренду H4", "SMA_H4": "SMA(200) H4",
    "EMA_H4": "EMA 20/80 H4", "ADX_H1": "Пробой с ADX H1", "ALL": "Все шесть сразу",
}  # fmt: skip
OLD, NEW = "2015–2023", "2024–2026"
WHOLE = ["сделок", "убытков подряд, максимум"]


def keep(folder: str, name: str) -> None:
    """График для страницы на GitHub. Остальные живут только в ноутбуке."""
    path = V.ROOT / folder / "charts" / f"{name}.png"
    plt.savefig(path, dpi=130, bbox_inches="tight", pad_inches=0.15)


def shade(ax: Any, end: Any) -> None:
    ax.axvspan(V.CUT, end, color="#f1f1f1", zorder=0)
    ax.axhline(0, color=INK, lw=0.7)


def fig_equity(g: str) -> None:
    """Слева деньги правила в R, справа итог каждого года по инструментам."""
    d = V.load(g)
    x, t = d["daily"], d["trades"]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(15, 4.8), width_ratios=[1.25, 1], layout="constrained"
    )
    title(fig, f"{NAMES[g]}: накопленный результат после издержек и итог по годам, R")
    top = x.cumsum()
    a.plot(top.index, top, color=BLUE, lw=1.8)
    a.fill_between(top.index, top, top.cummax(), color=ORANGE, alpha=0.35, lw=0)
    shade(a, top.index[-1])
    a.set_ylabel("сумма, R")
    f = d["features"].loc["Шарп"]
    a.text(0.02, 0.93, f"Шарп {ru(f[OLD])} → {ru(f[NEW])}", transform=a.transAxes, color=INK)
    y = (
        t.assign(year=t.entry.dt.year)
        .pivot_table(index="asset", columns="year", values="r", aggfunc="sum")
        .loc[V.TEAM]
    )
    top_ = float(np.nanpercentile(np.abs(y), 95))
    b.imshow(y, cmap=HEAT, vmin=-top_, vmax=top_, aspect="auto")
    for (i, j), v in np.ndenumerate(y.to_numpy()):
        if np.isfinite(v):
            b.text(
                j,
                i,
                ru(v, 0 if abs(v) >= 10 else 1),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(v) > 0.6 * top_ else INK,
            )
    b.set_xticks(range(y.shape[1]), [str(c)[2:] for c in y.columns])
    b.set_yticks(range(len(y)), y.index)
    b.set_xlabel("год входа")
    b.grid(visible=False)


def fig_deals(g: str) -> None:
    """Распределение сделок и что останется без лучших."""
    t = V.load(g)["trades"]
    r = t.r[~t.oos].to_numpy()
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.2), layout="constrained")
    title(fig, f"{NAMES[g]}: обычная сделка и редкие большие, {OLD}")
    low, high = np.floor(max(r.min(), -4) * 4) / 4, np.percentile(r, 99.5)
    edges = np.arange(low, high + 0.25, 0.25 if high < 8 else 0.5)
    v = np.clip(r, edges[0], edges[-1])
    for use, color, label in ((v <= 0, ORANGE, "убыток"), (v > 0, BLUE, "прибыль")):
        a.hist(v[use], edges, color=color, label=label, rwidth=0.9)
    a.axvline(r.mean(), color=INK, lw=1.4)
    a.annotate(
        f"среднее {ru(r.mean(), 3)} R",
        (r.mean(), a.get_ylim()[1] * 0.92),
        (8, 0),
        textcoords="offset points",
    )
    a.set_xlabel("результат сделки, R (последний столбик — всё, что больше)")
    a.set_ylabel("сделок")
    a.legend(frameon=False)
    s = np.sort(r)[::-1]
    share = np.arange(len(s) + 1) / len(s) * 100
    left = np.append(s.sum(), s.sum() - np.cumsum(s))
    use = share <= 12
    b.plot(share[use], left[use], color=BLUE, lw=2)
    b.axhline(0, color=INK, lw=0.8)
    zero = V.gone(r)
    b.plot(zero, 0, "o", color=ORANGE, ms=8)
    b.annotate(
        f"без {ru(zero, 1)}% лучших сделок прибыли нет",
        (zero, 0),
        (10, 12),
        textcoords="offset points",
    )
    b.set_xlabel("сколько лучших сделок убрали, %")
    b.set_ylabel("осталось, R")


def fig_f(g: str) -> None:
    """Рост капитала и просадка в зависимости от риска на сделку."""
    d = V.load(g)
    x = d["daily"]
    old, new = (x[(x.index >= V.CUT) == late].to_numpy() for late in (False, True))
    star, q = d["star"], d["plan"]["q"]
    grid = np.linspace(0, min(star * 1.9, 0.98 / -old.min()), 160)
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.4), layout="constrained")
    title(fig, f"{NAMES[g]}: цена лишнего риска. Дробные контракты, без учёта ГО")
    for y, color, name in ((old, BLUE, OLD), (new, ORANGE, NEW)):
        a.plot(
            grid * 100,
            (np.exp(V.growth(y, grid) * V.YEAR) - 1) * 100,
            color=color,
            lw=2,
            label=name,
        )
        deep = [
            V.drawdown(np.exp(np.append(0, np.cumsum(np.log(np.maximum(1 + v * y, 1e-9)))))).max()
            * 100
            for v in grid
        ]
        b.plot(grid * 100, deep, color=color, lw=2, label=name)
    peak = (np.exp(V.growth(old, np.array([star]))[0] * V.YEAR) - 1) * 100
    best = max(peak, (np.exp(V.growth(new, grid).max() * V.YEAR) - 1) * 100)
    a.set_ylim(-0.35 * best, 1.15 * best)
    a.axhline(0, color=INK, lw=0.8)
    b.axhline(50, color=INK, lw=0.9, ls=":")
    b.text(grid[-1] * 100, 47, "предел 50%", ha="right", va="top", color=INK)
    for ax in (a, b):
        ax.axvline(star * 100, color=GRAY, lw=1.4, ls="--")
        ax.axvline(q * 100, color=INK, lw=1.4)
        ax.set_xlabel("риск на 1 R, % капитала")
    a.text(star * 100, a.get_ylim()[1] * 0.97, " полное f", color=SOFT, va="top")
    a.text(q * 100, -0.32 * best, " выбрано для счёта", color=INK)
    a.set_ylabel("средний рост в год, %")
    b.set_ylabel("наибольшая просадка, %")
    b.set_ylim(0, 102)
    a.legend(frameon=False, loc="lower right")


def fig_plan(g: str) -> None:
    """Счёт 1 млн: что меняется с ростом риска."""
    p = V.load(g)["plan"]
    x, q = p["grid"], p["q"] * 100
    at = x["риск"] * 100
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")
    title(fig, f"{NAMES[g]}: счёт 1 млн ₽, целые контракты и ГО")
    a.plot(at, x["CAGR: было"] * 100, "o-", color=BLUE, lw=2, label=OLD)
    a.plot(at, x["CAGR: стало"] * 100, "s--", color=ORANGE, lw=2, label=NEW)
    a.plot(at, x["рост"] * 100, "^:", color=GRAY, lw=1.6, label="медиана Monte Carlo, 3 года")
    a.set_title("доход в год, %")
    b.plot(at, x["просадка: было"] * 100, "o-", color=BLUE, lw=2, label=OLD)
    b.plot(at, x["просадка: стало"] * 100, "s--", color=ORANGE, lw=2, label=NEW)
    b.plot(at, x["P"] * 100, "^:", color=INK, lw=1.6, label="шанс просадки > 50% за 3 года")
    b.axhline(50, color=INK, lw=0.8, ls=":")
    b.set_title("просадка и её шанс, %")
    c.plot(at, x["урезано: было"] * 100, "o-", color=BLUE, lw=2, label="урезано: не хватило ГО")
    c.plot(
        at,
        x["без контракта: было"] * 100,
        "s--",
        color=GRAY,
        lw=2,
        label="пропущено: меньше контракта",
    )
    c.set_title(f"сделок, %, {OLD}")
    for ax in (a, b, c):
        ax.axvline(q, color=INK, lw=1.2, zorder=0)
        ax.set_xlabel("риск на 1 R, % счёта")
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        ax.legend(frameon=False, fontsize=8, loc="best")


def fig_account(g: str) -> None:
    """Счёт на истории и веер возможного будущего."""
    p = V.load(g)["plan"]
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.4), width_ratios=[1.3, 0.8, 1], layout="constrained"
    )
    title(fig, f"{NAMES[g]}: 1 млн ₽ при риске {ru(p['q'] * 100)}% на 1 R, млн ₽")
    for ax, w, name, color in zip(
        axes, (p["was"], p["now"]), (OLD, NEW), (BLUE, ORANGE), strict=False
    ):
        ax.plot(w.index, w, color=color, lw=1.6)
        ax.fill_between(w.index, w, np.maximum(w.cummax(), V.CASH), color=color, alpha=0.2, lw=0)
        ax.set_yscale("log")
        ax.set_title(name)
        ax.axhline(V.CASH, color=INK, lw=0.7)
        steps = [0.5, 0.6, 0.7, 0.8, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50]
        low, high = w.min() / 1e6 * 0.95, w.max() / 1e6 * 1.05
        fit = [v for v in steps if low <= v <= high]
        ax.set_yticks([v * 1e6 for v in fit], [f"{v:g}".replace(".", ",") for v in fit])
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
    axes[1].xaxis.set_major_locator(plt.matplotlib.dates.YearLocator())
    ax, fan = axes[2], p["fan"]
    at = np.arange(fan.shape[1] + 1) / 12
    lines = {k: np.append(1, np.percentile(fan, k, axis=0)) for k in (5, 25, 50, 75, 95)}
    ax.fill_between(at, lines[5], lines[95], color=BLUE, alpha=0.15, lw=0)
    ax.fill_between(at, lines[25], lines[75], color=BLUE, alpha=0.3, lw=0)
    ax.plot(at, lines[50], color=BLUE, lw=2)
    ax.axhline(1, color=INK, lw=0.7)
    for k in (5, 50, 95):
        ax.annotate(
            ru(lines[k][-1], 1),
            (at[-1], lines[k][-1]),
            (4, 0),
            textcoords="offset points",
            va="center",
        )
    ax.set_title("20 000 случайных будущих")
    ax.set_xlabel("лет")
    ax.set_xlim(0, 3.25)


def fig_compare() -> None:
    """Все системы на одном счёте при своём допустимом риске."""
    rows = compare_rows()
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.6), sharey=True, layout="constrained")
    title(fig, "Счёт 1 млн ₽: доход в год и просадка каждой системы при допустимом для неё риске")
    y = np.arange(len(rows))[::-1]
    for ax, what in ((a, "CAGR"), (b, "просадка")):
        for k, name, color, shift in (
            (f"{what}: было", OLD, BLUE, 0.19),
            (f"{what}: стало", NEW, ORANGE, -0.19),
        ):
            v = rows[k] * 100
            ax.barh(y + shift, v, 0.34, color=color, label=name)
            for i, z in zip(y, v, strict=True):
                ax.text(z, i + shift, f" {ru(z, 0)}%", va="center", fontsize=8.5)
        ax.margins(x=0.1)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("доход в год, %" if what == "CAGR" else "наибольшая просадка, %")
    a.set_yticks(
        y,
        [f"{NAMES[g]}\nриск {ru(q * 100)}%" for g, q in zip(rows.index, rows["риск"], strict=True)],
    )
    b.axvline(50, color=INK, lw=0.9, ls=":")
    b.legend(frameon=False, loc="lower right")


def compare_rows() -> pd.DataFrame:
    out = {}
    for g in ("BB", "BB_H1", "BB_H4", "SAR_H4", "SMA_H4", "EMA_H4", "ADX_H1", "ALL"):
        p = V.load(g)["plan"]
        out[g] = p["grid"].set_index("риск", drop=False).loc[p["q"]]
    return pd.DataFrame(out).T.astype(float)


# --- Таблицы


def t_features(g: str) -> Any:
    d = V.load(g)["features"]
    text = pd.DataFrame(
        {c: [ru(v, 0 if i in WHOLE else 3 if i.startswith("p ") or "R" in i or "связь" in i else 2) for i, v in d[c].items()] for c in d},
        index=d.index,
    )  # fmt: skip
    for name in ("ожидание", "Шарп"):
        head = [i for i in text.index if i.startswith(name) and "95%" not in i][0]
        for c in text:
            text.loc[head, c] += (
                f" ({text.loc[f'{name}, 95%: от', c]} … {text.loc[f'{name}, 95%: до', c]})"
            )
        text = text.drop([f"{name}, 95%: от", f"{name}, 95%: до"])
    return text.rename(
        index={"ожидание на сделку, R": "ожидание на сделку, R (95%)", "Шарп": "Шарп (95%)"}
    ).style


def named(d: pd.DataFrame) -> pd.DataFrame:
    return (
        d.assign(**{"система": d["система"].map(NAMES)})
        if d["система"].nunique() > 1
        else d.drop(columns="система")
    )


def t_optimum(g: str) -> Any:
    d = V.load(g)["optimum"].copy()
    for k, v in NAMES.items():
        d["ряд"] = d["ряд"].str.replace(
            f"{k} · ", f"{v} · " if len(V.GROUPS[g]) > 1 else "", regex=False
        )
    return table(d, 1, c1=2, c2=2)


def t_costs(g: str) -> Any:
    return table(V.load(g)["costs"], 2, c1=3, c3=3)


def t_after(g: str) -> Any:
    return table(V.load(g)["after"], 3, c4=1)


def t_models(g: str) -> Any:
    return table(V.load(g)["plan"]["models"], 0)


def t_lots(g: str) -> Any:
    d = named(V.load(g)["lots"]).rename(columns={"комиссии за вход и выход, ₽": "комиссии, ₽"})
    for c in d:
        d[c] = d[c].map(lambda v: (v if isinstance(v, str) else ru(v, 0)).replace(" ", "\u00a0"))
    return table(d)


def t_hard(g: str) -> Any:
    cols = [
        "обеспечение",
        "доход, % (2015–23)",
        "просадка, %",
        "урезано, %",
        "доход, % (2024–26)",
        "просадка, % ",
        "урезано, % ",
    ]
    return table(pd.DataFrame(V.load(g)["plan"]["hard"], columns=cols), 0)


def t_plan(g: str) -> Any:
    x = V.load(g)["plan"]["grid"]
    d = pd.DataFrame({
        "риск на 1 R, %": x["риск"] * 100, "доход, % (2015–23)": x["CAGR: было"] * 100, "просадка, %": x["просадка: было"] * 100,
        "доход, % (2024–26)": x["CAGR: стало"] * 100, "просадка, % ": x["просадка: стало"] * 100,
        "шанс просадки > 50% за 3 года, %": x["P"] * 100, "урезано из-за ГО, %": x["урезано: было"] * 100,
    })  # fmt: skip
    return table(d, 0, c0=2, c5=1)


def t_compare() -> Any:
    x = compare_rows()
    d = pd.DataFrame({
        "система": [NAMES[g] for g in x.index], "риск на 1 R, %": x["риск"] * 100,
        "Шарп 2015–23": [V.load(g)["features"].loc["Шарп", OLD] for g in x.index], "Шарп 2024–26": [V.load(g)["features"].loc["Шарп", NEW] for g in x.index],
        "доход, % (2015–23)": x["CAGR: было"] * 100, "просадка, %": x["просадка: было"] * 100,
        "доход, % (2024–26)": x["CAGR: стало"] * 100, "просадка, % ": x["просадка: стало"] * 100, "урезано из-за ГО, %": x["урезано: было"] * 100,
    })  # fmt: skip
    return table(d, 0, c1=2, c2=2, c3=2)
