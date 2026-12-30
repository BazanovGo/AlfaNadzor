"""Графики и журналы первого бэктеста. python "BB Cloud/bb_trade_plots.py" — после bb_trade.py."""

import itertools

import bb_trade as T
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bb_data import HERE
from bb_plots import cells, keep, rd
from psar_charts import BLUE, GRAY, INK, ORANGE, ru, title

MAIN = ("H1", 100, "пробой")
TEAM = ["BR", "NG", "GOLD", "Si", "MXI"]
TINT = {"пробой": BLUE, "3 бара": "#1baf7a", "импульс": GRAY}


def name(key: tuple) -> str:
    return f"{key[0]}, SMA({key[1]}), {key[2]}"


def money(x: pd.Series, target: float = 0.10) -> pd.Series:
    """Кривая капитала в процентах при годовом колебании 10%, без реинвестирования."""
    return x / (x.std() * np.sqrt(T.YEAR)) * target * 100


def fig_t_equity() -> None:
    days = rd("trade")["days"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 8), sharex=True, layout="constrained")
    title(fig, "Капитал портфеля из пяти инструментов, выход через 10 баров, без комиссии")
    for ax, (f, n) in zip(axes.flat, itertools.product(T.FRAMES, T.SIZES), strict=True):
        for rule, color in TINT.items():
            x = days[f, n, rule, 10]
            label = f"{rule}, Шарп {ru(T.sharpe(x.to_numpy()))}"
            ax.plot(x.index, money(x).cumsum(), color=color, lw=1.7, label=label)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(f"{f}, период {n}")
        ax.legend(frameon=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("итог, % капитала")
    keep("t_equity")


def fig_t_random() -> None:
    r = rd("trade")
    t, luck = r["table"], r["luck"]
    at = np.flatnonzero(t["сторона"] == "обе")
    fig, ax = plt.subplots(figsize=(15, 6.6), layout="constrained")
    title(fig, "Шарп правил против тех же сделок в случайное время")
    for i, j in enumerate(at):
        row = t.iloc[j]
        low, high = np.percentile(luck[:, j], [2.5, 97.5])
        ax.plot([low, high], [-i, -i], color=GRAY, lw=7, alpha=0.45, solid_capstyle="butt")
        ax.plot(
            row["Шарп"], -i, "o", color=TINT[row["вход"]] if row["вход"] != "импульс" else INK, ms=8
        )
    ax.axvline(0, color=INK, lw=0.8)
    names = [
        f"{r.ТФ}, период {r.канал}, {r.вход}, {r.выход} баров" for r in t.iloc[at].itertuples()
    ]
    ax.set_yticks([-i for i in range(len(at))], names, fontsize=9)
    ax.set_xlabel("Шарп; серое — 95% случайных входов")
    keep("t_random")


def fig_t_years(key: tuple = MAIN) -> None:
    d = rd("trade")["trades"][key]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.4), layout="constrained")
    title(fig, f"{name(key)}, выход через 10 баров: откуда результат")
    y = d.groupby("year").r.sum()
    axes[0].bar(y.index, y, 0.65, color=np.where(y > 0, BLUE, ORANGE))
    axes[0].set_xticks(list(y.index))
    axes[0].set_title("По годам, сумма R")
    g = d.pivot_table(index="asset", columns="side", values="r", aggfunc="sum").loc[TEAM]
    x = np.arange(len(TEAM))
    axes[1].bar(x - 0.19, g[1], 0.36, color=BLUE, label="Long")
    axes[1].bar(x + 0.19, g[-1], 0.36, color=ORANGE, label="Short")
    axes[1].set_xticks(x, TEAM)
    axes[1].set_title("По инструментам и сторонам, сумма R")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.axhline(0, color=INK, lw=0.8)
        ax.grid(axis="x", visible=False)
    keep("t_years")


def runs(d: pd.DataFrame) -> list[int]:
    out: list[int] = []
    for _, x in d.groupby("asset"):
        out += [sum(1 for _ in g) for lost, g in itertools.groupby(x.r <= 0) if lost]
    return out


def fig_t_trades(key: tuple = MAIN) -> None:
    d = rd("trade")["trades"][key]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), layout="constrained")
    title(fig, f"{name(key)}, выход через 10 баров: какие это сделки")
    bins = np.arange(-3, 3.26, 0.25)
    for part, color in ((d.r[d.r <= 0], ORANGE), (d.r[d.r > 0], BLUE)):
        axes[0].hist(part.clip(-3, 3.2), bins, color=color)
    axes[0].set_title("Результат сделки, R (крайние столбцы — всё дальше)")
    best = np.sort(d.r)[::-1]
    share = np.arange(0, 21)
    left = [best[round(len(best) * s / 100) :].sum() for s in share]
    axes[1].plot(share, left, "o-", color=INK, ms=4)
    axes[1].axhline(0, color=GRAY, lw=1)
    axes[1].set_title("Сумма R, если убрать лучшие сделки")
    axes[1].set_xlabel("убрано лучших, %")
    r = np.array(runs(d))
    lost = (d.r <= 0).mean()
    length = np.arange(1, r.max() + 1)
    axes[2].bar(length, [(r == n).sum() for n in length], 0.65, color=ORANGE, label="было")
    axes[2].plot(
        length,
        len(r) * (1 - lost) * lost ** (length - 1),
        "o-",
        color=INK,
        ms=4,
        label="если бы монета",
    )
    axes[2].set_title("Серии убытков подряд")
    axes[2].set_xlabel("длина серии, сделок")
    axes[2].legend(frameon=False)
    keep("t_trades")


def fig_t_patterns() -> None:
    p = rd("trade")["patterns"]
    p = p.assign(правило=p["ТФ"] + " " + p["канал"].astype(str) + "\n" + p["вход"])
    z = p.pivot(index="признак", columns="правило", values="t").loc[T.FEATURES]
    z = z[list(dict.fromkeys(p["правило"]))]
    fig, ax = plt.subplots(figsize=(13.5, 6), layout="constrained")
    title(fig, "Чем прибыльные сделки отличались: верхняя треть признака против нижней, t")

    cells(ax, z.to_numpy(), list(z.index), list(z.columns), 4)
    keep("t_patterns")


def fig_t_trend() -> None:
    p = rd("trade")["patterns"]
    p = p[p["признак"] == "ход за 200 баров в сторону сделки, σ"]
    fig, ax = plt.subplots(figsize=(13, 4.4), layout="constrained")
    title(fig, "Вход по движению последних 200 баров и против него: средняя сделка, R")
    x = np.arange(len(p))
    for i, (key, color, label) in enumerate(
        (
            ("низ", ORANGE, "против движения"),
            ("середина", GRAY, "без движения"),
            ("верх", BLUE, "по движению"),
        )
    ):
        ax.bar(x + (i - 1) * 0.27, p[key], 0.25, color=color, label=label)
    ax.axhline(0, color=INK, lw=0.8)
    names = p["ТФ"] + ", SMA(" + p["канал"].astype(str) + ")\n" + p["вход"]
    ax.set_xticks(x, list(names))
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False)
    keep("t_trend")


def fig_t_how(key: tuple = MAIN, asset: str = "Si", when: str = "2015-08-24") -> None:
    """Канал и сделки вокруг даты."""
    import bb_core as B
    from bb_data import bars

    b = bars(key[0])[asset]
    d = rd("trade")["trades"][key]
    d = d[d.asset == asset]
    x = b.s_close.to_numpy(float)
    mid, own = B.line("SMA", x, None, key[1])
    sd = B.width("A", x, mid, own, key[1])
    start = int(b.index.searchsorted(pd.Timestamp(when, tz="Europe/Moscow"))) - 110
    at = np.arange(start, start + 230)
    fig, ax = plt.subplots(figsize=(14, 5), layout="constrained")
    title(fig, f"Как торгует правило: {asset}, {key[0]}, канал SMA({key[1]}) ± 2")
    unit = b.close.iloc[at[0]] / x[at[0]]
    ax.fill_between(
        at, (mid - 2 * sd)[at] * unit, (mid + 2 * sd)[at] * unit, color=BLUE, alpha=0.12, lw=0
    )
    ax.plot(at, mid[at] * unit, color=GRAY, lw=1.2)
    ax.plot(at, x[at] * unit, color=INK, lw=1.3)
    o = b.s_open.to_numpy(float) * unit
    for t in d[(d.signal >= at[0]) & (d.signal < at[-1] - 11)].itertuples():
        color = BLUE if t.r > 0 else ORANGE
        f, e = t.signal + 1, t.signal + 11
        ax.plot([f, e], [o[f], o[e]], color=color, lw=2.6)
        ax.plot(f, o[f], "^" if t.side > 0 else "v", color=color, ms=10)
        label = ("+" if t.r > 0 else "") + ru(t.r) + " R"
        ax.annotate(
            label, (e, o[e]), xytext=(4, 0), textcoords="offset points", fontsize=9, color=color
        )
    marks = at[::38]
    ax.set_xticks(marks, [f"{b.index[i]:%d.%m.%Y}" for i in marks])
    keep("t_how")


HEAD = {
    "entry": "вход",
    "exit": "выход",
    "side": "сторона",
    "contract": "контракт входа",
    "contract_out": "контракт выхода",
    "price_in": "цена входа",
    "price_out": "цена выхода",
    "rolls": "переходов между контрактами",
    "gross": "результат до издержек, шагов",
    "cost": "издержки, шагов",
    "net": "результат, шагов",
    "pct": "результат, % цены",
    "r": "результат, R",
    "mfe": "лучший ход, R",
    "mae": "худший ход, R",
}


def publish() -> None:
    """Журналы двух правил SMA(100) для notebooks/*/trades."""
    for frame in T.FRAMES:
        d = rd("trade")["trades"][frame, 100, "пробой"]
        folder = HERE.parent / f"notebooks/BB_{frame}/trades"
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for asset in TEAM:
            x = d[d.asset == asset][list(HEAD)].rename(columns=HEAD).reset_index(drop=True)
            x.insert(0, "№", x.index + 1)
            x["сторона"] = x["сторона"].map({1: "Long", -1: "Short"})
            for c in ("вход", "выход"):
                x[c] = x[c].dt.strftime("%Y-%m-%d %H:%M")
            x.round(4).to_csv(folder / f"{asset}.csv", index=False)
            rows.append(
                f"| [{asset}]({asset}.csv) | {len(x)} | {x['вход'].iloc[0][:10]} "
                f"| {x['вход'].iloc[-1][:10]} | {ru(x['результат, R'].sum(), 1)} |"
            )
        text = f"""# Все сделки «пробой SMA(100) ± 2» на {frame}, 2015–2023

Вход на открытии после закрытия за границей канала, выход через 10 баров, стопа нет.
Издержки — шаг цены на сторону, комиссии нет. 1 R — три ATR(14) при входе.

| Инструмент | Сделок | Первая | Последняя | Сумма R |
|---|---|---|---|---|
"""
        end = (
            "\n\n[← К исследованию](../../../BB%20Cloud/README.md#первый-бэктест-торговых-систем)\n"
        )
        (folder / "README.md").write_text(text + "\n".join(rows) + end, encoding="utf-8")


def main() -> None:
    for key, draw in list(globals().items()):
        if key.startswith("fig_t_"):
            draw()
    publish()


if __name__ == "__main__":
    main()
