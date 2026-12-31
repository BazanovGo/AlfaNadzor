"""Графики и журналы проверки на 2024–2026. python "BB Cloud/bb_oos_plots.py" — после bb_oos.py."""

import bb_trade as T
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bb_data import HERE
from bb_plots import keep, rd
from bb_trade_plots import TEAM
from psar_charts import BLUE, GRAY, INK, ORANGE, ru, title

NAMES = ["H1+H4", "H1", "H4"]
START = pd.Timestamp("2024-01-01")
R = "результат, R"


def fig_o_equity() -> None:
    days = rd("oos")["days"]
    fig, ax = plt.subplots(figsize=(15, 5.6), layout="constrained")
    title(fig, "SMA(100) ± 2, выход через 10 баров, стоп 2 ATR: старые и новые годы")
    for name, color, width in zip(NAMES, (BLUE, GRAY, ORANGE), (2.4, 1.4, 1.4), strict=True):
        old, new = (days[name, "правило", late] for late in (False, True))
        x = pd.concat([old, new]) / (old.std() * np.sqrt(T.YEAR)) * 10
        a, b = (ru(T.sharpe(v.to_numpy())) for v in (old, new))
        ax.plot(x.index, x.cumsum(), color=color, lw=width, label=f"{name}, Шарп {a} → {b}")
    ax.axvspan(START, x.index[-1], color="#f1f1f1", zorder=0)
    ax.text(START, 3, "  новые данные", color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("итог, % капитала")
    ax.legend(frameon=False, loc="upper left")
    keep("o_equity")


def fig_o_check() -> None:
    r = rd("oos")
    d, luck = r["table"], r["luck"]
    d = d[d["вариант"] == "правило"].set_index(["ТФ", "новые"])
    fig, ax = plt.subplots(figsize=(13, 3.8), layout="constrained")
    title(fig, "Шарп на новых данных против старых и против случайного входа")
    for i, name in enumerate(NAMES):
        low, high = np.percentile(luck[:, i], [2.5, 97.5])
        ax.plot(
            [low, high],
            [-i, -i],
            color=GRAY,
            lw=16,
            alpha=0.4,
            solid_capstyle="butt",
            label="95% случайных входов" if i == 0 else None,
        )
        for late, color, shift, label in (
            (False, INK, 0.13, "2015–2023"),
            (True, BLUE, -0.13, "2024–2026"),
        ):
            v = d.loc[(name, late)]
            ax.plot([v["от"], v["до"]], [shift - i] * 2, color=color, lw=2)
            ax.plot(v["Шарп"], shift - i, "o", color=color, ms=9, label=label if i == 0 else None)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks([0, -1, -2], NAMES)
    ax.set_xlabel("Шарп; линии — погрешность 95%")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right")
    keep("o_check")


def fig_o_parts() -> None:
    books = rd("oos")["books"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.4), layout="constrained", sharey=True)
    title(fig, "Новые данные: кто заработал, сумма R")
    x = np.arange(len(TEAM))
    for ax, frame in zip(axes, ("H1", "H4"), strict=True):
        d = books[frame, True]
        g = d.pivot_table(index="asset", columns="сторона", values=R, aggfunc="sum").loc[TEAM]
        ax.bar(x - 0.2, g["Long"], 0.38, color=BLUE, label="Long")
        ax.bar(x + 0.2, g["Short"], 0.38, color=ORANGE, label="Short")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(x, TEAM)
        ax.set_title(frame)
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False)
    keep("o_parts")


def publish() -> None:
    """Все сделки 2024–2026 с ценами."""
    out = HERE.parent / "notebooks/BB_OOS/trades"
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Все сделки проверки BB Cloud, 2024–2026",
        "",
        "Пробой SMA(100) ± 2, вход на следующем открытии, выход через 10 баров или по стопу 2 ATR.",
        "Издержки — шаг цены на сторону, комиссии нет. 1 R — три ATR(14) при входе.",
        "",
        "| Файл | Сделок | По стопу | Сумма R |",
        "|---|---|---|---|",
    ]
    for frame in ("H1", "H4"):
        book = rd("oos")["books"][frame, True]
        for name in TEAM:
            d = book[book.asset == name].drop(columns="asset").reset_index(drop=True)
            d.index = pd.RangeIndex(1, len(d) + 1, name="№")
            for c in ("вход", "выход"):
                d[c] = d[c].dt.strftime("%Y-%m-%d %H:%M")
            d.round(4).to_csv(out / f"{frame}_{name}.csv")
            row = (f"[{frame} {name}]({frame}_{name}.csv)", len(d), (d["по стопу"] == "да").sum())
            lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {ru(d[R].sum(), 1)} |")
    lines += ["", "[← К исследованию](../../../BB%20Cloud/README.md#проверка-на-20242026)", ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    for draw in (fig_o_equity, fig_o_check, fig_o_parts):
        draw()
    publish()


if __name__ == "__main__":
    main()
