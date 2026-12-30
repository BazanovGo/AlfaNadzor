"""Графики перебора, фильтра и стопа. python "BB Cloud/bb_grid_plots.py" — после bb_grid.py."""

import bb_grid as G
import bb_trade as T
import matplotlib.pyplot as plt
import numpy as np
from bb_plots import keep, rd
from bb_trade_plots import money
from psar_charts import BLUE, GRAY, INK, ORANGE, ru, title


def fig_g_map() -> None:
    r = rd("grid")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained", sharex=True, sharey=True)
    title(fig, "Шарп для каждого периода и множителя, 2015–2023")
    for row, frame in zip(axes, T.FRAMES, strict=True):
        cube = r[frame]["table"]["Шарп"].to_numpy().reshape(G.SHAPE)
        for ax, hold in zip(row, (5, 10, 30), strict=True):
            z = cube[:, :, G.HOLDS.index(hold)].T
            box = (G.SIZES[0] - 2.5, G.SIZES[-1] + 2.5, G.LEVELS[0] - 0.05, G.LEVELS[-1] + 0.05)
            image = ax.imshow(
                z, origin="lower", cmap="Blues", vmin=0, vmax=2.2, extent=box, aspect="auto"
            )
            ax.plot(100, 2, "o", mfc="none", mec=ORANGE, mew=2, ms=11)
            ax.set_title(f"{frame}, выход через {hold} баров")
            ax.grid(visible=False)
        row[0].set_ylabel("множитель")
    for ax in axes[1]:
        ax.set_xlabel("период SMA")
    fig.colorbar(image, ax=axes, label="Шарп", shrink=0.7)
    keep("g_map")


def fig_g_forward() -> None:
    r = rd("grid")
    tint = {"вся сетка": BLUE, "без подбора": "#1baf7a", "лучшая": ORANGE, "по соседям": GRAY}
    names = {
        "вся сетка": "все настройки поровну",
        "без подбора": "SMA(100) ± 2, 10 баров",
        "лучшая": "лучшая за прошлые годы",
        "по соседям": "лучшая область за прошлые годы",
    }
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
    title(fig, "Помог бы подбор настроек? Каждый год — выбор только по прошлым годам")
    for ax, frame in zip(axes, T.FRAMES, strict=True):
        days = r[frame]["forward"]["days"]
        for key, color in tint.items():
            x = days[key]
            label = f"{names[key]}, Шарп {ru(T.sharpe(x.to_numpy()))}"
            ax.plot(x.index, money(x).cumsum(), color=color, lw=1.8, label=label)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(frame)
        ax.legend(frameon=False)
    axes[0].set_ylabel("итог, % капитала")
    keep("g_forward")


def fig_g_stops() -> None:
    d = rd("grid")["stops"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), layout="constrained")
    title(fig, "Пробой SMA(100) ± 2 со стопом и без него")
    names = ["нет"] + [f"{s:.0f} ATR" for s in G.STOPS[1:]]
    x = np.arange(len(names))
    for ax, key in zip(axes, ("Шарп", "просадка при 10%, %"), strict=True):
        for frame, color in zip(T.FRAMES, (BLUE, ORANGE), strict=True):
            for hold, style in ((10, "o-"), (30, "o--")):
                v = d[(d["ТФ"] == frame) & (d["выход"] == hold)][key]
                ax.plot(x, v, style, color=color, lw=2, label=f"{frame}, выход через {hold}")
        ax.set_xticks(x, names)
        ax.set_ylim(0)
        ax.set_xlabel("стоп от цены входа")
    axes[0].set_title("Шарп: выше — лучше")
    axes[1].set_title("Худшая просадка, %, при колебании 10% в год: ниже — лучше")
    axes[0].legend(frameon=False, loc="lower right", ncols=2)
    keep("g_stops")


def fig_g_filter() -> None:
    d = rd("grid")["filters"]
    d = d[d["фильтр"] == "по движению"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(13, 4.4), layout="constrained")
    title(fig, "Что меняет фильтр «только по движению последних 200 баров»")
    y = np.arange(len(d))
    ax.hlines(y, d["от"], d["до"], color=GRAY, lw=7, alpha=0.5)
    ax.scatter(d["разница"], y, s=70, color=np.where(d["от"] > 0, BLUE, INK), zorder=3)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, [f"{r.ТФ}, SMA({r.канал}), {r.вход}" for r in d.itertuples()])
    ax.set_xlabel("на сколько вырос Шарп; серое — погрешность 95%")
    ax.grid(axis="y", visible=False)
    keep("g_filter")


def main() -> None:
    for draw in (fig_g_map, fig_g_forward, fig_g_stops, fig_g_filter):
        draw()


if __name__ == "__main__":
    main()
