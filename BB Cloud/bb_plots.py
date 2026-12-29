"""Графики исследования BB Cloud. python "BB Cloud/bb_plots.py" — после всех расчётов."""

from typing import Any

import bb_core as B
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bb_data import HERE, OUT, bars
from bb_lines import FORMAL
from bb_scan import HORIZONS, follow
from psar_charts import BLUE, GRAY, INK, ORANGE, ru, title

GREEN, GOLD, PINK = "#1baf7a", "#d9a300", "#e87ba4"
FRAMES = ["H4", "H1", "M15", "M5"]
TINT = {"H4": INK, "H1": BLUE, "M15": GREEN, "M5": ORANGE}
COLOR = {
    "SMA": INK,
    "EMA": BLUE,
    "WMA": GREEN,
    "PWMA": ORANGE,
    "VWMA": GOLD,
    "VIDYA": PINK,
    "KAMA": "#7a5cc7",
    "ZLEMA": "#8c8c8c",
    "TEMA": "#b5532a",
}


def rd(name: str) -> Any:
    return pd.read_pickle(OUT / f"{name}.pkl")


def keep(name: str) -> None:
    folder = HERE / "charts"
    folder.mkdir(parents=True, exist_ok=True)
    plt.savefig(folder / f"{name}.png", dpi=130, bbox_inches="tight", pad_inches=0.15)
    if "inline" in plt.get_backend():
        plt.show()
    plt.close()


def cells(ax: Any, z: np.ndarray, rows: list, cols: list, limit: float, digits: int = 1) -> None:
    ax.imshow(z, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), v in np.ndenumerate(z):
        if np.isfinite(v):
            color = "white" if abs(v) > limit * 0.62 else INK
            ax.text(j, i, ru(v, digits), ha="center", va="center", fontsize=9, color=color)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(visible=False)


def average_weights(kind: str, p: tuple, size: int) -> np.ndarray:
    """Веса линии; у адаптивных и VWMA — средние по истории BR на H1."""
    if kind not in ("VIDYA", "KAMA", "VWMA"):
        return B.weights(kind, size, *p)
    b = bars("H1")["BR"]
    x, v = b.s_close.to_numpy(float), b.volume.to_numpy(float)
    at = range(3000, len(x), 37)
    if kind == "VWMA":
        rows = [v[t - p[0] + 1 : t + 1][::-1] / v[t - p[0] + 1 : t + 1].sum() for t in at]
        return np.append(np.mean(rows, axis=0), np.zeros(size))[:size]
    a = B.speeds(kind, x, *p)[0]
    mean: np.ndarray = np.mean([B.recovered(a, t, size) for t in at], axis=0)
    return mean


def fig_hero() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained")
    mean, t = rd("events_H1")["curves"]["пробой границы"]
    root = np.sqrt(np.arange(1, 101))
    v, e = (mean * root)[:50], (np.abs(mean / t) * 1.96 * root)[:50]
    axes[0].fill_between(range(1, 51), v - e, v + e, color=BLUE, alpha=0.18, lw=0)
    axes[0].plot(range(1, 51), v, color=BLUE, lw=2.4)
    axes[0].axhline(0, color=INK, lw=0.8)
    axes[0].set_title("После пробоя границы цена чаще идёт дальше, но недалеко (H1)")
    axes[0].set_xlabel("часов после пробоя SMA(20) ± 2; полоса — 95%")
    axes[0].set_ylabel("средний ход, доли обычного часового хода")
    d = rd("answers_H1")["duel"]
    d = d[(d["горизонт"] == 10) & (d["набор"] == 20) & (d["ширина"] == "A")].set_index("линия")
    d = d.loc[list(COLOR)]
    error = 1.96 * (d["ход, σ√h"] / d["t"]).abs()
    axes[1].bar(d.index, d["ход, σ√h"], 0.62, color=[INK] + [BLUE] * 8, yerr=error, ecolor=GRAY)
    axes[1].axhline(0, color=INK, lw=0.8)
    axes[1].set_title("Девять средних одинаковой гладкости: SMA не обошёл никто")
    axes[1].set_ylabel("ход за 10 часов, σ√h")
    axes[1].grid(axis="x", visible=False)
    keep("hero")


def fig_weights() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained")
    title(fig, "Сколько веса средняя даёт каждому прошлому бару, H1")
    size = 45
    for ax, params, label in (
        (axes[0], FORMAL, "Одинаковый формальный период 20: средние совсем разные"),
        (axes[1], rd("lines")["equal"], "Одинаковая гладкость: почти все похожи"),
    ):
        for kind, color in COLOR.items():
            w = average_weights(kind, params[kind], size) * 100
            ax.plot(range(1, size + 1), w, color=color, lw=1.8, label=kind)
        ax.axhline(0, color=GRAY, lw=0.8)
        ax.set_title(label)
        ax.set_xlabel("сколько баров назад")
        ax.set_ylabel("вес, %")
    axes[0].legend(frameon=False, ncols=2, fontsize=9)
    keep("weights")


def fig_twins() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), layout="constrained")
    title(fig, "PWMA с большой степенью — это почти EMA")
    size = 120
    for power, color in ((0, GRAY), (2, GREEN), (5, GOLD), (20, ORANGE)):
        w = B.weights("PWMA", size, 500, power) * 100
        axes[0].plot(
            range(1, size + 1), w, color=color, lw=1.9, label=f"PWMA(500), степень {power}"
        )
    t = rd("lines")["twins"]
    row = t[(t["период"] == 500) & (t["степень"] == 20)].iloc[0]
    a = row["EMA с тем же возрастом"]
    twin = B.weights("EMA", size, a) * 100
    axes[0].plot(
        range(1, size + 1), twin, color=INK, lw=1.4, ls="--", label=f"EMA, коэффициент {ru(a, 3)}"
    )
    axes[0].set_xlabel("сколько баров назад")
    axes[0].set_ylabel("вес, %")
    axes[0].legend(frameon=False)
    for n, color in ((20, ORANGE), (100, GREEN), (500, INK)):
        q = t[t["период"] == n]
        axes[1].plot(
            q["степень"], q["средний возраст, баров"], "o-", color=color, label=f"период {n}"
        )
    axes[1].set_yscale("log")
    axes[1].set_yticks([1, 3, 10, 30, 100, 250], ["1", "3", "10", "30", "100", "250"])
    axes[1].set_xlabel("степень PWMA")
    axes[1].set_title("Средний возраст цены в линии, баров")
    axes[1].legend(frameon=False)
    keep("twins")


def fig_response() -> None:
    same = rd("lines")["equal"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), layout="constrained")
    title(fig, "Реакция линий одинаковой гладкости: скачок и одиночный выброс на 20 σ")
    size, at, seeds = 1200, 1000, 60
    shown = np.arange(-5, 60)
    for kind, color in COLOR.items():
        step, spike = [], []
        for seed in range(seeds):
            e = np.random.default_rng(seed).normal(0, 1, size)
            t, ones = np.arange(size), np.ones(size)

            def go(y: np.ndarray, ones: np.ndarray = ones, kind: str = kind) -> np.ndarray:
                x = np.concatenate([np.full(2000, y[0]), y]) + 1000
                more = np.concatenate([np.ones(2000), ones])
                return B.line(kind, x, more, *same[kind])[0][2000:] - 1000

            step.append(go(e + 20 * (t >= at))[at + shown] / 20 * 100)
            hit = e.copy()
            hit[at] += 20
            spike.append((go(hit) - go(e))[at + shown] / 20 * 100)
        axes[0].plot(shown, np.mean(step, axis=0), color=color, lw=1.8, label=kind)
        axes[1].plot(shown, np.mean(spike, axis=0), color=color, lw=1.8)
    axes[0].axhline(100, color=GRAY, lw=0.8, ls="--")
    axes[0].set_title("Скачок цены: какую часть линия уже прошла, %")
    axes[1].set_title("Выброс: след в линии, % от выброса")
    for ax in axes:
        ax.set_xlabel("баров после события")
    axes[0].legend(frameon=False, ncols=2, fontsize=9, loc="lower right")
    keep("response")


def fig_events() -> None:
    names = None
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.6), sharey=True, layout="constrained")
    title(fig, "Что делает цена после события: синее — продолжает, красное — разворачивается")
    for ax, f in zip(axes, FRAMES, strict=True):
        d = rd(f"events_{f}")["table"]
        d = d[d["сторона"] == "обе"]
        z = d.pivot(index="событие", columns="горизонт", values="t")
        names = names or list(d["событие"].unique())
        cells(ax, z.loc[names].to_numpy(), names, list(z.columns), 6)
        ax.set_title(f)
        ax.set_xlabel("горизонт, баров")
    keep("events")


def fig_curves() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), layout="constrained")
    title(fig, "Средний ход после пробоя SMA(20) ± 2, накопленный, в σ бара; полоса — 95%")
    for ax, f in zip(axes, FRAMES, strict=True):
        mean, t = rd(f"events_{f}")["curves"]["пробой границы"]
        root = np.sqrt(np.arange(1, 101))
        v, e = mean * root, np.abs(mean / t) * 1.96 * root
        ax.fill_between(range(1, 101), v - e, v + e, color=TINT[f], alpha=0.18, lw=0)
        ax.plot(range(1, 101), v, color=TINT[f], lw=2)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(f)
        ax.set_xlabel("баров после пробоя")
    axes[0].set_ylabel("ход в сторону пробоя, σ")
    keep("curves")


def fig_position() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")
    title(fig, "Где цена в канале и что было дальше: средний ход за 10 баров, σ√h")
    for ax, f in zip(axes, FRAMES[:3], strict=True):
        d = rd(f"answers_{f}")["position"]
        d = d[d["горизонт"] == 10]
        color = np.where(d["ход"] > 0, BLUE, ORANGE)
        ax.bar(d["место"], d["ход"], 0.42, color=color, yerr=1.96 * d["ошибка"], ecolor=GRAY)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(f)
        ax.set_xlabel("отклонений от SMA(20)")
    keep("position")


def fig_shape() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), layout="constrained")
    title(fig, "Сила продолжения зависит от гладкости линии, а не от её названия")
    edges = np.array([0.03, 0.05, 0.08, 0.12, 0.18, 0.27, 0.4, 0.6, 1.0])
    middle = np.sqrt(edges[1:] * edges[:-1])
    for ax, f in zip(axes, FRAMES[:3], strict=True):
        c = rd(f"answers_{f}")["family"]
        c = c[c.width == "C"]
        group = pd.cut(c["волнистость"], edges, labels=False)
        for kind, color in COLOR.items():
            v = c[c.kind == kind].groupby(group)["t 10"].median().reindex(range(len(middle)))
            style = "--" if kind in B.SIGNED else "-"
            ax.plot(middle, v, style, marker="o", ms=4, color=color, lw=1.7, label=kind)
        ax.set_xscale("log")
        ax.set_xticks([0.05, 0.1, 0.2, 0.4, 0.8], ["5", "10", "20", "40", "80"])
        ax.minorticks_off()
        ax.axhline(1.96, color=GRAY, lw=0.8, ls=":")
        ax.set_title(f"{f}, горизонт 10 баров")
        ax.set_xlabel("волнистость линии, % от цены (правее — быстрее)")
    axes[0].set_ylabel("t продолжения, медиана по множителям 1–3")
    axes[0].legend(frameon=False, ncols=2, fontsize=8.5, loc="lower center")
    keep("shape")


def fig_plateau() -> None:
    """Продолжение по гладкости линии и множителю в двух половинах истории."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.4), layout="constrained")
    title(fig, "Одна и та же область работает в обеих половинах истории, но с разной силой")
    edges = [0, 0.05, 0.08, 0.12, 0.18, 0.27, 0.4, 2]
    names = ["до 5", "5–8", "8–12", "12–18", "18–27", "27–40", "от 40"]
    levels = [9, 14, 19, 24, 29]
    for col, f in enumerate(FRAMES[:3]):
        r = np.load(OUT / f"scan_{f}.npy", mmap_mode="r")
        rough = rd(f"answers_{f}")["family"]["волнистость"]
        group = pd.cut(rough, edges, labels=False).to_numpy()
        for half in (0, 1):
            gap = follow(np.asarray(r[:, half], dtype=float))[0][:, levels, 2]
            z = np.array([np.nanmean(gap[group == g], axis=0) for g in range(len(names))])
            ax = axes[half, col]
            cells(
                ax,
                z,
                names,
                ["1", "1,5", "2", "2,5", "3"],
                {"H4": 0.35, "H1": 0.28, "M15": 0.14}[f],
                2,
            )
            ax.set_title(f"{f}, {('2015–2019', '2020–2023')[half]}")
        axes[1, col].set_xlabel("множитель отклонения")
    for ax in axes[:, 0]:
        ax.set_ylabel("волнистость линии, %")
    keep("plateau")


def fig_luck() -> None:
    # Меньше восьми случайных рынков сравнивать не с чем.
    ready = [f for f in FRAMES if (OUT / f"luck_{f}.pkl").exists() and len(rd(f"luck_{f}")) >= 8]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), layout="constrained")
    title(fig, "Настоящий рынок против случайных: тот же перебор 22 542 каналов")
    for ax, key, label in (
        (axes[0], "follow_median", "Медианный канал: t продолжения"),
        (axes[1], "follow_max", "Лучший из всех каналов и множителей: t"),
    ):
        for i, f in enumerate(ready):
            real, luck = rd(f"brief_{f}")[key], np.array([b[key] for b in rd(f"luck_{f}")])
            for j in range(len(HORIZONS)):
                x = i * 7 + j
                low, high = luck[:, j].min(), luck[:, j].max()
                ax.plot([x, x], [low, high], color=GRAY, lw=6, alpha=0.55, solid_capstyle="butt")
                ax.plot(
                    x, real[j], "o", color=ORANGE if real[j] > high or real[j] < low else INK, ms=7
                )
            ax.text(
                i * 7 + 2.5,
                1.01,
                f"{f}, рынков: {len(luck)}",
                ha="center",
                transform=ax.get_xaxis_transform(),
            )
        ax.set_xticks(
            [i * 7 + j for i in range(len(ready)) for j in range(6)],
            [*map(str, HORIZONS)] * len(ready),
            fontsize=8,
        )
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(label, pad=18)
        ax.set_xlabel("горизонт, баров; серое — размах случайных рынков, точка — настоящий")
    keep("luck")


def fig_full() -> None:
    t = np.load(OUT / "full_H4.npy", mmap_mode="r")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    title(fig, "SMA на H4, все 249 001 пара периодов: t продолжения за 10 баров")
    ticks = [2, 100, 200, 300, 400, 500]
    for ax, k in zip(axes, (1.0, 2.0, 3.0), strict=True):
        z = np.asarray(t[:, :, round(k * 10) - 1, 2]).T
        image = ax.imshow(
            z, origin="lower", cmap="RdBu", vmin=-5, vmax=5, extent=(2, 500, 2, 500), aspect="auto"
        )
        ax.plot([2, 500], [2, 500], color=INK, lw=0.8, ls=":")
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_title(f"множитель {k:g}")
        ax.set_xlabel("период средней")
        ax.grid(visible=False)
    axes[0].set_ylabel("период отклонения")
    fig.colorbar(image, ax=axes, shrink=0.85)
    keep("full")


def fig_states() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), sharey=True, layout="constrained")
    title(fig, "События по состояниям рынка: t хода за 10 баров")
    names = list(rd("events_H1")["table"]["событие"].unique())
    for ax, f in zip(axes, FRAMES[:3], strict=True):
        s = rd(f"events_{f}")["state"][10]
        cols = list(s["режим"].unique())
        z = s.pivot(index="событие", columns="режим", values="t").reindex(index=names, columns=cols)
        cells(ax, z.to_numpy(), names, cols, 6)
        ax.set_xticks(range(len(cols)), cols, rotation=55, ha="right", fontsize=8.5)
        ax.set_title(f)
    keep("states")


def fig_duel() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True, layout="constrained")
    title(fig, "Ход после пробоя против полос SMA при равной гладкости и равном числе пробоев")
    order = [*COLOR, "импульс"]
    for ax, f in zip(axes, FRAMES[:3], strict=True):
        d = rd(f"answers_{f}")["duel"]
        d = d[(d["горизонт"] == 10) & (d["набор"] == 20)]
        for i, kind in enumerate(order):
            if kind == "импульс":
                rows = d[d["линия"] == "импульс 10"]
            else:
                rows = d[(d["линия"] == kind) & d["ширина"].isin(["A", "C"])]
            for j, r in enumerate(rows.itertuples()):
                y = -(i + (j - 0.5) * 0.3 if len(rows) > 1 else i)
                color = BLUE if r.ширина == "A" else (GREEN if r.ширина == "C" else ORANGE)
                ax.plot([r.от, r.до], [y, y], color=color, lw=2)
                ax.plot(r[8], y, "o", color=color, ms=5)
        ax.axvline(0, color=INK, lw=0.9)
        ax.set_yticks([-i for i in range(len(order))], order)
        ax.set_title(f)
        ax.set_xlabel("разница среднего хода, σ√h")
    marks = [plt.Line2D([], [], color=c, marker="o") for c in (BLUE, GREEN, ORANGE)]
    fig.legend(
        marks,
        ["ширина A", "ширина C", "импульс без канала"],
        frameon=False,
        ncols=3,
        loc="outside lower center",
    )
    keep("duel")


def fig_path() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), layout="constrained")
    title(fig, "H1: путь цены за 10 баров после события по сравнению с обычным рынком, %")
    d = rd("events_H1")["table"]
    d = d[(d["сторона"] == "обе") & (d["горизонт"] == 10)].iloc[::-1]
    y = np.arange(len(d))
    for i, (key, usual, color, label) in enumerate(
        (
            ("лучший ход", "обычно лучший", BLUE, "лучший ход (MFE)"),
            ("худший ход", "обычно худший", ORANGE, "худший ход (MAE)"),
        )
    ):
        axes[0].barh(
            y + (0.5 - i) * 0.36, (d[key] / d[usual] - 1) * 100, 0.34, color=color, label=label
        )
    axes[1].barh(y, (d["волатильность"] / d["обычная волатильность"] - 1) * 100, 0.6, color=GRAY)
    axes[0].set_title("Лучший и худший ход")
    axes[1].set_title("Волатильность следующих 10 баров")
    for ax in axes:
        ax.set_yticks(y, d["событие"])
        ax.axvline(0, color=INK, lw=0.8)
        ax.grid(axis="y", visible=False)
    axes[0].legend(frameon=False, fontsize=9)
    keep("path")


def main() -> None:
    for name, draw in list(globals().items()):
        if name.startswith("fig_"):
            if name == "fig_full" and not (OUT / "full_H4.npy").exists():
                continue
            draw()


if __name__ == "__main__":
    main()
