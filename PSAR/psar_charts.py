"""Графики и таблицы отчёта PSAR по файлу study.pkl, который создаёт psar_research.py."""

import os
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import talib
from matplotlib.colors import LinearSegmentedColormap
from psar_research import COMMON, CORE, FRAMES, GRID, HERE, PUBLISHED, RULE, pool, sharpe

from fw.features import _psar

BLUE, ORANGE, GRAY, INK, SOFT = "#257de0", "#f47230", "#a3a3a3", "#191919", "#666666"
FLIP, _, SMA = COMMON
HEAT = LinearSegmentedColormap.from_list(
    "heat", ["#9d1f1f", "#ec4646", "#ececec", "#2a80e4", "#0d3b7d"]
)
ASSETS = [*CORE, "TTF", "COFFEE"]
SOURCE = Path(os.environ.get("PSAR_STUDY", HERE.parent / "data/psar_study")) / "study.pkl"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "axes.edgecolor": "#c0c0c0",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e6e6e6",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "figure.dpi": 130,
        "figure.facecolor": "white",
    }
)


def ru(x: float, digits: int = 2) -> str:
    return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",").replace("-", "−")


def years(x: pd.Series | pd.DataFrame) -> np.ndarray:
    return np.array([day.year for day in x.index])


def later(x: pd.Series, flag: bool) -> pd.Series:
    return x[(years(x) >= 2024) == flag]


class Study:
    def __init__(self, path: Path = SOURCE):
        saved = pd.read_pickle(path)
        self.done: dict[str, Any] = saved["done"]
        self.mirror = saved["mirror"]
        self.luck = np.array(saved["luck"])
        self.grid = pool([self.done[a]["grid"] for a in ASSETS])

    def net(self, frame: str, cfg: tuple, cost: float = 1) -> pd.Series:
        table = pool([self.done[a]["runs"][frame, cfg] for a in ASSETS])
        return table.gross - cost * table.legs

    def pair(self, frame: str, cfg: tuple, cost: float = 1) -> tuple[float, float]:
        x = self.net(frame, cfg, cost)
        return sharpe(later(x, False)), sharpe(later(x, True))

    def trades(self, cfg: tuple) -> pd.DataFrame:
        rows = [(a, *t) for a in ASSETS for t in self.done[a]["trades"][cfg]]
        return pd.DataFrame(rows, columns=["asset", "year", "net", "side", "bars"])


def finish(fig: plt.Figure, name: str) -> None:
    fig.savefig(HERE / "charts" / name, dpi=130, bbox_inches="tight", pad_inches=0.15)


def title(fig: plt.Figure, text: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontweight="bold", fontsize=12.5)


def hero(s: Study) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True, layout="constrained")
    title(fig, "Parabolic SAR на восьми фьючерсах, 2015–2023")
    lines = [
        (FLIP, ORANGE, "Классика: переворот по каждой смене точек"),
        (RULE, BLUE, "SAR только по тренду, стоп 3 ATR"),
        (SMA, GRAY, "Без SAR: цена выше или ниже средней SMA(200)"),
    ]
    for ax, cost, name in zip(axes, (0, 1), ("До издержек", "После издержек"), strict=True):
        for j, (cfg, color, label) in enumerate(lines):
            for i, frame in enumerate(FRAMES):
                y = s.pair(frame, cfg, cost)[0]
                x = i + (j - 1) * 0.31
                ax.bar(x, y, 0.29, color=color, label=label if i == 0 else None)
                ax.annotate(
                    ru(y),
                    (x, y),
                    (0, 3 if y >= 0 else -3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if y >= 0 else "top",
                    fontsize=7.5,
                )
        ax.axhline(0, color=INK, lw=0.8)
        ax.set(title=name, xticks=range(len(FRAMES)), xticklabels=list(FRAMES), ylim=(-6.5, 2.4))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("коэффициент Шарпа")
    axes[0].legend(loc="lower right", frameon=False)
    finish(fig, "01_hero.png")


def example(
    s: Study, asset: str = "Si", start: str = "2024-10-18", end: str = "2025-01-14"
) -> None:
    b = s.done[asset]["bars"]
    high, low, close = (b[c].to_numpy(float) for c in ("s_high", "s_low", "s_close"))
    sar = _psar(high, low, RULE[1], RULE[1], RULE[2])
    level = np.append(np.nan, sar[1][:-1])
    average = talib.SMA(close, 200)
    atr = talib.ATR(high, low, close, 14)
    side = sar[2]
    position, stop, extreme = 0.0, np.nan, 0.0
    stops = np.full(len(b), np.nan)
    marks: list[tuple[int, float, float]] = []
    for t in range(1, len(b) - 1):
        old = position
        if position:
            stops[t] = stop
            hit = low[t] <= stop if position > 0 else high[t] >= stop
            if hit:
                position = 0.0
            else:
                extreme = max(extreme, high[t]) if position > 0 else min(extreme, low[t])
                new = extreme - position * RULE[4] * atr[t]
                stop = max(stop, new) if position > 0 else min(stop, new)
        good = side[t] != side[t - 1] and (close[t] - average[t]) * side[t] > 0
        if good and side[t] != position:
            position = side[t]
            extreme = high[t] if position > 0 else low[t]
            stop = extreme - position * RULE[4] * atr[t]
        if position != old:
            marks.append((t + 1, old, position))
    view = np.flatnonzero((b.index >= f"{start} 00:00+03:00") & (b.index < f"{end} 00:00+03:00"))
    x = np.arange(len(view))
    factor = (b.close / b.s_close).to_numpy(float)[view[-1]]
    fig, ax = plt.subplots(figsize=(13, 5.2), layout="constrained")
    title(fig, f"Как работает правило: {asset}, свечи H4, {start[:4]}–{end[:4]}")
    rise = close[view] >= b.s_open.to_numpy(float)[view]
    body = b.s_open.to_numpy(float)[view]
    ax.vlines(x, low[view] * factor, high[view] * factor, color="#8c8c8c", lw=0.8)
    ax.vlines(x[rise], body[rise] * factor, close[view][rise] * factor, color="#8c8c8c", lw=3)
    ax.vlines(x[~rise], body[~rise] * factor, close[view][~rise] * factor, color=INK, lw=3)
    ax.scatter(x, level[view] * factor, s=5, color=ORANGE, zorder=3)
    ax.plot(x, average[view] * factor, color=GRAY, lw=2)
    ax.plot(x, stops[view] * factor, color=BLUE, lw=1.8, drawstyle="steps-mid")
    opens = b.s_open.to_numpy(float) * factor
    looks = {1.0: ("^", BLUE), -1.0: ("v", BLUE), 0.0: ("X", INK)}
    for t, _, new in marks:
        if view[0] <= t <= view[-1]:
            shape, color = looks[new]
            ax.scatter(
                t - view[0], opens[t], s=130, marker=shape, color=color, edgecolor="white", zorder=5
            )
    days = b.index[view]
    ticks = [i for i in x if i == 0 or days[i].month != days[i - 1].month]
    ax.set_xticks(ticks, [days[i].strftime("%d.%m.%Y") for i in ticks])
    ax.set_ylabel("цена, приведена к последнему контракту")
    ax.grid(axis="x", visible=False)
    handles = [
        ax.scatter([], [], s=16, color=ORANGE, label="точки Parabolic SAR"),
        ax.plot([], [], color=GRAY, lw=2, label="средняя цена за 200 баров, SMA(200)")[0],
        ax.plot([], [], color=BLUE, lw=1.8, label="скользящий стоп: 3 ATR от лучшей цены")[0],
        ax.scatter([], [], s=90, marker="^", color=BLUE, label="вход Long"),
        ax.scatter([], [], s=90, marker="X", color=INK, label="выход"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False)
    finish(fig, "02_how.png")


def equity(s: Study) -> None:
    fig, ax = plt.subplots(figsize=(13, 4.8), layout="constrained")
    title(fig, "Накопленный результат на H4 после издержек, восемь инструментов")
    lines = [
        (RULE, BLUE, "SAR по тренду,\nстоп 3 ATR"),
        (SMA, GRAY, "только SMA(200),\nбез SAR"),
        (FLIP, ORANGE, "классика:\nпереворот по SAR"),
    ]
    for cfg, color, label in lines:
        x = s.net("H4", cfg)
        x = (x * 10 / (np.sqrt(252) * later(x, False).std())).cumsum()
        dates = pd.to_datetime(pd.Index(x.index))
        ax.plot(dates, x, color=color, lw=1.9)
        ax.annotate(
            f"{label}\n{ru(x.iloc[-1], 0)}%",
            (dates[-1], x.iloc[-1]),
            (8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.axvspan(pd.Timestamp("2024-01-01"), dates[-1], color="#f1f1f1", zorder=0)
    ax.text(pd.Timestamp("2024-02-01"), 2, "проверка\n2024–2026", color=SOFT, fontsize=9)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("сумма дневных результатов, %")
    ax.set_xlim(pd.Timestamp("2014-12-01"), pd.Timestamp("2028-03-01"))
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2015, 2027)], range(2015, 2027))
    finish(fig, "03_equity.png")


NAMES = {
    "atr": "SAR + SMA(100), стоп 6 ATR",
    "dmi18": "SAR + DMI/ADX(18)",
    "heikin": "SAR по свечам Heikin Ashi",
    "combo": "Parabolic Combo: SAR + ADX > 25 + EMA",
    "alligator": "SAR + Alligator, цель 1,5 риска",
    "macd": "SAR + MACD + EMA(200), цель 1 риск",
    "counter_long": "Против SAR, только Long",
}


def published(s: Study) -> None:
    rows = []
    for frame, cfg in PUBLISHED:
        name = (
            f"SAR {ru(cfg[1])} / {ru(cfg[2], 1)}, переворот" if cfg[0] == "flip" else NAMES[cfg[0]]
        )
        rows.append((f"{frame} · {name}", *s.pair(frame, cfg)))
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(13, 5.4), layout="constrained")
    title(fig, "Двенадцать опубликованных правил с SAR на фьючерсах MOEX, после издержек")
    for i, (_, before, after) in enumerate(rows):
        ax.plot([before, after], [i, i], color="#cfcfcf", lw=2, zorder=1)
        ax.scatter(before, i, s=60, color=BLUE, zorder=3, label="2015–2023" if i == 0 else None)
        ax.scatter(after, i, s=60, color=ORANGE, zorder=2, label="2024–2026" if i == 0 else None)
        close = abs(before - after) < 0.14
        shift = 26 if close else 9
        ax.annotate(
            ru(before) if not close else f"{ru(before)} / {ru(after)}",
            (max(before, after) if close else before, i),
            (9 if close or before > after else -9, 0),
            textcoords="offset points",
            va="center",
            ha="left" if close or before > after else "right",
            fontsize=8.5,
        )
        if not close:
            ax.annotate(
                ru(after),
                (after, i),
                (-shift if after < before else shift, 0),
                textcoords="offset points",
                va="center",
                ha="right" if after < before else "left",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
                fontsize=8.5,
            )
    ax.axvline(0, color=INK, lw=0.8, zorder=0)
    ax.set(yticks=range(len(rows)), xlabel="коэффициент Шарпа", xlim=(-2.7, 1.6))
    ax.set_yticklabels([r[0] for r in rows], color=INK)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", frameon=False)
    finish(fig, "04_published.png")


def score(x: pd.DataFrame) -> np.ndarray:
    return (np.sqrt(252) * x.mean() / x.std()).to_numpy()


def maps(s: Study, maximum: float = 0.1) -> None:
    late = years(s.grid) >= 2024
    steps, trends, stops = (sorted({g[i] for g in GRID}) for i in (0, 2, 3))
    fig, axes = plt.subplots(2, len(stops), figsize=(14, 5.2), layout="constrained")
    title(fig, f"Настройки правила на H4: Шарп после издержек, максимум SAR {ru(maximum, 1)}")
    for i, x in enumerate((s.grid[~late], s.grid[late])):
        values = dict(zip(GRID, score(x), strict=True))
        for j, stop in enumerate(stops):
            ax = axes[i, j]
            z = [[values[a, maximum, k, stop] for k in trends] for a in steps]
            image = ax.imshow(z, cmap=HEAT, vmin=-2, vmax=2, origin="lower", aspect="auto")
            ax.grid(visible=False)
            ax.set_xticks(range(len(trends)), trends if i else [], rotation=90, fontsize=8)
            labels = [ru(a, 4).rstrip("0") for a in steps]
            ax.set_yticks(range(len(steps)), labels if j == 0 else [], fontsize=8)
            if i == 0:
                ax.set_title(f"{ru(stop, 1)} ATR")
            else:
                ax.set_xlabel("SMA, баров")
            if stop == RULE[4]:
                at = trends.index(RULE[3]), steps.index(RULE[1])
                ax.plot(*at, "o", mfc="none", mec=INK, ms=11, mew=1.8)
        axes[i, 0].set_ylabel(("2015–2023", "2024–2026")[i] + "\nшаг SAR")
    fig.colorbar(image, ax=axes, label="Шарп после издержек", shrink=0.9, pad=0.01)
    finish(fig, "05_maps_h4.png")


def luck(s: Study) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
    title(fig, "Сколько в результате удачи: H4, шесть инструментов, 2015–2023")
    real, worlds = s.mirror
    best = np.array([w[0] for w in worlds])
    x = pool([s.done[a]["runs"]["H4", RULE] for a in CORE])
    rule = sharpe(later(x.gross - x.legs, False))
    panels = [
        (best, real[0], "Лучшая из 756 настроек", "40 рынков без памяти", 14),
        (s.luck, rule, "Правило SAR по тренду", "400 наборов\nслучайных моментов входа", 28),
    ]
    for ax, (values, mark, name, label, bins) in zip(axes, panels, strict=True):
        counts, _, _ = ax.hist(values, bins=bins, color="#c9c9c9", edgecolor="white")
        top = counts.max()
        ax.axvline(mark, color=BLUE, lw=2.4)
        ax.text(mark - 0.02, top * 1.3, f"рынок: {ru(mark)}", ha="right", fontweight="bold")
        ax.text(0.02, 0.93, label, va="top", color=SOFT, transform=ax.transAxes)
        ax.set(title=name, xlabel="коэффициент Шарпа", ylim=(0, top * 1.42))
        ax.set_xlim(min(values.min(), 0) - 0.1, max(mark, values.max()) + 0.25)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("число случаев")
    finish(fig, "06_luck.png")


def costs(s: Study) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True, layout="constrained")
    title(fig, "Сколько проскальзывания выдерживают правила на H4")
    grid = np.arange(0, 6.01, 0.5)
    lines = [(RULE, BLUE, "SAR по тренду"), (SMA, GRAY, "SMA(200)"), (FLIP, ORANGE, "классика")]
    for k, (ax, name) in enumerate(zip(axes, ("2015–2023", "2024–2026"), strict=True)):
        for (cfg, color, label), lift in zip(lines, (6, -1, 0), strict=True):
            y = [s.pair("H4", cfg, c)[k] for c in grid]
            ax.plot(grid, y, color=color, lw=2)
            ax.annotate(
                label,
                (grid[-1], y[-1]),
                (7, lift),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
        ax.axvline(1, color=SOFT, lw=1, ls=":")
        ax.text(1.08, 1.75, "расчёт: 1 шаг", color=SOFT, fontsize=9)
        ax.hlines(0, 0, 6, color=INK, lw=0.8)
        ax.set(title=name, xlabel="потери на каждую сторону сделки, шагов цены", xlim=(0, 7.6))
        ax.set_xticks(range(7))
        ax.set_ylim(-1.7, 2)
    axes[0].set_ylabel("коэффициент Шарпа")
    finish(fig, "07_costs.png")


def by_asset(s: Study) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
    title(fig, "Правило SAR по тренду на H4: чистый результат по инструментам")
    for ax, key, name in zip(
        axes, ("early_pct", "late_pct"), ("2015–2023", "2024–2026"), strict=True
    ):
        use = [a for a in ASSETS if s.done[a]["totals"]["H4", RULE]["sides_" + key[:-4]]]
        y = [s.done[a]["totals"]["H4", RULE][key] for a in use]
        ax.bar(use, y, 0.62, color=[BLUE if v >= 0 else ORANGE for v in y])
        for i, v in enumerate(y):
            ax.annotate(
                ru(v, 0),
                (i, v),
                (0, 3 if v >= 0 else -3),
                textcoords="offset points",
                ha="center",
                va="bottom" if v >= 0 else "top",
            )
        ax.axhline(0, color=INK, lw=0.8)
        ax.margins(y=0.14)
        ax.set_title(name)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("сумма, % от цены контракта")
    finish(fig, "08_assets.png")


def trade_view(s: Study) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
    title(fig, "Сделки правила SAR по тренду на H4, 2015–2026")
    t = s.trades(RULE).net.sort_values(ascending=False).to_numpy()
    edges = np.arange(-5, 15.01, 0.5)
    for part, color in ((t[t <= 0], ORANGE), (t[t > 0], BLUE)):
        axes[0].hist(np.clip(part, -4.9, 14.9), bins=edges, color=color, edgecolor="white")
    axes[0].set(title="Результат одной сделки", ylabel="число сделок")
    axes[0].set_xlabel("в обычных дневных колебаниях цены; 15 и больше — в последнем столбике")
    axes[0].grid(axis="x", visible=False)
    share = np.arange(1, len(t) + 1) / len(t) * 100
    total = t.cumsum()
    axes[1].plot(share, total, color=BLUE, lw=2)
    axes[1].axhline(total[-1], color=SOFT, lw=1, ls=":")
    axes[1].text(100, total[-1] - 25, f"итог: {ru(total[-1], 0)}", ha="right", va="top")
    top = int(len(t) * 0.05)
    axes[1].plot(share[top - 1], total[top - 1], "o", color=ORANGE, ms=8)
    axes[1].annotate(
        f"лучшие 5% сделок: {ru(total[top - 1], 0)}",
        (share[top - 1], total[top - 1]),
        (10, -4),
        textcoords="offset points",
        va="center",
    )
    axes[1].set(title="Сделки от лучшей к худшей", ylabel="накопленный результат", ylim=(0, None))
    axes[1].set_xlabel("доля сделок, %")
    finish(fig, "09_trades.png")


def by_year(s: Study) -> None:
    fig, ax = plt.subplots(figsize=(13, 4), layout="constrained")
    title(fig, "Шарп по годам на H4 после издержек")
    span = np.arange(2015, 2027)
    for j, (cfg, color, label) in enumerate(
        [(RULE, BLUE, "SAR по тренду, стоп 3 ATR"), (SMA, GRAY, "только SMA(200)")]
    ):
        x = s.net("H4", cfg)
        y = [sharpe(x[years(x) == year]) for year in span]
        at = span + (j - 0.5) * 0.38
        ax.bar(at, y, 0.36, color=color, label=label)
        for a, v in zip(at, y, strict=True):
            ax.annotate(
                ru(v, 1),
                (a, v),
                (0, 2 if v >= 0 else -2),
                textcoords="offset points",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=8.5,
            )
    ax.axvspan(2023.5, 2026.5, color="#f1f1f1", zorder=0)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set(xticks=span, ylabel="коэффициент Шарпа", xlim=(2014.5, 2026.5), ylim=(-0.9, 4.3))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", frameon=False)
    finish(fig, "10_years.png")


# Отдельный расчёт на H1 за 2022–2023 годы: насколько ошибка прогноза меньше, чем у ATR(14), %.
VOLATILITY = pd.DataFrame(
    {
        "ATR(5), ATR(14) и ATR(50) вместе": [4.8, 8.7, 13.6, 16.5],
        "ATR(14) + SAR": [0.0, 0.1, -0.1, -0.5],
        "SAR вместо ATR": [-62.9, -91.9, -100.2, -105.0],
    },
    index=[5, 10, 20, 50],
)


def volatility() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.9), layout="constrained")
    title(fig, "Прогноз волатильности на H1: точнее или хуже, чем по ATR(14)")
    groups = [(list(VOLATILITY)[:2], (BLUE, ORANGE)), (list(VOLATILITY)[2:], (ORANGE,))]
    for ax, (names, colors), head in zip(
        axes, groups, ("Добавили к ATR(14)", "Поставили SAR вместо ATR(14)"), strict=True
    ):
        for j, (name, color) in enumerate(zip(names, colors, strict=True)):
            at = np.arange(4) + (j - (len(names) - 1) / 2) * 0.38
            ax.bar(at, VOLATILITY[name], 0.36, color=color, label=name)
            for a, v in zip(at, VOLATILITY[name], strict=True):
                ax.annotate(
                    ru(v, 1),
                    (a, v),
                    (0, 3 if v >= 0 else -3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                )
        ax.axhline(0, color=INK, lw=0.8)
        ax.set(title=head, xticks=range(4), xticklabels=[f"{h} баров" for h in VOLATILITY.index])
        ax.margins(y=0.2)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", frameon=False)
    axes[0].set_ylabel("ошибка меньше (+) или больше (−), %")
    finish(fig, "11_volatility.png")
