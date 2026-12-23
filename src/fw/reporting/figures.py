"""Static dashboards for the public page."""

from __future__ import annotations

import io
import textwrap
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

SURFACE, CARD, EDGE, GRID = "#0b1220", "#101a2c", "#1f2c46", "#22314d"
INK, INK2, MUTED = "#eef3fb", "#b4c2d8", "#7d8fab"
BLUE, ORANGE, LOSS = "#3987e5", "#d95926", "#e5574b"
DIVERGING = ["#ffb4a8", "#f26b5b", "#c43c3c", "#7a2a33", "#2c3448"]
DIVERGING += ["#1c4f95", "#2a78d6", "#4d9bf0", "#a9d2ff"]
RC: dict[Any, Any] = {
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.facecolor": CARD,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": INK,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
}
VERDICTS = {
    "STRONG": ("✔ Подтверждено", "#0ca30c"),
    "WEAK": ("▲ Слабый результат", "#fab219"),
    "REJECT": ("✖ Отклонено", "#d03b3b"),
    "BLOCKED": ("✖ Контроль не пройден", "#d03b3b"),
    "IS_ONLY": ("● Только IS", "#7d8fab"),
    "RESEARCH": ("◆ Идёт исследование", "#3987e5"),
}
METHOD = {
    True: [
        "Сетка параметров задана до расчёта",
        "Каждый вариант рассчитан только на IS",
        "Выбран лучший Sharpe после издержек на IS",
        "Одна проверка выбора на отложенной истории OOS",
        "Поправка на число проверенных вариантов",
    ],
    False: [
        "Правило и параметры заданы до расчёта",
        "Сигнал считается по закрытому бару",
        "Сделка исполняется на следующем открытии",
        "Разрывы между контрактами не входят в P&L",
        "Расчёт только на IS, OOS закрыт",
    ],
}


@dataclass
class View:
    """What a page shows. curves hold cumulative P&L by (period, mode)."""

    card: dict[str, Any]
    curves: dict[tuple[str, str], pd.Series]
    trades: pd.DataFrame
    records: list[dict[str, Any]]
    anatomy: dict[str, Any]
    bars: dict[str, pd.DataFrame]

    @property
    def mode(self) -> str:
        return "net" if ("IS", "net") in self.curves else "gross"

    def journal(self) -> pd.DataFrame:
        """Trades of the main cost mode in order. The index is the explorer's trade number."""
        x = self.trades.loc[self.trades["mode"] == self.mode]
        return x.sort_values(["period", "entry"], kind="stable")


def num(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    if isinstance(value, float):
        text = f"{value:,.{digits}f}"
        return (text[1:] if float(text.replace(",", "")) == 0 and value < 0 else text).replace(
            ",", " "
        )
    return str(value)


def _card(fig: Any, x: float, y: float, w: float, h: float, title: str, note: str = "") -> Any:
    """Rounded panel in inches from the bottom left. Returns text axes measured in inches."""
    from matplotlib.patches import FancyBboxPatch

    width, height = fig.get_size_inches()
    ax = fig.add_axes((x / width, y / height, w / width, h / height), label=title)
    ax.set_axis_off()
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.add_patch(
        FancyBboxPatch(
            (0.02, 0.02),
            w - 0.04,
            h - 0.04,
            boxstyle="round,pad=0,rounding_size=0.12",
            facecolor=CARD,
            edgecolor=EDGE,
        )
    )
    ax.text(0.3, h - 0.3, title, va="top", fontsize=15, fontweight="bold")
    if note:
        ax.text(0.3, h - 0.66, note, va="top", fontsize=10.5, color=INK2)
    return ax


def _plot(fig: Any, x: float, y: float, w: float, h: float, label: str) -> Any:
    width, height = fig.get_size_inches()
    ax = fig.add_axes((x / width, y / height, w / width, h / height), label=label)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, color=GRID)
    return ax


def _short(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def _table(ax: Any, header: list[str], rows: list[list[str]], xs: list[float], top: float) -> None:
    """Left-aligned first column, right-aligned at xs for the others."""
    right = xs[-1]
    for i, row in enumerate([header, *rows]):
        y = top - i * 0.36
        if i % 2 == 0:
            ax.axhspan(
                y - 0.18,
                y + 0.18,
                0.3 / ax.get_xlim()[1],
                (right + 0.1) / ax.get_xlim()[1],
                color="#17233a",
            )
        for j, cell in enumerate(row):
            ax.text(
                xs[j],
                y,
                cell,
                va="center",
                ha="left" if j == 0 else "right",
                fontsize=10.5,
                color=INK2 if i == 0 else INK,
                fontweight="bold" if i == 0 else "normal",
            )


def _wrap(ax: Any, text: str, x: float, y: float, width: int, lines: int, **style: Any) -> float:
    rows = [r for part in text.splitlines() for r in (textwrap.wrap(part, width) or [""])]
    if len(rows) > lines:
        rows = [*rows[: lines - 1], _short(rows[lines - 1] + " …", width)]
    size = style.setdefault("fontsize", 11)
    ax.text(x, y, "\n".join(rows), va="top", linespacing=1.4, **style)
    return y - len(rows) * size * 1.4 * 1.17 / 72


def _dates(ax: Any) -> None:
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter

    locator = AutoDateLocator(maxticks=8, tz=ax.xaxis.get_major_locator().tz)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(ConciseDateFormatter(locator, tz=locator.tz))


def _thin(series: pd.Series) -> pd.Series:
    if len(series) <= 4000:
        return series
    index = pd.DatetimeIndex(series.index)
    daily = series.groupby(index.date).tail(1)
    return daily if len(daily) >= 250 else series.iloc[:: len(series) // 4000 + 1]


def drawdown(series: pd.Series) -> pd.Series:
    return series - series.cummax().clip(lower=0)


def _money(ax: Any, v: View, what: str) -> None:
    """IS is pale, OOS bright. Each period starts from a flat position and zero."""
    styles = {"net": (BLUE, "после"), "gross": (ORANGE, "до")}
    for (period, mode), series in v.curves.items():
        if what == "drawdown" and mode != v.mode:
            continue
        s = _thin(series if what == "pnl" else drawdown(series))
        color, label = styles[mode]
        ax.plot(
            s.index,
            s.to_numpy(),
            color=color,
            linewidth=1.8,
            alpha=0.6 if period == "IS" and ("OOS", mode) in v.curves else 1.0,
            label=f"{period} {label}",
        )
    ax.axhline(0, color=MUTED, linewidth=0.8)
    if ("OOS", v.mode) in v.curves:
        ax.axvline(v.curves["OOS", v.mode].index[0], color=INK2, linewidth=1, linestyle="--")
    _dates(ax)


def _key(params: dict[str, Any], names: list[str]) -> tuple[Any, ...]:
    return tuple(params[k] for k in names)


def _axes(v: View) -> tuple[list[str], list[str]]:
    """Two map axes and the other searched parameters."""
    axes = [k for k, values in v.card["grid"].items() if len(values) > 1] or list(v.card["grid"])
    return axes[:2], axes[2:]


def _matrix(v: View, value: Any) -> np.ndarray:
    """Slice of the search through the selected variant."""
    axes, fixed = _axes(v)
    best = v.card["params"]
    table = {
        _key(r["params"], axes): value(r)
        for r in v.records
        if _key(r["params"], fixed) == _key(best, fixed)
    }
    cols, rows = (v.card["grid"][k] for k in axes)
    return np.array([[table.get((c, r), np.nan) for c in cols] for r in rows], float)


def neighbours(v: View, record: dict[str, Any]) -> float | None:
    """Median Sharpe one grid step away. A lone peak has weak neighbours."""
    grid = v.card["grid"]
    names = list(grid)
    table = {_key(r["params"], names): r["net"]["sharpe"] for r in v.records}
    here = _key(record["params"], names)
    found = []
    for i, name in enumerate(names):
        at = list(grid[name]).index(here[i])
        for j in (at - 1, at + 1):
            if 0 <= j < len(grid[name]):
                near = table.get((*here[:i], grid[name][j], *here[i + 1 :]))
                found += [near] if near is not None else []
    return float(np.median(found)) if found else None


def _landscape(fig: Any, v: View, y: float) -> None:
    """Relief of the search, the other parameters, and the same map by IS periods."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    axes, fixed = _axes(v)
    cols, rows = (list(v.card["grid"][k]) for k in axes)
    best, unit = v.card["params"], v.card["unit"]
    i, j = rows.index(best[axes[1]]), cols.index(best[axes[0]])
    cmap = LinearSegmentedColormap.from_list("pnl", DIVERGING)
    width, height = fig.get_size_inches()

    def ticks(axis: Any, values: list[Any], most: int) -> None:
        step = -(-len(values) // most)
        axis.set_ticks(range(0, len(values), step), [str(t) for t in values[::step]])

    _card(
        fig, 0.3, y, 9.7, 5.6, "Ландшафт прибыльности на IS", f"высота — P&L после издержек, {unit}"
    )
    z = _matrix(v, lambda r: r["net"]["net_profit"])
    limit = max(float(np.nanmax(np.abs(z))), 1e-12)
    ax: Any = fig.add_axes(
        (0.9 / width, (y + 0.1) / height, 8.4 / width, 4.7 / height), projection="3d", label="3d"
    )
    ax.patch.set_visible(False)
    gx, gy = np.meshgrid(range(len(cols)), range(len(rows)))
    ax.plot_surface(
        gx, gy, z, cmap=cmap, norm=TwoSlopeNorm(0, -limit, limit), rcount=120, ccount=120, lw=0
    )
    ax.scatter([j], [i], [z[i, j]], s=70, c="white", edgecolor=SURFACE, depthshade=False, zorder=9)
    ax.text(j, i, z[i, j] + limit * 0.12, "выбран", ha="center", zorder=10)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0, 0, 0, 0))
        axis._axinfo["grid"].update(color=GRID, linewidth=0.6)
    ticks(ax.xaxis, cols, 6)
    ticks(ax.yaxis, rows, 6)
    ax.set(xlabel=axes[0], ylabel=axes[1])
    ax.set_box_aspect((1.5, 1.5, 0.8), zoom=1.15)

    if fixed:
        _card(fig, 10.2, y, 9.5, 5.6, "Остальные параметры", "медианный P&L всех вариантов")
        bars = [
            (
                f"{k}\n{value}",
                [r["net"]["net_profit"] for r in v.records if r["params"][k] == value],
            )
            for k in fixed
            for value in v.card["grid"][k]
        ][:16]
        side = _plot(fig, 11.3, y + 1.0, 8.1, 3.5, "others")
        _bars(side, range(len(bars)), pd.Series([float(np.median(b)) for _, b in bars]), 0.7)
        side.set_xticks(range(len(bars)), [name for name, _ in bars], fontsize=9)
        side.set_ylabel(unit)
    else:
        profit = np.array([r["net"]["net_profit"] for r in v.records])
        share = f"прибыльны {(profit > 0).mean():.0%} из {len(profit)}, медиана {num(float(np.median(profit)))} {unit}"
        _card(fig, 10.2, y, 9.5, 5.6, "Все варианты перебора", share)
        side = _plot(fig, 11.1, y + 0.95, 8.3, 3.6, "variants")
        side.hist(profit, bins=min(50, max(6, len(profit) // 4)), color=BLUE, edgecolor=CARD)
        side.axvline(z[i, j], color="white", linewidth=2, label="выбранный вариант")
        side.axvline(0, color=MUTED, linewidth=1, linestyle="--", label="ноль")
        side.set(xlabel=f"P&L после издержек, {unit}", ylabel="число вариантов")
        side.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, labelcolor=INK2)

    labels = v.card.get("periods") or []
    if not labels:
        return
    y -= 4.3
    _card(
        fig,
        0.3,
        y,
        19.4,
        4.1,
        "Устойчивость по времени: та же карта по частям IS",
        f"P&L после издержек, {unit}. Синий — прибыль, красный — убыток, кружок — выбранный вариант",
    )
    maps = [_matrix(v, lambda r, n=n: r["periods"][n]) for n in range(len(labels))]
    limit = max(max(float(np.nanmax(np.abs(m))) for m in maps), 1e-12)
    norm = TwoSlopeNorm(0, -limit, limit)
    each = 17.6 / len(labels)
    for n, (label, m) in enumerate(zip(labels, maps, strict=True)):
        ax = _plot(fig, 1.2 + n * each, y + 0.7, each - 0.5, 2.1, f"period{n}")
        ax.grid(False)
        shown = ax.imshow(m, cmap=cmap, norm=norm, aspect="auto", origin="lower")
        ax.plot(
            [j], [i], "o", markersize=11, markerfacecolor="none", markeredgecolor="white", mew=2
        )
        ax.set_title(f"{label}: {num(float(m[i, j]))}", fontsize=10.5)
        ax.set_xlabel(axes[0])
        ticks(ax.xaxis, cols, 6)
        ticks(ax.yaxis, rows if n == 0 else [], 6) if n == 0 else ax.set_yticks([])
        if n == 0:
            ax.set_ylabel(axes[1])
    bar = fig.add_axes((18.75 / width, (y + 0.7) / height, 0.15 / width, 2.1 / height))
    fig.colorbar(shown, cax=bar).outline.set_visible(False)


def _heat(fig: Any, v: View, x: float, y: float, w: float, h: float) -> None:
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb
    from matplotlib.patches import Rectangle

    axes, fixed = _axes(v)
    best = v.card["params"]
    note = "Sharpe на бар после издержек. Белая рамка — выбранный вариант"
    if fixed:
        note += "\nСрез при " + _short(", ".join(f"{k}={best[k]}" for k in fixed), 60)
    _card(fig, x, y, w, h, "Карта перебора на IS", note)
    table = {
        _key(r["params"], axes): r["net"]["sharpe"]
        for r in v.records
        if _key(r["params"], fixed) == _key(best, fixed)
    }
    ax = _plot(fig, x + 1.2, y + 0.85, w - 1.6, h - 2.1, "heat")
    limit = max(max(abs(s) for s in table.values()), 1e-12)
    norm = TwoSlopeNorm(0, -limit, limit)
    cmap = LinearSegmentedColormap.from_list("pnl", DIVERGING)
    cols = list(v.card["grid"][axes[0]])
    if len(axes) == 1:
        values = [table.get((c,), np.nan) for c in cols]
        ax.bar(
            range(len(cols)), values, width=0.7, color=[BLUE if s >= 0 else LOSS for s in values]
        )
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.patches[cols.index(best[axes[0]])].set(edgecolor="white", linewidth=2.2)
        ax.set_ylabel("Sharpe на бар")
        rows: list[Any] = []
    else:
        rows = list(v.card["grid"][axes[1]])
        matrix = _matrix(v, lambda r: r["net"]["sharpe"])
        ax.grid(False)
        ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=norm, aspect="auto", origin="lower")
        if matrix.size <= 100:
            for (i, j), s in np.ndenumerate(matrix):
                light = np.dot(to_rgb(cmap(norm(s))), (0.2126, 0.7152, 0.0722)) > 0.5
                text = f"{s:+.3f}" if np.isfinite(s) else "—"
                ax.text(j, i, text, ha="center", va="center", color=SURFACE if light else INK)
        i, j = rows.index(best[axes[1]]), cols.index(best[axes[0]])
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="white", lw=2.6))
        ax.set_ylabel(axes[1])
    ax.set_xlabel(axes[0])
    for axis, ticks in ((ax.xaxis, cols), (ax.yaxis, rows)):
        if ticks:
            step = len(ticks) // 12 + 1
            axis.set_ticks(range(0, len(ticks), step), [str(t) for t in ticks[::step]])


def _png(fig: Any) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    return buf.getvalue()


def dashboard(v: View) -> bytes:
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    c = v.card
    grid = bool(c["grid"])
    relief = grid and len(_axes(v)[0]) == 2 and min(map(len, map(c["grid"].get, _axes(v)[0]))) > 2
    height = (14.8 if grid else 9.8) + relief * (5.8 + 4.3 * bool(c.get("periods")))
    with rc_context(RC):
        fig = Figure(figsize=(20, height))
        fig.text(
            0.5,
            1 - 0.3 / height,
            _short(f"{c['folder']} · {c['name']}", 60),
            ha="center",
            va="top",
            fontsize=26,
            fontweight="bold",
        )
        fig.text(
            0.5,
            1 - 0.95 / height,
            f"{_short(', '.join(c['tickers']), 60)} · {c['tf']} · {c['first']} — {c['last']} · "
            f"вариантов {c['trials']} · P&L, {c['unit']}",
            ha="center",
            va="top",
            fontsize=13,
            color=INK2,
        )
        y = height - 4.9
        ax = _card(fig, 0.3, y, 6.9, 3.4, "Как работает система")
        _wrap(ax, c["rule"], 0.3, 2.65, 62, 10)
        ax = _card(fig, 7.4, y, 6.0, 3.4, "Параметры")
        rows = [
            [
                _short(k, 18),
                _short(", ".join(map(str, c["grid"].get(k, ["—"]))), 28),
                _short(str(p), 10),
            ]
            for k, p in c["params"].items()
        ]
        if len(rows) > 5:
            rows = [*rows[:5], [f"и ещё {len(rows) - 5}", "", ""]]
        _table(ax, ["Параметр", "Сетка", "Выбран"], rows or [["нет", "", ""]], [0.4, 4.6, 5.6], 2.5)
        ax = _card(fig, 13.6, y, 6.1, 3.4, "Методика")
        for i, step in enumerate(METHOD[grid], 1):
            ax.plot([0.5], [2.75 - (i - 0.5) * 0.5], "o", markersize=18, color="#1c4f95")
            ax.text(
                0.5, 2.75 - (i - 0.5) * 0.5, str(i), ha="center", va="center", fontweight="bold"
            )
            ax.text(0.85, 2.75 - (i - 0.5) * 0.5, step, va="center")
        if grid:
            y -= 5.0
            _heat(fig, v, 0.3, y, 9.7, 4.8)
            ax = _card(
                fig,
                10.2,
                y,
                9.5,
                4.8,
                "Лучшие варианты на IS",
                "★ выбран. На OOS проверяется только он. «Соседи» — медиана Sharpe на шаг рядом",
            )
            ranked = sorted(v.records, key=lambda r: -r["net"]["sharpe"])[:8]
            _table(
                ax,
                ["Вариант", "Sharpe", "Соседи", "P&L", "Просадка", "Сделок"],
                [
                    [
                        ("★ " if r["params"] == c["params"] else "")
                        + _short(", ".join(f"{k}={r['params'][k]}" for k in c["grid"]), 34),
                        num(r["net"]["sharpe"], 4),
                        num(neighbours(v, r), 4),
                        num(r["net"]["net_profit"]),
                        num(r["net"]["max_drawdown"]),
                        num(r["net"]["trades"]),
                    ]
                    for r in ranked
                ],
                [0.4, 4.5, 5.6, 6.8, 8.1, 9.0],
                3.55,
            )
        if relief:
            y -= 5.8
            _landscape(fig, v, y)
            y -= 4.3 * bool(c.get("periods"))
        y -= 4.4
        _card(
            fig,
            0.3,
            y,
            7.6,
            4.2,
            "Накопленный P&L",
            "до и после издержек, IS и OOS считаются с нуля",
        )
        ax = _plot(fig, 1.4, y + 0.5, 6.2, 2.6, "pnl")
        _money(ax, v, "pnl")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=9.5, labelcolor=INK2)
        _card(fig, 8.1, y, 5.3, 4.2, "Просадка", "от максимума внутри периода")
        _money(_plot(fig, 9.1, y + 0.5, 4.0, 2.7, "drawdown"), v, "drawdown")
        ax = _card(fig, 13.6, y, 6.1, 4.2, "Этап")
        text, color = VERDICTS[c["label"]]
        ax.text(
            0.45,
            3.25,
            text,
            va="center",
            fontsize=13,
            fontweight="bold",
            color=SURFACE if color in ("#fab219", "#7d8fab") else "white",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=color, edgecolor="none"),
        )
        _wrap(ax, c["reason"], 0.3, 2.9, 56, 4, fontsize=10.5, color=INK2)
        rows = [
            [
                f"{p} {'после' if m == 'net' else 'до'}",
                num(row["net_profit"]),
                num(row["sharpe"], 4),
                num(row["trades"]),
                num(row.get("dsr")),
            ]
            for p, modes in c["metrics"].items()
            for m, row in modes.items()
        ]
        _table(
            ax,
            ["Издержки", "P&L", "Sharpe", "Сделок", "DSR"],
            rows,
            [0.4, 2.7, 3.8, 4.8, 5.6],
            1.75,
        )
        fig.text(0.3 / 20, 0.12 / height, FOOTER, fontsize=9.5, color=MUTED)
        return _png(fig)


FOOTER = (
    "Источник: MOEX AlgoPack. Sharpe на бар, не годовой. "
    "Исторический бэктест. Не является торговой рекомендацией."
)


def _bars(ax: Any, x: Any, values: pd.Series, width: float) -> None:
    ax.bar(x, values, width=width, color=np.where(values >= 0, BLUE, LOSS), linewidth=0)
    ax.axhline(0, color=MUTED, linewidth=0.8)


def trade_chart(v: View) -> bytes:
    """Sequence, distribution, excursions and calendar of the selected variant."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    t = v.journal()
    unit = v.card["unit"]
    with rc_context(RC):
        fig = Figure(figsize=(20, 13.2))
        height = 13.2
        cost = "после издержек" if v.mode == "net" else "до издержек"
        fig.text(
            0.5,
            1 - 0.3 / height,
            _short(f"{v.card['folder']} · {v.card['name']} · последовательность сделок", 80),
            ha="center",
            va="top",
            fontsize=24,
            fontweight="bold",
        )
        fig.text(
            0.5,
            1 - 0.9 / height,
            f"Участков позиций {len(t)}, P&L {cost}. Синий — прибыль, красный — убыток. "
            "Позиция при смене контракта делится на участки",
            ha="center",
            va="top",
            fontsize=12.5,
            color=INK2,
        )
        if t.empty:
            fig.text(0.5, 0.5, "Сделок нет", ha="center", fontsize=20)
            return _png(fig)
        order = np.arange(1, len(t) + 1)
        split = int((t.period == "IS").sum())
        _card(fig, 0.3, 8.1, 19.4, 3.9, "P&L каждой сделки по порядку", unit)
        ax = _plot(fig, 1.4, 8.6, 18.0, 2.4, "sequence")
        _bars(ax, order, t.pnl, 0.8 if len(t) < 400 else 1.0)
        _card(fig, 0.3, 4.4, 19.4, 3.5, "Накопленный P&L по сделкам", f"{unit}, отдельно IS и OOS")
        total = _plot(fig, 1.4, 4.9, 18.0, 2.0, "cumulative")
        for period, group in t.groupby("period", sort=False):
            xs = order[(t.period == period).to_numpy()]
            total.plot(
                np.r_[xs[0] - 1, xs],
                np.r_[0, group.pnl.cumsum()],
                color=BLUE,
                linewidth=2,
                drawstyle="steps-pre",
            )
        total.axhline(0, color=MUTED, linewidth=0.8)
        for axis in (ax, total):
            axis.set_xlim(0, max(len(t), 20) + 1)
            axis.xaxis.get_major_locator().set_params(integer=True)
            if 0 < split < len(t):
                axis.axvline(split + 0.5, color=INK2, linewidth=1, linestyle="--")
                axis.text(split + 0.5, axis.get_ylim()[1], " OOS", color=INK2, va="top")
        _card(fig, 0.3, 0.5, 6.3, 3.7, "Распределение P&L", "число сделок")
        ax = _plot(fig, 1.2, 1.1, 5.1, 2.1, "histogram")
        edges = np.histogram_bin_edges(t.pnl, bins=min(40, max(5, int(len(t) ** 0.5) * 2)))
        # Keep zero on an edge, so each bar has one sign.
        step = edges[1] - edges[0]
        low, high = np.floor(edges[0] / step), np.ceil(edges[-1] / step)
        edges = np.arange(low, high + 1) * step
        for part, color in ((t.pnl[t.pnl >= 0], BLUE), (t.pnl[t.pnl < 0], LOSS)):
            ax.hist(part, bins=edges, color=color, edgecolor=CARD, linewidth=1)
        ax.set_xlabel(f"P&L сделки, {unit}")
        ax.yaxis.get_major_locator().set_params(integer=True)
        _card(
            fig, 6.8, 0.5, 6.4, 3.7, "Ход цены внутри сделки", "MFE — лучший, MAE — худший момент"
        )
        ax = _plot(fig, 7.8, 1.1, 5.1, 2.1, "excursions")
        for mask, color, label in (
            (t.pnl >= 0, BLUE, "прибыль"),
            (t.pnl < 0, LOSS, "убыток"),
        ):
            ax.scatter(
                -t.mae[mask], t.mfe[mask], s=30, color=color, edgecolor=CARD, lw=0.6, label=label
            )
        ax.set(xlabel=f"MAE, {unit}", ylabel="MFE")
        ax.legend(fontsize=9, labelcolor=INK2, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
        by, table = calendar(t)
        _card(fig, 13.4, 0.5, 6.3, 3.7, f"P&L по {by}", "по времени входа, Москва")
        ax = _plot(fig, 14.4, 1.1, 5.0, 2.1, "calendar")
        _bars(ax, range(len(table)), table["P&L"], 0.7)
        step = len(table) // 7 + 1
        ax.set_xticks(range(0, len(table), step), [str(i) for i in table.index[::step]])
        fig.text(0.3 / 20, 0.12 / height, FOOTER, fontsize=9.5, color=MUTED)
        return _png(fig)


def pattern_chart(v: View) -> bytes:
    """Mean P&L by conditions known before entry. IS only."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    factors = v.anatomy["factors"]
    rows = max(1, -(-len(factors) // 4))
    height = 1.9 + 3.7 * rows
    with rc_context(RC):
        fig = Figure(figsize=(20, height))
        fig.text(
            0.5,
            1 - 0.3 / height,
            _short(f"{v.card['folder']} · {v.card['name']} · закономерности сделок на IS", 80),
            ha="center",
            va="top",
            fontsize=24,
            fontweight="bold",
        )
        fig.text(
            0.5,
            1 - 0.9 / height,
            f"Средний P&L позиции, {v.card['unit']}, и число позиций по условиям, известным до входа. "
            "p с поправкой Холма: чем больше, тем вероятнее случайность",
            ha="center",
            va="top",
            fontsize=12.5,
            color=INK2,
        )
        if not factors:
            text = f"Позиций {v.anatomy['positions']}. Для сравнения групп их мало"
            fig.text(0.5, 0.4, text, ha="center", fontsize=18)
        for i, f in enumerate(factors):
            x, y = 0.3 + 4.87 * (i % 4), height - 5.1 - 3.7 * (i // 4)
            _card(fig, x, y, 4.75, 3.55, f["title"], f"p = {f['p_holm']:.3f}")
            ax = _plot(fig, x + 0.85, y + 0.75, 3.65, 1.85, f["key"])
            means = pd.Series([g["mean"] for g in f["groups"]])
            _bars(ax, range(len(means)), means, 0.7)
            labels = [f"{g['group']}\n{g['n']}" for g in f["groups"]]
            ax.set_xticks(range(len(means)), labels, fontsize=9)
        fig.text(0.3 / 20, 0.12 / height, FOOTER, fontsize=9.5, color=MUTED)
        return _png(fig)


def calendar(t: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """P&L by entry date with a step that suits the sample length."""
    entry = pd.to_datetime(t.entry)
    days = (entry.max() - entry.min()).days if len(t) else 0
    by, form = (
        ("годам", "%Y") if days > 1100 else ("месяцам", "%Y-%m") if days > 62 else ("дням", "%m-%d")
    )
    g = t.pnl.groupby(entry.dt.strftime(form))
    return by, pd.DataFrame(
        {"Сделок": g.size(), "P&L": g.sum(), "Доля прибыльных": g.agg(lambda x: (x > 0).mean())}
    ).rename_axis("Период")
