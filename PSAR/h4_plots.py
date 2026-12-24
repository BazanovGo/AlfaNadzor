"""Графики отчёта о правиле «SAR по тренду» на H4. Данные — data/psar_h4, см. h4_trades.py."""

from typing import Any

import h4_trades as T
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sma_grid as M
import talib
from h4_trades import ALL
from psar_charts import BLUE, GRAY, HEAT, INK, ORANGE, SOFT, ru, title
from psar_extra import asset
from psar_research import HERE
from scipy import stats

from fw.features import _psar

EARLY, LATE = "2015–2023", "2024–2026"
FULL = T.TEAM
WHOLE = {
    "сделок",
    "прибылей подряд, максимум",
    "убытков подряд, максимум",
    "серий",
    "убытков подряд",
}
SMALL = {"AHPR", "SD HPR", "среднее геометрическое G", "EGM = √(AHPR² − SD²)"}


def keep(name: str, folder_name: str = "h4") -> None:
    """Графики для страницы на GitHub. Остальные живут только в ноутбуке."""
    folder = HERE / "charts" / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    plt.savefig(folder / f"{name}.png", dpi=130, bbox_inches="tight", pad_inches=0.15)


def days(system: str = "SAR") -> pd.DataFrame:
    d: pd.DataFrame = pd.read_pickle(T.OUT / f"{T.SYSTEMS[system][1]}days.pkl")
    return d


def load(system: str = "SAR") -> pd.DataFrame:
    d: pd.DataFrame = pd.read_pickle(T.OUT / f"{T.SYSTEMS[system][1]}trades.pkl")
    return d


def shown(t: pd.DataFrame, rows: list[str] | None = None) -> Any:
    """Характеристики в строках, инструменты в столбцах; знаки после запятой — по смыслу строки."""
    t = t.loc[rows] if rows else t

    def text(name: str, v: float) -> str:
        if not np.isfinite(v):
            return "—"
        if name in WHOLE:
            return ru(v, 0)
        if name in SMALL:
            return ru(v, 4)
        if name.startswith("p "):
            return ru(v, 3)
        return ru(v, 0 if abs(v) >= 1000 else (1 if abs(v) >= 100 else 2))

    return pd.DataFrame(
        {c: [text(str(i), t.loc[i, c]) for i in t.index] for c in t}, index=t.index
    ).style


def grid(n: int = 8, height: float = 6.2, **more: Any) -> tuple[plt.Figure, Any]:
    fig, axes = plt.subplots(2, 4, figsize=(14, height), layout="constrained", **more)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def pick(d: pd.DataFrame, name: str, late: bool) -> pd.DataFrame:
    x = d[d.asset == name]
    return x[(x.year >= 2024) == late]


def fig_equity(d: pd.DataFrame) -> None:
    fig, axes = grid()
    title(fig, "Накопленный результат одного и того же объёма без реинвестирования, % цены входа")
    for ax, name in zip(axes, ALL, strict=True):
        x = d[d.asset == name]
        when = x.exit.dt.tz_localize(None)
        for side, color, label in ((0, BLUE, "все"), (1, GRAY, "Long"), (-1, ORANGE, "Short")):
            y = x.pct.where((x.side == side) | (side == 0), 0).cumsum()
            ax.plot(when, y, color=color, lw=2 if side == 0 else 1.2, label=label)
        start = pd.Timestamp("2024-01-01")
        ax.axvspan(max(start, when.min()), when.max(), color="#f1f1f1", zorder=0)
        ax.axhline(0, color=INK, lw=0.7)
        ax.set_title(f"{name}: {len(x)} сделок")
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%m.%y"))
    axes[0].legend(frameon=False, fontsize=8)


def fig_years(d: pd.DataFrame) -> None:
    t = d.pivot_table(index="asset", columns="year", values="r", aggfunc="sum").loc[list(ALL)]
    fig, ax = plt.subplots(figsize=(14, 3.9), layout="constrained")
    title(fig, "Итог года по инструментам, R (1 R — ход в 3 ATR при входе)")
    ax.imshow(t, cmap=HEAT, vmin=-15, vmax=15, aspect="auto")
    for (i, j), v in np.ndenumerate(t.to_numpy()):
        if np.isfinite(v):
            ax.text(j, i, ru(v, 1), ha="center", va="center", color="white" if abs(v) > 8 else INK)
    ax.set_facecolor("white")
    ax.set_xticks(range(t.shape[1]), t.columns)
    ax.set_yticks(range(len(t)), t.index)
    ax.grid(visible=False)


def fig_shape(d: pd.DataFrame) -> None:
    fig, axes = grid()
    title(
        fig, "Распределение результатов сделок, R. Линия — нормальное с теми же средним и разбросом"
    )
    edges = np.arange(-2, 6.01, 0.25)
    for ax, name in zip(axes, ALL, strict=True):
        x = d[d.asset == name].r
        v = x.clip(-1.99, 5.99)
        ax.hist(v[v <= 0], edges, color=ORANGE)
        ax.hist(v[v > 0], edges, color=BLUE)
        z = np.linspace(-3, 6, 200)
        ax.plot(z, stats.norm.pdf(z, x.mean(), x.std()) * len(x) * 0.25, color=INK, lw=1.3)
        ax.axvline(x.mean(), color=INK, lw=1, ls=":")
        ax.set_xlim(-2.5, 6)
        ax.set_title(f"{name}: среднее {ru(x.mean())} R")
    for ax in axes[4:]:
        ax.set_xlabel("R; всё больше 6 — в последнем столбике")


def shape_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in ALL:
        x = d[d.asset == name]
        z = ((x.r - x.r.mean()) / x.r.std()).to_numpy()
        fake = np.random.default_rng(T.RNG).standard_normal((2000, len(z)))
        fake = np.sort(
            (fake - fake.mean(1, keepdims=True)) / fake.std(1, ddof=1, keepdims=True), axis=1
        )
        steps = np.arange(1, len(z) + 1) / len(z)
        gap = lambda v, s=steps: np.maximum(  # noqa: E731
            (s - stats.norm.cdf(v)).max(-1), (stats.norm.cdf(v) - s + 1 / len(s)).max(-1)
        )
        p = (1 + (gap(fake) >= gap(np.sort(z))).sum()) / 2001
        top = np.sort(x.r)[::-1]
        k = max(1, round(len(x) * 0.05))
        rows.append(
            (
                name,
                len(x),
                stats.skew(x.r),
                stats.kurtosis(x.r),
                p,
                k,
                x.r.sum(),
                x.r.sum() - top[:k].sum(),
            )
        )
    cols = [
        "инструмент",
        "сделок",
        "асимметрия",
        "эксцесс",
        "p нормальности",
        "5% лучших — это сделок",
    ]
    return pd.DataFrame(rows, columns=[*cols, "итог, R", "без них, R"])


def fig_tests(d: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), layout="constrained")
    title(fig, "Тесты Винса. Внутри серой полосы порядок сделок неотличим от случайного")
    for ax, key, head in zip(
        axes,
        ("Z", "корреляция соседних"),
        ("Серийный тест: Z", "Корреляция соседних сделок"),
        strict=True,
    ):
        for k, (period, color) in enumerate(((EARLY, BLUE), (LATE, ORANGE))):
            t = T.tests(d, period)
            at = [ALL.index(c) + (k - 0.5) * 0.3 for c in t]
            if key != "Z":
                for i, c in zip(at, t, strict=True):
                    limit = 1.96 / np.sqrt(t.loc["сделок", c])
                    ax.bar(i, 2 * limit, 0.3, bottom=-limit, color="#ececec", zorder=1)
            ax.scatter(at, t.loc[key], s=55, color=color, zorder=3, label=period)
        if key == "Z":
            ax.axhspan(-1.96, 1.96, color="#ececec", zorder=0)
            ax.set_ylim(-3, 3)
        else:
            ax.set_ylim(-0.4, 0.4)
        ax.axhline(0, color=INK, lw=0.7)
        ax.set_xticks(range(8), ALL)
        ax.set_title(head)
        ax.grid(axis="x", visible=False)
    axes[0].text(
        7.4, 2.35, "выше — прибыли и убытки чередуются", ha="right", fontsize=8.5, color=SOFT
    )
    axes[0].text(7.4, -2.55, "ниже — идут сериями", ha="right", fontsize=8.5, color=SOFT)
    axes[1].legend(frameon=False, loc="upper left", ncols=2)


def fig_pairs(d: pd.DataFrame) -> None:
    fig, axes = grid()
    title(fig, "Прошлая сделка и следующая, R. При зависимости точки вытянулись бы вдоль линии")
    for ax, name in zip(axes, ALL, strict=True):
        x = d[d.asset == name].r.to_numpy()
        a, b = np.clip(x[:-1], -2, 6), np.clip(x[1:], -2, 6)
        ax.scatter(a, b, s=11, color=BLUE, alpha=0.45, lw=0)
        slope, start = np.polyfit(x[:-1], x[1:], 1)
        ax.plot([-2, 6], [start - 2 * slope, start + 6 * slope], color=ORANGE, lw=1.8)
        ax.axhline(0, color=INK, lw=0.6)
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_title(f"{name}: корреляция {ru(T.corr(x, 1))}")
        ax.set(xlim=(-2.2, 6.2), ylim=(-2.2, 6.2))
    for ax in axes[4:]:
        ax.set_xlabel("прошлая сделка, R")
    for ax in (axes[0], axes[4]):
        ax.set_ylabel("следующая, R")


def fig_patterns(p: pd.DataFrame) -> None:
    names = [n for n in ALL if n in set(p["инструмент"])] + ["все вместе"]
    z, q = (
        p.pivot(index="условие", columns="инструмент", values=c).loc[T.FEATURES, names]
        for c in ("связь", "p")
    )
    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    title(
        fig,
        "Связь результата сделки с условиями до входа, 2015–2023. Жирное — p < 0,05 без поправки",
    )
    ax.imshow(z, cmap=HEAT, vmin=-0.4, vmax=0.4, aspect="auto")
    for (i, j), v in np.ndenumerate(z.to_numpy()):
        strong = q.iloc[i, j] < 0.05
        ax.text(
            j,
            i,
            ru(v) if np.isfinite(v) else "—",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold" if strong else "normal",
        )
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(z)), z.index, fontsize=9)
    ax.grid(visible=False)


def fig_path(d: pd.DataFrame) -> None:
    x = d[d.year < 2024]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1), layout="constrained")
    title(fig, "Как живут сделки, 2015–2023, все инструменты")
    win = x.r > 0
    for use, color, label in ((~win, ORANGE, "убыточные"), (win, BLUE, "прибыльные")):
        axes[0].scatter(
            x.mae[use].clip(0, 2),
            x.mfe[use].clip(0, 6),
            s=10,
            color=color,
            alpha=0.5,
            lw=0,
            label=label,
        )
    axes[0].set(
        title="Худший и лучший ход внутри сделки, R", xlabel="худший ход", ylabel="лучший ход"
    )
    axes[0].legend(frameon=False)
    zone = pd.cut(x.bars, [0, 6, 12, 24, 48, 999], labels=["1–6", "7–12", "13–24", "25–48", "49+"])
    g = x.groupby(zone, observed=True).r.agg(["sum", "size"])
    axes[1].bar(range(len(g)), g["sum"], color=[BLUE if v > 0 else ORANGE for v in g["sum"]])
    for i, (v, n) in enumerate(zip(g["sum"], g["size"], strict=True)):
        up = v > 0
        axes[1].annotate(
            f"{n} сд.",
            (i, v),
            (0, 3 if up else -3),
            textcoords="offset points",
            ha="center",
            va="bottom" if up else "top",
            fontsize=8.5,
        )
    axes[1].set_xticks(range(len(g)), g.index)
    axes[1].set(title="Суммарный итог по длительности, R", xlabel="баров H4")
    axes[1].axhline(0, color=INK, lw=0.7)
    axes[1].margins(y=0.12)
    t = T.path_table(d)
    axes[2].bar(range(len(t)), t["rest"], color=BLUE)
    axes[2].set_xticks(range(len(t)), [s.replace(" … ", "\n…") for s in t["z"]], fontsize=8)
    axes[2].set(
        title="Сколько сделка приносит после 5-го бара, R", xlabel="результат к 5-му бару, R"
    )
    for ax in axes[1:]:
        ax.grid(axis="x", visible=False)


def fig_growth(d: pd.DataFrame) -> None:
    fig, axes = grid(height=6.6)
    title(fig, "Функция Винса: прирост капитала за одну сделку при каждом f, %")
    f = np.linspace(0, 0.995, 400)
    for ax, name in zip(axes, ALL, strict=True):
        top = 0.5
        for late, color, label in ((False, BLUE, EARLY), (True, ORANGE, LATE)):
            x = pick(d, name, late).pct.to_numpy()
            if len(x) < 15:
                continue
            g = (T.growth(x, f) - 1) * 100
            best = T.best_f(x)
            ax.plot(f, g, color=color, lw=1.9, label=label)
            peak = float((T.growth(x, np.array([best]))[0] - 1) * 100)
            ax.plot(best, peak, "o", color=color, ms=6)
            ax.annotate(
                ru(best),
                (best, peak),
                (0, -14 if late and len(pick(d, name, False)) >= 15 else 6),
                textcoords="offset points",
                ha="left" if best == 0 else "center",
                fontsize=9,
                color=color,
            )
            top = max(top, peak)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_ylim(-1.2 * top, 1.35 * top)
        ax.set_title(name)
    for ax in axes[4:]:
        ax.set_xlabel("f")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")


def fig_uncertain(d: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.8), layout="constrained")
    title(fig, "Оптимальное f и его 95% интервал: точка почти ничего не говорит без интервала")
    for k, (period, color) in enumerate(((EARLY, BLUE), (LATE, ORANGE))):
        t = T.summary(d, period)
        at = np.array([ALL.index(c) + (k - 0.5) * 0.28 for c in t])
        ax.vlines(
            at,
            t.loc["f: нижняя граница 95%"],
            t.loc["f: верхняя граница 95%"],
            color=color,
            lw=5,
            alpha=0.35,
        )
        ax.scatter(at, t.loc["оптимальное f"], s=50, color=color, zorder=3, label=period)
    ax.set_xticks(range(8), ALL)
    ax.set_ylim(-0.03, 1)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncols=2, loc="upper right")


def fig_forward(d: pd.DataFrame) -> None:
    share = np.linspace(0, 1, 101)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), layout="constrained")
    title(fig, "f выбрано на 2015–2023, торговля в 2024–2026: что стало бы с капиталом")
    colors = [INK, ORANGE, "#d9a400", BLUE, "#00b894"]
    for name, color in zip(FULL, colors, strict=True):
        a, b = (pick(d, name, late).pct.to_numpy() for late in (False, True))
        h = np.maximum(1 + np.outer(share * T.best_f(a), b / -a.min()), 1e-9)
        axes[0].plot(share, h.prod(1), color=color, lw=2, label=name)
        axes[1].plot(share, T.fall(h) * 100, color=color, lw=2, label=name)
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.01, 20)
    axes[0].set_yticks([0.01, 0.1, 1, 10], ["0,01", "0,1", "1", "10"])
    axes[0].axhline(1, color=INK, lw=0.8)
    axes[0].set(title="Во сколько раз изменился капитал", xlabel="доля от оптимального f")
    axes[1].axhline(20, color=SOFT, lw=1, ls=":")
    axes[1].set(
        title="Худшая просадка по закрытым сделкам, %",
        xlabel="доля от оптимального f",
        ylim=(0, 101),
    )
    axes[0].legend(frameon=False, loc="lower left")


def fig_risk(d: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.6), sharey=True, layout="constrained")
    title(fig, "Цена роста: вероятность просадки больше 20% и 50% за три года, сделки 2015–2023")
    f = np.linspace(0, 0.6, 31)
    for ax, name in zip(axes, FULL, strict=True):
        x = pick(d, name, False)
        v = x.pct.to_numpy()
        n = int(round(3 * T.vince(x)["сделок в год"]))
        some = (v / -v.min())[np.random.default_rng(T.RNG).integers(0, len(v), (2000, n))]
        falls = np.array([T.fall(1 + k * some) for k in f])
        ax.plot(f, (falls > 0.2).mean(1) * 100, color=ORANGE, lw=1.9, label="больше 20%")
        ax.plot(f, (falls > 0.5).mean(1) * 100, color="#9d1f1f", lw=1.9, label="больше 50%")
        ax.axvline(T.best_f(v), color=BLUE, lw=1.6, ls="--", label="оптимальное f")
        ax.set_title(name)
        ax.set_xlabel("f")
    axes[0].set_ylabel("вероятность, %")
    axes[0].legend(frameon=False, fontsize=8, loc="center right")


def fig_surface(d: pd.DataFrame, one: str = "Si", two: str = "GOLD") -> None:
    m = T.monthly(d)[[one, two]].dropna()
    a, b = np.linspace(0, 40, 121), np.linspace(0, 25, 101)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained")
    title(fig, f"Карта роста капитала для пары {one} и {two}: прирост за месяц, %")
    early = m.index.year < 2024
    for ax, use, label in zip(axes, (early, ~early), (EARLY, LATE), strict=True):
        x, y = (m.loc[use, n].to_numpy() / 100 for n in (one, two))
        h = 1 + a[:, None, None] * x + b[None, :, None] * y
        with np.errstate(all="ignore"):
            z = (
                np.where(h.min(-1) > 0, np.exp(np.log(np.maximum(h, 1e-12)).mean(-1)) - 1, np.nan)
                * 100
            )
        ax.set_facecolor("#4a4a4a")
        image = ax.imshow(
            z.T, origin="lower", cmap=HEAT, vmin=-12, vmax=12, aspect="auto", extent=(0, 40, 0, 25)
        )
        i, j = np.unravel_index(np.nanargmax(z), z.shape)
        ax.plot(a[i], b[j], "o", mfc="white", mec=INK, ms=9)
        ax.annotate(
            f"вершина: {ru(a[i], 0)}× и {ru(b[j], 0)}×",
            (a[i], b[j]),
            (9, 7),
            textcoords="offset points",
            fontsize=9,
            color="white",
        )
        ax.set(title=label, xlabel=f"плечо {one}", ylabel=f"плечо {two}")
        ax.grid(visible=False)
    fig.colorbar(image, ax=axes, label="прирост за месяц, %", shrink=0.9, pad=0.01)


def fig_links(d: pd.DataFrame) -> None:
    m = T.monthly(d)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    title(fig, "Корреляция месячных результатов инструментов")
    early = m.index.year < 2024
    for ax, use, label in zip(axes, (early, ~early), (EARLY, LATE), strict=True):
        table = m[use].dropna(axis=1, thresh=24).corr()
        names = list(table)
        z = table.to_numpy(copy=True)
        np.fill_diagonal(z, np.nan)
        ax.set_facecolor("white")
        ax.imshow(z, cmap=HEAT, vmin=-0.6, vmax=0.6, aspect="auto")
        for (i, j), v in np.ndenumerate(z):
            if np.isfinite(v):
                ax.text(j, i, ru(v), ha="center", va="center", fontsize=8.5)
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(names)), names)
        ax.grid(visible=False)
        ax.set_title(label)


PORTFOLIO = ["BR", "GOLD", "Si", "MXI"]


def portfolio(d: pd.DataFrame, shares: tuple[float, ...] = (1, 0.5, 0.25, 0.1)) -> pd.DataFrame:
    m = T.monthly(d)[PORTFOLIO].dropna()
    early = m.index.year < 2024
    w = T.joint(m[early], PORTFOLIO)
    rows = []
    for s in shares:
        row: list[Any] = [f"{ru(s * 100, 0)}%", *(w * s)]
        for use in (early, ~early):
            h = np.maximum(1 + (m[use].to_numpy() / 100) @ (w * s), 0)
            row += [h.prod() ** (12 / len(h)) * 100 - 100, T.fall(h) * 100]
        rows.append(row)
    cols = ["доля от оптимума", *(f"плечо {n}" for n in PORTFOLIO)]
    for p in (EARLY, LATE):
        cols += [f"% в год, {p}", f"просадка, {p}, %"]
    return pd.DataFrame(rows, columns=cols)


def fig_portfolio(d: pd.DataFrame) -> None:
    m = T.monthly(d)[PORTFOLIO].dropna()
    w = T.joint(m[m.index.year < 2024], PORTFOLIO)
    fig, ax = plt.subplots(figsize=(13, 4.4), layout="constrained")
    title(fig, "Портфель BR + GOLD + Si + MXI при разной доле от оптимума, капитал в начале = 1")
    for s, color in ((1, "#9d1f1f"), (0.5, ORANGE), (0.25, "#d9a400"), (0.1, BLUE)):
        h = np.maximum(1 + (m.to_numpy() / 100) @ (w * s), 1e-9)
        ax.plot(
            m.index.to_timestamp(),
            h.cumprod(),
            color=color,
            lw=1.9,
            label=f"{ru(s * 100, 0)}% от оптимума",
        )
    ax.axvspan(pd.Timestamp("2024-01-01"), m.index[-1].to_timestamp(), color="#f1f1f1", zorder=0)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(lambda v, _: ru(v, 0 if v >= 1 else 1))
    ax.set_ylabel("капитал, раз")
    ax.legend(frameon=False)


def streaks(d: pd.DataFrame) -> pd.DataFrame:
    """Самая длинная серия убытков и самая глубокая просадка каждого инструмента."""
    rows = []
    for name in ALL:
        x = d[d.asset == name].reset_index(drop=True)
        lost = (x.r <= 0).to_numpy()
        n, now, end = T.longest(lost), 0, 0
        for i, v in enumerate(lost):
            now = now + 1 if v else 0
            if now == n:
                end = i
                break
        part = x.iloc[end - n + 1 : end + 1]
        total = np.append(0, x.r.cumsum())
        gap = np.maximum.accumulate(total) - total
        low = int(gap.argmax())
        top = int(total[: low + 1].argmax())
        when = f"{part.entry.iloc[0]:%d.%m.%Y} – {part.exit.iloc[-1]:%d.%m.%Y}"
        span = f"{x.entry.iloc[top]:%d.%m.%Y} – {x.exit.iloc[low - 1]:%d.%m.%Y}"
        rows.append((name, n, when, part.r.sum(), gap.max(), span))
    cols = [
        "инструмент",
        "убытков подряд",
        "когда",
        "потеряно, R",
        "худшая просадка, R",
        "период просадки",
    ]
    return pd.DataFrame(rows, columns=cols)


def extremes(d: pd.DataFrame, n: int = 6) -> pd.DataFrame:
    x = d.sort_values("r")
    x = pd.concat([x.tail(n).iloc[::-1], x.head(n)])
    out = pd.DataFrame({"инструмент": x.asset, "сторона": x.side.map({1: "Long", -1: "Short"})})
    out["вход"], out["выход"] = (x[c].dt.strftime("%d.%m.%Y %H:%M") for c in ("entry", "exit"))
    out["цена входа"], out["цена выхода"] = (
        x[c].map("{:g}".format) for c in ("price_in", "price_out")
    )
    out["% цены"], out["R"] = x.pct, x.r
    return out


# --- Теория


def fig_how(d: pd.DataFrame, name: str = "Si", number: int = 68) -> None:
    """Одна обычная сделка: точки SAR, средняя, стоп, вход и выход. Цены контракта."""
    a = asset("H4", name)
    t = d[d.asset == name].iloc[number - 1]
    first, last = a.b.index.get_loc(t.entry), a.b.index.get_loc(t.exit)
    low, high = first - 30, last + 14
    factor = (a.b.s_open / a.b.open).iloc[first]
    dots, _, side = _psar(a.h, a.l, T.RULE[1], T.RULE[1], T.RULE[2])[:3]
    average = talib.SMA(a.c, 200) / factor
    x = np.arange(low, high)
    fig, ax = plt.subplots(figsize=(14, 5), layout="constrained")
    title(fig, f"Обычная прибыльная сделка: {name} №{number}, {t.r:+.2f} R".replace(".", ","))
    ax.vlines(x, a.l[x] / factor, a.h[x] / factor, color="#9a9a9a", lw=1)
    up = a.c[x] >= a.o[x]
    for use, color in ((up, "#c9d6e2"), (~up, "#6f7d8b")):
        k = x[use]
        ax.vlines(k, a.o[k] / factor, a.c[k] / factor, color=color, lw=4.5)
    ax.plot(x, dots[x] / factor, ".", color=ORANGE, ms=5, label="точки SAR")
    ax.plot(x, average[x], color=INK, lw=1.4, label="SMA(200): граница тренда")
    far = a.l if t.side < 0 else a.h
    nearer = min if t.side < 0 else max
    extreme = far[first - 1]
    level = extreme - t.side * 3 * a.atr[first - 1]
    stop = [level / factor]
    for k in range(first, last):
        extreme = nearer(extreme, far[k])
        level = nearer(level, extreme - t.side * 3 * a.atr[k])
        stop.append(level / factor)
    ax.step(np.arange(first, last + 1), stop, where="post", color=BLUE, lw=1.8, label="стоп 3 ATR")
    ax.plot(first, t.price_in, "v" if t.side < 0 else "^", color=BLUE, ms=13, zorder=5)
    ax.plot(last, t.price_out, "X", color=BLUE, ms=12, zorder=5)
    word = "Short" if t.side < 0 else "Long"
    ax.annotate(
        f"вход {word}\n{t.price_in:.0f}",
        (first, t.price_in),
        (-84, -22),
        textcoords="offset points",
    )
    ax.annotate(
        f"выход\n{t.price_out:.0f}", (last, t.price_out), (14, -6), textcoords="offset points"
    )
    at = x[::10]
    ax.set_xticks(at, [f"{a.b.index[k]:%d.%m.%y}" for k in at])
    ax.legend(frameon=False, loc="upper right")


def fig_series() -> None:
    """Три придуманных ряда из 40 сделок с одинаковым числом прибылей и убытков."""
    swap = np.tile([1, -1], 20)
    line = np.repeat([1, -1, 1, -1, 1, -1], [8, 6, 5, 9, 7, 5])
    mixed = np.random.default_rng(4).permutation(swap)
    fig, axes = plt.subplots(3, 1, figsize=(14, 3.6), layout="constrained")
    title(fig, "Что ищет серийный тест: три учебных ряда, в каждом 20 прибылей и 20 убытков")
    for ax, x, text in zip(
        axes, (swap, mixed, line), ("чередуются", "случайный порядок", "идут сериями"), strict=True
    ):
        ax.bar(range(40), x, color=[BLUE if v > 0 else ORANGE for v in x], width=0.8)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_title(f"{text}: Z = {ru(T.vince_z(x.astype(float)))}")
        ax.grid(visible=False)


def fig_coin() -> None:
    """Пример Винса: монета, выигрыш 2, проигрыш 1. Точная формула."""
    f = np.linspace(0, 0.75, 300)
    g = (np.sqrt((1 + 2 * f) * (1 - f)) - 1) * 100
    fig, ax = plt.subplots(figsize=(11, 4.4), layout="constrained")
    title(fig, "Монета: орёл — плюс 2 ₽ на рубль ставки, решка — минус 1 ₽")
    ax.axvspan(0, 0.25, color=BLUE, alpha=0.08)
    ax.axvspan(0.25, 0.5, color="#d9a400", alpha=0.13)
    ax.axvspan(0.5, 0.75, color=ORANGE, alpha=0.15)
    ax.plot(f, g, color=INK, lw=2.2)
    top = (np.sqrt(1.5 * 0.75) - 1) * 100
    ax.plot(0.25, top, "o", color=BLUE, ms=9)
    ax.annotate(
        "оптимальное f = 0,25", (0.25, top), (0, 9), textcoords="offset points", ha="center"
    )
    ax.axhline(0, color=INK, lw=0.8)
    for at, text in (
        (0.125, "ставка меньше —\nспокойнее"),
        (0.375, "риск больше,\nа рост меньше"),
        (0.585, "игра выгодная,\nа капитал тает"),
    ):
        ax.text(at, -15, text, ha="center", color=SOFT)
    ax.set(
        ylim=(-22, 9.5),
        xlim=(0, 0.75),
        xlabel="f — доля капитала в каждой ставке",
        ylabel="рост за бросок, %",
    )
    ax.set_xticks([0, 0.25, 0.5, 0.75], ["0", "0,25", "0,5", "0,75"])


# --- Размер позиции


def sizing(d: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """Риск на сделку подобран на 2015–2023 под просадку 20%, проверен на 2024–2026."""
    rows = []
    for label, names in [(n, [n]) for n in FULL] + [("все пять", FULL)]:
        early, late = T.split(T.together(m, names))
        risk = T.allowed(early)
        x = d[d.asset.isin(names) & (d.year < 2024)]
        a, b = T.outcome(early, risk), T.outcome(late, risk)
        lot = (risk * 100 / x.risk_pct).groupby(x.asset).mean()
        rows.append((label, risk * 100, lot.sum() * 100, a[1], a[2], b[1], b[2], b[0]))
    cols = ["инструмент", "риск на сделку, %", "позиция, % капитала", f"% в год, {EARLY}"]
    cols += [
        f"просадка, {EARLY}, %",
        f"% в год, {LATE}",
        f"просадка, {LATE}, %",
        f"капитал за {LATE}, раз",
    ]
    return pd.DataFrame(rows, columns=cols)


def levels(m: pd.DataFrame) -> pd.DataFrame:
    """Разная допустимая просадка для портфеля из пяти инструментов."""
    early, late = T.split(T.together(m, FULL))
    rows = []
    for limit in (0.1, 0.15, 0.2, 0.3):
        risk = T.allowed(early, limit)
        a, b = T.outcome(early, risk), T.outcome(late, risk)
        rows.append((f"{limit:.0%}", risk * 100, a[1], a[2], b[1], b[2]))
    cols = [
        "допустимая просадка",
        "риск на сделку, %",
        f"% в год, {EARLY}",
        f"просадка, {EARLY}, %",
    ]
    return pd.DataFrame(rows, columns=[*cols, f"% в год, {LATE}", f"просадка, {LATE}, %"])


def others(m: pd.DataFrame, risk: float = 0.02) -> pd.DataFrame:
    rows = [(n, *T.outcome(T.split(m[n])[1], risk)) for n in ("UCNY", "TTF", "COFFEE")]
    return pd.DataFrame(rows, columns=["инструмент", "капитал, раз", "% в год", "просадка, %"])


def fig_sizing(m: pd.DataFrame) -> None:
    s = T.together(m, FULL)
    risk = T.allowed(T.split(s)[0])
    fig, axes = plt.subplots(
        2, 1, figsize=(14, 6.2), height_ratios=[2, 1], sharex=True, layout="constrained"
    )
    title(
        fig,
        f"Пять инструментов вместе, риск {ru(risk * 100, 1 if risk > 0.01 else 2)}% капитала на сделку",
    )
    for k, color, label in ((1, BLUE, "риск под просадку 20%"), (0.5, GRAY, "вдвое меньше")):
        w = (1 + risk * k * s).cumprod()
        axes[0].plot(w.index, w, color=color, lw=1.9, label=label)
        axes[1].plot(w.index, (w / w.cummax().clip(lower=1) - 1) * 100, color=color, lw=1.2)
    axes[0].set_yscale("log")
    axes[0].set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    axes[0].yaxis.set_minor_formatter(lambda *_: "")
    axes[0].set_ylabel("капитал, раз")
    axes[0].legend(frameon=False)
    axes[1].axhline(-20, color=ORANGE, lw=1.2, ls="--")
    axes[1].set_ylabel("просадка, %")
    for ax in axes:
        ax.axvspan(pd.Timestamp("2024-01-01"), s.index[-1], color="#f1f1f1", zorder=0)


def by_year(m: pd.DataFrame) -> Any:
    """Результат года в процентах капитала при риске портфеля."""
    risk = T.allowed(T.split(T.together(m, FULL))[0])
    t = pd.DataFrame({n: m[n] for n in FULL} | {"все пять": T.together(m, FULL)})
    out = t.groupby(t.index.year).apply(lambda q: ((1 + risk * q).prod(min_count=1) - 1) * 100)
    out.index.name = None
    return out.T.style.format(lambda v: "—" if np.isnan(v) else ru(v, 1))


# --- SMA(200) против SAR


def fig_average(d: pd.DataFrame, name: str = "Si", number: int = 0, before: int = 70) -> None:
    """Сделка SMA(200) и ложные входы перед ней, непрерывный ряд цен."""
    a = asset("H4", name)
    x = d[d.asset == name]
    t = x.iloc[number - 1]
    begin = a.b.index.get_loc(t.entry) - before
    end = a.b.index.get_loc(t.exit) + 6
    at = np.arange(begin, end)
    fig, ax = plt.subplots(figsize=(14, 4.8), layout="constrained")
    title(fig, f"SMA(200) на {name}: ложные входы у средней и один длинный ход, №{number}")
    ax.vlines(at, a.l[at], a.h[at], color="#a5a5a5", lw=1)
    ax.plot(at, a.c[at], color="#6f7d8b", lw=1, label="цена, непрерывный ряд")
    ax.plot(at, talib.SMA(a.c, 200)[at], color=INK, lw=1.8, label="SMA(200)")
    for q in x.itertuples():
        i, j = a.b.index.get_loc(q.entry), a.b.index.get_loc(q.exit)
        if i < begin or j >= end:
            continue
        color = BLUE if q.r > 0 else ORANGE
        ax.plot([i, j], [a.o[i], a.o[j]], color=color, lw=1.6)
        ax.plot(i, a.o[i], "^" if q.side > 0 else "v", color=color, ms=9)
        if q.Index == t.name:
            text = f"{q.r:+.2f} R".replace(".", ",")
            ax.annotate(
                text, ((i + j) / 2, (a.o[i] + a.o[j]) / 2), (12, -14), textcoords="offset points"
            )
    ax.set_xticks(at[::20], [f"{a.b.index[k]:%d.%m.%y}" for k in at[::20]])
    ax.legend(frameon=False)


def versus(pairs: dict[str, tuple[pd.DataFrame, pd.DataFrame]]) -> pd.DataFrame:
    """Два правила рядом: пять инструментов, сделки в R и портфель с риском под просадку 20%."""
    out = {}
    for label, (d, m) in pairs.items():
        early, late = T.split(T.together(m, FULL))
        risk = T.allowed(early)
        for period, x, s in (
            (EARLY, d[d.year < 2024], early),
            (LATE, d[d.year >= 2024], late),
        ):
            r = x[x.asset.isin(FULL)].r
            top = np.sort(r)[::-1]
            _, year, drop = T.outcome(s, risk)
            out[f"{label}, {period}"] = {
                "сделок": len(r),
                "прибыльных, %": (r > 0).mean() * 100,
                "прибыль / убыток": r[r > 0].mean() / -r[r <= 0].mean(),
                "ожидание, R": r.mean(),
                "фактор прибыли": r[r > 0].sum() / -r[r <= 0].sum(),
                "баров в сделке, в среднем": x[x.asset.isin(FULL)].bars.mean(),
                "итог, R": r.sum(),
                "итог без 5% лучших сделок, R": top[round(len(r) * 0.05) :].sum(),
                "Шарп портфеля": s.mean() / s.std() * np.sqrt(252),
                "риск на сделку под просадку 20%, %": risk * 100,
                "% в год": year,
                "просадка, %": drop,
            }
    return pd.DataFrame(out)


def gap(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Разница Шарпа двух портфелей и её 95% интервал, блоки по 20 дней."""
    rows = []
    parts = zip(
        (EARLY, LATE), T.split(T.together(a, FULL)), T.split(T.together(b, FULL)), strict=True
    )
    for period, x, y in parts:
        sharpe = lambda v: v.mean(-1) / v.std(-1) * np.sqrt(252)  # noqa: E731
        u, w = x.to_numpy(), y.to_numpy()
        at = T.blocks(len(u))
        many = sharpe(u[at]) - sharpe(w[at])
        low, high = np.percentile(many, [2.5, 97.5])
        rows.append((period, sharpe(u) - sharpe(w), low, high, np.corrcoef(u, w)[0, 1]))
    cols = ["период", "разница Шарпа", "нижняя граница", "верхняя граница", "корреляция правил"]
    return pd.DataFrame(rows, columns=cols)


def parts(f: pd.DataFrame) -> pd.DataFrame:
    """Сколько SMA(200) зарабатывает за 100 баров вместе с SAR и без него."""
    rows = []
    for period, x in ((EARLY, f[f.year < 2024]), (LATE, f[f.year >= 2024])):
        v = x.groupby("day")[["both", "both_bars", "alone", "alone_bars"]].sum().to_numpy(float)
        many = v[T.blocks(len(v))].sum(1)
        rate = lambda z, k: z[..., k] / z[..., k + 1] * 100  # noqa: E731
        total = v.sum(0)
        low, high = np.percentile(rate(many, 0) - rate(many, 2), [2.5, 97.5])
        share = total[1] / (total[1] + total[3]) * 100
        rows.append((period, share, total[0], total[2], rate(total, 0), rate(total, 2), low, high))
    cols = ["период", "время с SAR, %", "заработано с SAR", "заработано без SAR"]
    cols += ["за 100 баров с SAR", "за 100 баров без SAR", "разница: от", "разница: до"]
    return pd.DataFrame(rows, columns=cols)


def fig_versus(a: pd.DataFrame, b: pd.DataFrame, f: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), width_ratios=[2, 1], layout="constrained")
    title(fig, "SAR по тренду и SMA(200): пять инструментов, риск подобран под просадку 20%")
    for m, color, label in ((a, BLUE, "SAR по тренду"), (b, GRAY, "SMA(200) без SAR")):
        s = T.together(m, FULL)
        risk = T.allowed(T.split(s)[0])
        text = f"{label}, риск {ru(risk * 100, 2)}%"
        axes[0].plot(s.index, (1 + risk * s).cumprod(), color=color, lw=1.9, label=text)
    axes[0].axvspan(pd.Timestamp("2024-01-01"), s.index[-1], color="#f1f1f1", zorder=0)
    axes[0].set_yscale("log")
    axes[0].set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    axes[0].yaxis.set_minor_formatter(lambda *_: "")
    axes[0].set_ylabel("капитал, раз")
    axes[0].legend(frameon=False)
    t = parts(f)
    for k, (c, color, label) in enumerate(
        (
            ("за 100 баров с SAR", BLUE, "SAR тоже в рынке"),
            ("за 100 баров без SAR", GRAY, "SAR вне рынка"),
        )
    ):
        bars = axes[1].bar(np.arange(2) + (k - 0.5) * 0.38, t[c], 0.36, color=color, label=label)
        axes[1].bar_label(bars, [ru(v) for v in t[c]], padding=2)
    axes[1].set_xticks(range(2), t["период"])
    axes[1].set_title("SMA(200): прибыль за 100 баров")
    axes[1].set_ylabel("обычных дневных ходов, до издержек")
    axes[1].grid(axis="x", visible=False)
    axes[1].margins(y=0.25)
    axes[1].legend(frameon=False, loc="upper right", fontsize=9)


def far(d: pd.DataFrame) -> pd.DataFrame:
    """Сделки 2015–2023 по четвертям расстояния до средней в момент сигнала."""
    key = "расстояние до SMA(200), ATR"
    x = d[(d.year < 2024) & d.asset.isin(FULL)]
    zone = x.groupby("asset")[key].transform(lambda v: pd.qcut(v, 4, labels=False))
    g = x.groupby(zone)
    names = ["у самой средней", "близко", "дальше", "далеко"]
    return pd.DataFrame(
        {
            "вход": names,
            "сделок": g.size().to_numpy(),
            "расстояние, ATR": g[key].mean().to_numpy(),
            "прибыльных, %": g.r.apply(lambda v: (v > 0).mean() * 100).to_numpy(),
            "средний убыток, R": g.r.apply(lambda v: v[v <= 0].mean()).to_numpy(),
            "средняя прибыль, R": g.r.apply(lambda v: v[v > 0].mean()).to_numpy(),
            "ожидание, R": g.r.mean().to_numpy(),
        }
    )


# --- Перебор периода SMA, стопа и тейка


def fig_grid(r: dict[str, Any]) -> None:
    """Карты Шарпа 2015–2023 и сравнение лучшего варианта со случайным рынком."""
    score = M.sharpe(r["daily"].to_numpy())
    near = M.plateau(score)
    cube, best = score.reshape(M.SHAPE), M.GRID[near.argmax()]
    i, j, k = (list(v).index(b) for v, b in zip((M.PERIODS, M.STOPS, M.GOALS), best, strict=True))
    levels = [
        ["нет" if v == 0 else f"{v:g}".replace(".", ",") for v in w] for w in (M.STOPS, M.GOALS)
    ]
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5.4), width_ratios=[1.15, 1.05, 1], layout="constrained"
    )
    title(fig, "SMA на H4: Шарп пяти инструментов, 2015–2023, 1 080 вариантов")
    maps = ((cube[:, j], levels[1], k, "Тейк-профит, ATR (без стопа)"),)
    maps += ((cube[:, :, k], levels[0], j, "Стоп, ATR (тейк-профит 15 ATR)"),)
    for ax, (z, names, at, label) in zip(axes, maps, strict=False):
        ax.imshow(z, cmap="RdBu", vmin=-1.8, vmax=1.8, aspect="auto")
        for (p, q), v in np.ndenumerate(z):
            color = "white" if abs(v) > 1.1 else INK
            ax.text(q, p, ru(v, 2), ha="center", va="center", fontsize=8.5, color=color)
        ax.add_patch(plt.Rectangle((at - 0.5, i - 0.5), 1, 1, fill=False, ec=ORANGE, lw=2.5))
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(M.PERIODS)), M.PERIODS)
        ax.set_xlabel(label)
        ax.set_ylabel("период SMA")
        ax.grid(visible=False)
    ax = axes[2]
    ax.hist(r["luck"][:, 1], 25, color=GRAY)
    marks = ((near.max(), ORANGE, "лучшая область"), (near[M.BASE], BLUE, "SMA(200) без уровней"))
    for v, color, label in marks:
        ax.axvline(v, color=color, lw=2.2, label=f"{label}: {ru(v, 2)}")
    ax.set_title("Лучшая область на 200 случайных рынках")
    ax.set_xlabel("средний Шарп настройки и её соседей")
    ax.set_ylabel("рынков")
    ax.margins(y=0.25)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
