"""Графики отчёта о правиле «SAR по тренду» на H4. Данные — data/psar_h4, см. h4_trades.py."""

from typing import Any

import h4_trades as T
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from h4_trades import ALL
from psar_charts import BLUE, GRAY, HEAT, INK, ORANGE, SOFT, ru, title
from scipy import stats

EARLY, LATE = "2015–2023", "2024–2026"
FULL = ["BR", "NG", "GOLD", "Si", "MXI"]
WHOLE = {
    "сделок",
    "прибылей подряд, максимум",
    "убытков подряд, максимум",
    "серий",
    "убытков подряд",
}
SMALL = {"AHPR", "SD HPR", "среднее геометрическое G", "EGM = √(AHPR² − SD²)"}


def load() -> pd.DataFrame:
    d: pd.DataFrame = pd.read_pickle(T.OUT / "trades.pkl")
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
    title(fig, "Итог года по инструментам, R (1 R — риск до стопа)")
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
            ru(v),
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


def risk_table(d: pd.DataFrame) -> pd.DataFrame:
    """Сколько процентов капитала терять на стопе: по оптимальному f и с ограничением просадки."""
    rows = []
    for name in FULL:
        a, b = (pick(d, name, late) for late in (False, True))
        t = T.vince(a, "r")
        worst = -a.r.min()
        best, safe = t["оптимальное f"] / worst, t["f при риске просадки 20% не выше 10%"] / worst
        row: list[Any] = [name, best * 100, safe * 100]
        for risk in (best, safe):
            h = np.maximum(1 + risk * b.r.to_numpy(), 0)
            row += [h.prod(), T.fall(h) * 100]
        rows.append(row)
    cols = ["инструмент", "оптимальный риск на сделку, %", "осторожный риск на сделку, %"]
    cols += ["капитал в 2024–2026 при оптимальном, раз", "просадка, %"]
    return pd.DataFrame(
        rows, columns=[*cols, "капитал при осторожном, раз", "просадка при осторожном, %"]
    )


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
