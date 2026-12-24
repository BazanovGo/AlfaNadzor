"""Графики и таблицы полного отчёта PSAR. Данные — data/psar_study/full, см. psar_grid.py."""

import os
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from psar_charts import BLUE, GRAY, HEAT, INK, ORANGE, SOFT, ru, title, years
from psar_charts import finish as save
from psar_extra import CONTROLS, ENTRIES, WAYS, spread
from psar_grid import FRAMES, HORIZONS, MAXIMA, MECHS, PAIRS, STEPS, plateau, square
from psar_research import HERE
from scipy import stats

FULL = Path(os.environ.get("PSAR_STUDY", HERE.parent / "data/psar_study")) / "full"
GREEN = "#00b894"
TF = list(FRAMES)
EARLY, LATE = "2015–2023", "2024–2026"
IN_README = {"12_value", "14_maps_h1", "18_null", "19_candidates", "24_exits_h4", "26_variants"}


def finish(fig: plt.Figure, name: str) -> None:
    """В папку charts попадают только графики для README, остальные живут в ноутбуке."""
    if name.removesuffix(".png") in IN_README:
        save(fig, name)


def table(d: pd.DataFrame, digits: int = 2, index: bool = False, **special: int) -> Any:
    """Таблица с русской запятой. special — свои знаки после запятой для столбцов по номеру: c3=0."""
    view = d.style if index else d.style.hide(axis="index")

    def text(k: int) -> Any:
        def one(v: Any) -> str:
            if isinstance(v, (float, np.floating)):
                return "—" if np.isnan(v) else ru(v, k)
            return str(v)

        return one

    formats: dict[Any, Any] = {c: text(digits) for c in d.columns}
    formats |= {d.columns[int(c[1:])]: text(k) for c, k in special.items()}
    return view.format(formats)


def rd(name: str) -> Any:
    path = FULL / f"{name}.npy"
    return np.load(path) if path.exists() else pd.read_pickle(FULL / f"{name}.pkl")


def all_tf(name: str, frames: list[str]) -> pd.DataFrame:
    return pd.concat([rd(f"{name}_{f}") for f in frames], ignore_index=True)


def cubes(frame: str) -> tuple[np.ndarray, np.ndarray]:
    a, b = (square(x) for x in spread(rd(f"grid_{frame}")["daily"]))
    return a, b


def signed(v: float, digits: int = 1) -> str:
    return ("+" if v >= 0 else "") + ru(v, digits)


def ticks(ax: Any, x: bool = True, y: bool = True) -> None:
    mx, my = [0.02, 0.1, 0.2, 0.4, 0.6], [0.002, 0.01, 0.02, 0.05, 0.1]
    at = [int(np.searchsorted(MAXIMA, v)) for v in mx]
    ax.set_xticks(at, [ru(v, 2).rstrip("0") for v in mx] if x else [], fontsize=7.5)
    at = [int(np.searchsorted(STEPS, v)) for v in my]
    ax.set_yticks(at, [ru(v, 3).rstrip("0") for v in my] if y else [], fontsize=7.5)
    ax.grid(visible=False)


def circle(ax: Any, step: float = 0.02, maximum: float = 0.2) -> None:
    at = np.searchsorted(MAXIMA, maximum), np.searchsorted(STEPS, step)
    ax.plot(*at, "o", mfc="none", mec=INK, ms=8, mew=1.6)


def show(ax: Any, z: np.ndarray, limit: float) -> Any:
    ax.set_facecolor("white")
    return ax.imshow(z, cmap=HEAT, vmin=-limit, vmax=limit, origin="lower", aspect="auto")


def fig_value() -> None:
    frames = ["M5", "H1", "H4", "D1"]
    d = all_tf("value", frames)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), layout="constrained")
    title(fig, "Что происходит при каждом расстоянии до точки SAR: отклонение хода от обычного")
    for i, h in enumerate((5, 20)):
        for j, tf in enumerate(frames):
            ax = axes[i, j]
            q = d[(d.tf == tf) & (d.h == h)]
            for mirror, period, color, label in (
                (1, "IS", GRAY, "случайный рынок"),
                (0, "IS", BLUE, EARLY),
                (0, "после", ORANGE, LATE),
            ):
                x = (
                    q[(q.mirror == mirror) & (q.period == period)]
                    .groupby("gap")[["total", "n"]]
                    .sum()
                )
                x = x[x.n >= 100]
                ax.plot(x.index, x.total / x.n, color=color, lw=1.8, label=label)
            ax.axhline(0, color=INK, lw=0.7)
            ax.axvline(0, color=SOFT, lw=0.7, ls=":")
            ax.set_title(f"{tf}, через {h} баров")
            if i:
                ax.set_xlabel("цена минус SAR, в ATR")
        axes[i, 0].set_ylabel("ход, ATR·√h")
    axes[0, 0].legend(frameon=False, fontsize=8)
    finish(fig, "12_value.png")


def cross_stats(frame: str) -> dict[str, np.ndarray]:
    x = rd(f"cross_{frame}")
    total = x.sum(1)
    with np.errstate(all="ignore"):
        t = total[..., 0] / np.sqrt(total[..., 1])
        mean = total[..., 0] / total[..., 2]
        bp = total[..., 3] / total[..., 2]
    return {"t": t, "n": total[..., 2], "mean": mean, "bp": bp, "sign": np.sign(x[..., 0])}


def cross_table() -> pd.DataFrame:
    rows = []
    for frame in TF:
        c = cross_stats(frame)
        for d, side in enumerate(("вверх", "вниз")):
            row: list[Any] = [frame, side]
            for world in (0, 1):
                t, n = c["t"][world, :, 0, d], c["n"][world, :, 0, d]
                ok = (n >= 100) & np.isfinite(t)
                p = np.where(ok, 2 * stats.norm.sf(np.abs(t)), 1)
                q = np.sort(p[ok])
                m = len(q)
                line = 0.05 * np.arange(1, m + 1) / m / (np.log(m) + 0.5772)
                passed = np.flatnonzero(q <= line)
                limit = q[passed[-1]] if len(passed) else -1.0
                agree = np.sign(t) * c["sign"][world, :, :, 0, d].sum(0) >= 4
                late = [np.sign(c["mean"][world, :, k, d]) == np.sign(t) for k in (1, 2)]
                repeated = agree & late[0] & late[1]
                if world == 0:
                    row.append(m)
                row += [
                    int((ok & (np.abs(t) > 2)).sum()),
                    int((ok & (p <= limit) & repeated).sum()),
                ]
            rows.append(row)
    cols = ["tf", "точки перешли", "проверок", "|t| > 2 на рынке", "подтверждено"]
    return pd.DataFrame(rows, columns=[*cols, "|t| > 2 на случайном", "подтверждено на случайном"])


def fig_cross() -> None:
    fig, axes = plt.subplots(2, 5, figsize=(14, 6), layout="constrained")
    title(fig, "Смена точек при каждой настройке: t хода цены через 10 баров, 2015–2023")
    j = list(HORIZONS).index(10)
    for k, frame in enumerate(TF):
        c = cross_stats(frame)
        for d in (0, 1):
            z = square(np.repeat(c["t"][0, :, 0, d, j], 8))[:, :, 0]
            ax = axes[d, k]
            image = show(ax, z, 4)
            ticks(ax, x=d == 1, y=k == 0)
            circle(ax)
            ax.set_title(f"{frame}, {'вверх' if d == 0 else 'вниз'}")
            if d:
                ax.set_xlabel("максимум")
        axes[0, 0].set_ylabel("шаг")
        axes[1, 0].set_ylabel("шаг")
    fig.colorbar(image, ax=axes, label="t (синее — потом росла)", shrink=0.85, pad=0.01)
    finish(fig, "13_flips.png")


def cross_money(step: float = 0.02, maximum: float = 0.2) -> pd.DataFrame:
    i = int(np.flatnonzero((PAIRS == (step, maximum)).all(1))[0])
    rows = []
    for frame in TF:
        c = cross_stats(frame)
        for d, side in enumerate(("вверх", "вниз")):
            way = 1 if d == 0 else -1
            for h in (5, 20):
                j = list(HORIZONS).index(h)
                bp = c["bp"][0, i, :, d, j] * way
                rows.append(
                    (frame, side, h, int(c["n"][0, i, 0, d, j]), *bp, way * c["t"][0, i, 0, d, j])
                )
    cols = ["tf", "точки перешли", "баров", "случаев", EARLY, "2024", "2025–2026", f"t {EARLY}"]
    return pd.DataFrame(rows, columns=cols)


def fig_maps(frame: str) -> None:
    a, b = cubes(frame)
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.9), layout="constrained")
    title(fig, f"{frame}. Шарп портфеля для всех шагов и максимумов (кружок — 0,02 / 0,2)")
    for i, (cube, label) in enumerate(((a, EARLY), (b, LATE))):
        for k, name in enumerate(MECHS):
            ax = axes[i, k]
            image = show(ax, cube[:, :, k], 1.5)
            ticks(ax, x=i == 1, y=k == 0)
            circle(ax)
            if i == 0:
                ax.set_title(name.replace(", ", ",\n").replace(" SMA", "\nSMA"), fontsize=9.5)
            else:
                ax.set_xlabel("максимум", fontsize=9)
        axes[i, 0].set_ylabel(f"{label}\nшаг", fontsize=9)
    fig.colorbar(image, ax=axes, label="Шарп после издержек", shrink=0.9, pad=0.01)
    finish(fig, f"14_maps_{frame.lower()}.png")


def fig_period() -> None:
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.5), layout="constrained")
    title(fig, "Какой шаг лучше: следование SAR, медиана и квартили по всем максимумам")
    for ax, frame in zip(axes, TF, strict=True):
        for cube, color, label in zip(cubes(frame), (BLUE, ORANGE), (EARLY, LATE), strict=True):
            z = np.maximum(cube[:, :, 0], -5)
            low, middle, high = np.nanpercentile(z, [25, 50, 75], axis=1)
            ax.plot(STEPS, middle, color=color, lw=1.8, label=label)
            ax.fill_between(STEPS, low, high, color=color, alpha=0.18, lw=0)
        ax.axhline(0, color=INK, lw=0.7)
        ax.axvline(0.02, color=SOFT, lw=0.9, ls=":")
        ax.set(xscale="log", title=frame, xlabel="шаг SAR")
        ax.set_xticks([0.002, 0.005, 0.02, 0.1], ["0,002", "0,005", "0,02", "0,1"])
        ax.minorticks_off()
    axes[0].set_ylabel("Шарп, ниже −5 обрезано")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    finish(fig, "15_step.png")


def fig_speedup(frame: str = "H4") -> None:
    """Те же данные в других осях: шаг и во сколько раз SAR может ускориться."""
    ratio = PAIRS[:, 1] / PAIRS[:, 0]
    edges = np.array([0.99, 1.5, 3, 6, 12, 25, 60, 400])
    names = ["нет", "до 3×", "до 6×", "до 12×", "до 25×", "до 60×", "больше"]
    lots = [(0.002, 0.006), (0.008, 0.014), (0.016, 0.03), (0.035, 0.06), (0.065, 0.1)]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.7), layout="constrained")
    title(fig, "Нужно ли SAR ускорение: средний Шарп следования при разном разгоне")
    grid = [(f, p) for f in ("H1", frame) for p in (0, 1)]
    for ax, (tf, p) in zip(axes, grid, strict=True):
        s = spread(rd(f"grid_{tf}")["daily"])[p][::8]
        z = np.full((len(lots), len(names)), np.nan)
        for i, (low, high) in enumerate(lots):
            for j in range(len(names)):
                use = (PAIRS[:, 0] >= low - 1e-9) & (PAIRS[:, 0] <= high + 1e-9)
                use &= (ratio > edges[j]) & (ratio <= edges[j + 1])
                if use.any():
                    z[i, j] = s[use].mean()
        image = show(ax, z, 1.5)
        for (i, j), v in np.ndenumerate(z):
            if np.isfinite(v):
                ax.text(j, i, ru(v, 1), ha="center", va="center", fontsize=8, color=shade(v, 1.5))
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
        labels = [f"{ru(a, 3)}–{ru(b, 3)}" for a, b in lots]
        ax.set_yticks(range(len(lots)), labels if ax is axes[0] else [], fontsize=8)
        ax.grid(visible=False)
        ax.set_title(f"{tf}, {(EARLY, LATE)[p]}")
        ax.set_xlabel("разгон: максимум / шаг")
    axes[0].set_ylabel("шаг SAR")
    fig.colorbar(image, ax=axes, label="Шарп", shrink=0.9, pad=0.01)
    finish(fig, "16_speedup.png")


def shade(v: float, limit: float) -> str:
    return "white" if abs(v) > 0.55 * limit else INK


def fig_3d(frame: str = "H4") -> None:
    a, b = cubes(frame)
    fig = plt.figure(figsize=(14, 4.3), layout="constrained")
    title(fig, f"{frame}. Поверхность Шарпа по шагу и максимуму")
    x, y = np.meshgrid(np.arange(len(MAXIMA)), np.arange(len(STEPS)))
    panels = [(a, 0, EARLY), (b, 0, LATE), (a, 6, EARLY), (b, 6, LATE)]
    for i, (cube, k, label) in enumerate(panels):
        ax: Any = fig.add_subplot(1, 4, i + 1, projection="3d")
        ax.plot_surface(
            x, y, cube[:, :, k], cmap=HEAT, vmin=-1.5, vmax=1.5, lw=0, rstride=1, cstride=1
        )
        ax.set_zlim(-0.5, 2)
        ax.set_xticks([0, 9, 17], ["0,02", "0,2", "0,6"], fontsize=7)
        ax.set_yticks([0, 9, 25], ["0,002", "0,02", "0,1"], fontsize=7)
        ax.tick_params(axis="z", labelsize=7)
        ax.set_xlabel("максимум", fontsize=8)
        ax.set_ylabel("шаг", fontsize=8)
        ax.set_title(f"{MECHS[k]}\n{label}", fontsize=9.5)
        ax.view_init(28, -125)
    finish(fig, "17_surface.png")


def null_table() -> pd.DataFrame:
    rows = []
    for frame in TF:
        m = rd(f"mirror_{frame}")
        best = np.array([np.nanmax(plateau(c)) for c in m])
        real, worlds = best[0], best[1:]
        p = (1 + (worlds >= real).sum()) / (len(worlds) + 1)
        rows.append((frame, real, worlds.mean(), worlds.max(), len(worlds), p))
    cols = ["Таймфрейм", "Рынок", "Случайные, среднее", "Случайные, максимум", "Число рынков", "p"]
    return pd.DataFrame(rows, columns=cols)


def fig_null() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
    title(fig, "Полный перебор против рынка без памяти направления")
    t = null_table()
    x = np.arange(len(TF))
    share = []
    for frame in TF:
        m = rd(f"mirror_{frame}")
        good = [np.mean(c[np.isfinite(c)] > 0) * 100 for c in m]
        share.append((good[0], np.mean(good[1:])))
    pairs = [(t["Рынок"], t["Случайные, среднее"]), tuple(np.array(share).T)]
    heads = ["Лучшее плато среди 8 механик, Шарп", "Доля прибыльных систем после издержек, %"]
    for ax, (real, random), head, digits in zip(axes, pairs, heads, (2, 0), strict=True):
        for dx, v, color, label in (
            (-0.2, real, BLUE, "рынок"),
            (0.2, random, GRAY, "случайный рынок, среднее"),
        ):
            ax.bar(x + dx, v, 0.38, color=color, label=label)
            for i, u in enumerate(v):
                up = u >= 0
                ax.annotate(
                    ru(u, digits),
                    (i + dx, u),
                    (0, 3 if up else -3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if up else "top",
                    fontsize=8.5,
                )
        ax.set_xticks(x, TF)
        ax.set_title(head)
        ax.axhline(0, color=INK, lw=0.7)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.15)
    axes[1].legend(frameon=False, loc="upper left")
    finish(fig, "18_null.png")


def fig_candidates() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), layout="constrained")
    title(fig, "Чистый результат портфеля. Серый фон — проверка 2024–2026")
    for ax, frame in zip(axes, ("H1", "H4"), strict=True):
        c = rd(f"candidates_{frame}")["cost1"]
        g = rd(f"grid_{frame}")["daily"]
        top = plateau(cubes(frame)[0])[:, :, 0]
        i, j = np.unravel_index(np.nanargmax(top), top.shape)
        at = int(np.flatnonzero((PAIRS == (STEPS[i], MAXIMA[j])).all(1))[0]) * 8
        lines = [
            (c[WAYS[0]], ORANGE, "классика SAR 0,02 / 0,2"),
            (c[WAYS[2]], BLUE, "SAR по тренду, стоп 3 ATR"),
            (c["все 7 контролей"], GRAY, "каналы, средние, Supertrend (без SAR)"),
            (g.iloc[:, at], GREEN, f"лучшее плато следования: {ru(STEPS[i])} / {ru(MAXIMA[j])}"),
        ]
        for x, color, label in lines:
            x = x * 10 / (np.sqrt(252) * x[years(x) < 2024].std())
            total = x.cumsum()
            ax.plot(pd.to_datetime(pd.Index(x.index)), total, color=color, lw=1.8, label=label)
        ax.axvspan(
            pd.Timestamp("2024-01-01"), pd.Timestamp("2026-12-15"), color="#f1f1f1", zorder=0
        )
        ax.axhline(0, color=INK, lw=0.7)
        ax.set_title(frame)
        ax.legend(frameon=False, loc="upper left", fontsize=8.5)
        ax.set_ylabel("накопленный результат, %")
        ax.set_ylim(None, ax.get_ylim()[1] * 1.12)
    finish(fig, "19_candidates.png")


def candidates_table() -> pd.DataFrame:
    rows = []
    for frame in TF:
        c = rd(f"candidates_{frame}")
        net = c["cost1"]
        control, y = net["все 7 контролей"], years(net)
        gross, first = spread(c["cost0"])[0], spread(net)
        double = spread(c["cost2"])[1]
        for i, name in enumerate(net.columns):
            if name in CONTROLS:
                continue
            alpha = []
            for use in (y < 2024, y >= 2024):
                x = np.column_stack([np.ones(use.sum()), control[use]])
                v = net.iloc[use, i].to_numpy()
                beta = np.linalg.lstsq(x, v, rcond=None)[0]
                e = v - x @ beta
                error = np.sqrt(e @ e / (len(v) - 2) * np.linalg.inv(x.T @ x)[0, 0])
                alpha.append(beta[0] / error if name in WAYS else np.nan)
            link = net.iloc[:, i].corr(control)
            sides = c["sides"].get(name, np.nan)
            rows.append(
                (frame, name, gross[i], first[0][i], first[1][i], double[i], link, *alpha, sides)
            )
    cols = ["tf", "система", "до издержек", EARLY, LATE, f"{LATE}, двойные издержки"]
    cols += ["корреляция с контролем", f"t альфы {EARLY}", f"t альфы {LATE}", "сторон в год"]
    return pd.DataFrame(rows, columns=cols)


def validation_table() -> pd.DataFrame:
    rows = {}
    for frame in TF:
        v = rd(f"validation_{frame}")
        s, m = PAIRS[v["best"] // 8]
        rows[frame] = {
            "систем": str(v["systems"]),
            "SPA p: лучше нуля": ru(v["spa"], 3),
            "SPA p: лучше обычного тренда": ru(v["spa_control"], 3),
            "PBO": ru(v["pbo"], 2),
            "DSR": ru(v["dsr"], 2),
            f"лучшая на {EARLY}": f"{MECHS[v['best'] % 8]}, {ru(s, 3)} / {ru(m)}",
            f"Шарп {EARLY}": ru(v["first"]),
            f"она же в {LATE}": ru(v["second"]),
            "walk-forward 2018–2023": ru(v["wf_pre"]),
            f"walk-forward {LATE}": ru(v["wf_post"]),
        }
    return pd.DataFrame(rows)


def fig_pairs(frame: str = "H4") -> None:
    q = rd(f"pairs_{frame}")
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4), layout="constrained")
    title(fig, f"{frame}: SAR в паре с другим правилом, Шарп после издержек")
    heads = [
        ("sar", "Два SAR согласны", "шаг второго SAR", q["steps"]),
        ("sma", "SAR и цена у средней", "период SMA", q["lengths"]),
        ("atr", "Вход SAR, стоп ATR", "стоп, ATR", q["stops"]),
        ("split", "Вход и выход по разным SAR", "шаг SAR на выход", q["steps"]),
    ]
    for i, (part, label) in enumerate((("is", EARLY), ("late", LATE))):
        for j, (key, head, name, values) in enumerate(heads):
            ax = axes[i, j]
            z = q[f"{key}_{part}"]
            image = show(ax, z, 1.5)
            at = [0, len(values) // 3, 2 * len(values) // 3, len(values) - 1]
            digits = 3 if values[-1] < 1 else (1 if values[-1] <= 10 else 0)
            ax.set_xticks(at, [ru(values[k], digits) for k in at] if i else [], fontsize=8)
            at = [0, 13, 26, 39]
            ax.set_yticks(at, [ru(q["steps"][k], 3) for k in at] if j == 0 else [], fontsize=8)
            ax.grid(visible=False)
            if i:
                ax.set_xlabel(name)
            else:
                ax.set_title(head)
        axes[i, 0].set_ylabel(f"{label}\nшаг SAR")
    fig.colorbar(image, ax=axes, label="Шарп после издержек", shrink=0.85, pad=0.01)
    finish(fig, f"20_pairs_{frame.lower()}.png")


def fig_life() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    title(fig, "Жизнь одной фазы SAR 0,02 / 0,2. Сплошная — рынок, точки — случайный рынок")
    for frame, color in (("M15", ORANGE), ("H1", BLUE), ("D1", GREEN)):
        d = rd(f"life_{frame}")
        for mirror, style in ((0, "-"), (1, ":")):
            q = d[d.mirror == mirror]
            ages = np.arange(1, 41)
            alive = np.array([(q.bars >= k).sum() for k in ages], float)
            ended = np.array([(q.bars == k).sum() for k in ages], float)
            label = frame if mirror == 0 else None
            axes[0].plot(ages, alive / len(q) * 100, style, color=color, lw=1.8, label=label)
            risk = np.where(alive >= 200, ended / np.maximum(alive, 1) * 100, np.nan)
            axes[1].plot(ages, risk, style, color=color, lw=1.8)
            zone = pd.cut(q.bars, [0, 5, 10, 15, 20, 25, 30, 40, 200])
            win = q.groupby(zone, observed=True).move.agg([lambda v: (v > 0).mean() * 100, "size"])
            win = win[win["size"] >= 30].iloc[:, 0]
            axes[2].plot([str(i.right) for i in win.index], win, style, color=color, lw=1.8)
    axes[0].set(title="Сколько фаз дожили до возраста, %", xlabel="баров")
    axes[1].set(title="Риск конца фазы на данном баре, %", xlabel="возраст, баров")
    axes[2].set(title="Прибыльные фазы среди таких, %", xlabel="длина фазы, баров не больше")
    axes[2].axhline(50, color=INK, lw=0.7)
    axes[0].legend(frameon=False)
    finish(fig, "21_life.png")


def life_table() -> pd.DataFrame:
    d = all_tf("life", ["M15", "H1", "H4", "D1"])
    rows = []
    for (tf, mirror), q in d[d.year < 2024].groupby(["tf", "mirror"], sort=False):
        win = q.move > 0
        ratio = q.move[win].mean() / -q.move[~win].mean()
        kind = "случайный" if mirror else "рынок"
        rows.append(
            (tf, kind, len(q), float(q.bars.median()), win.mean() * 100, ratio, q.move.mean())
        )
    cols = [
        "tf",
        "ряд",
        "фаз",
        "длина, медиана",
        "прибыльных, %",
        "прибыль / убыток",
        "ход фазы, ATR",
    ]
    return pd.DataFrame(rows, columns=cols)


def fig_filters(frame: str) -> None:
    d = rd(f"filters_{frame}")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), layout="constrained")
    title(fig, f"{frame}: помогает ли фильтр. t: сделки с фильтром против отброшенных")
    order = list(dict.fromkeys(d["filter"]))
    for ax, period, head in zip(axes, ("IS", "после"), (EARLY, LATE), strict=True):
        z = d[d.period == period].pivot(index="filter", columns="entry", values="t")
        z = z.loc[order, list(ENTRIES)]
        image = show(ax, z.to_numpy(), 4)
        ax.invert_yaxis()
        for (i, j), v in np.ndenumerate(z.to_numpy()):
            text = signed(v) if np.isfinite(v) else "мало"
            color = shade(v, 4) if np.isfinite(v) else SOFT
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color=color)
        ax.set_xticks(range(len(ENTRIES)), list(ENTRIES), rotation=25, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(order)), order if ax is axes[0] else [], fontsize=8.5)
        ax.grid(visible=False)
        ax.set_title(head)
    fig.colorbar(image, ax=axes, label="t прироста", shrink=0.8, pad=0.01)
    finish(fig, f"22_filters_{frame.lower()}.png")


def fig_synth() -> None:
    d = rd("synthetic").groupby("series", sort=False).sharpe.agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(11, 3.8), layout="constrained")
    title(fig, "Искусственные ряды: SAR зарабатывает только на том, что в ряд заложено")
    for dx, sign, color, label in ((-0.2, 1, BLUE, "следование"), (0.2, -1, ORANGE, "против SAR")):
        y = np.arange(len(d)) + dx
        ax.barh(y, sign * d["mean"], 0.38, color=color, label=label)
        for a, v in zip(y, sign * d["mean"], strict=True):
            ax.annotate(
                ru(v),
                (v, a),
                (4 if v >= 0 else -4, 0),
                textcoords="offset points",
                va="center",
                ha="left" if v >= 0 else "right",
                fontsize=8.5,
            )
    ax.set_yticks(range(len(d)), list(d.index))
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=0.8)
    ax.margins(x=0.12)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Шарп без издержек, среднее 12 рядов")
    ax.legend(frameon=False, loc="upper right")
    finish(fig, "23_synthetic.png")


def fig_exits(frame: str) -> None:
    e = rd(f"exits_{frame}")
    names = [WAYS[0], WAYS[1], WAYS[2], "Случайные входы"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4), layout="constrained")
    title(fig, f"{frame}: стоп × тейк-профит, 41 × 41 сочетание при разных входах")
    for j, name in enumerate(names):
        for i, label in enumerate((EARLY, LATE)):
            ax = axes[i, j]
            image = show(ax, e[name, "sltp"][i], 1.5)
            at = [0, 8, 20, 40]
            ax.set_xticks(at, ["нет", "2", "5", "10"] if i else [])
            ax.set_yticks(at, ["нет", "2", "5", "10"] if j == 0 else [])
            ax.grid(visible=False)
            if i:
                ax.set_xlabel("тейк-профит, ATR")
            else:
                ax.set_title(name)
            if j == 0:
                ax.set_ylabel(f"{label}\nстоп, ATR")
    fig.colorbar(image, ax=axes, label="Шарп после издержек", shrink=0.85, pad=0.01)
    finish(fig, f"24_exits_{frame.lower()}.png")


def exits_table() -> pd.DataFrame:
    what = {"sltp": "стоп × цель", "hold": "срок 1–250 баров", "delay": "задержка 0–20 баров"}
    rows = []
    for frame in ("H1", "H4"):
        e = rd(f"exits_{frame}")
        for name in [*WAYS, "Случайные входы"]:
            for key, label in what.items():
                a, b = e[name, key].reshape(2, -1)
                i = int(a.argmax())
                share = [float((v > 0).mean() * 100) for v in (a, b)]
                rows.append(
                    (frame, name, label, len(a), *share, np.median(a), np.median(b), a[i], b[i])
                )
    cols = [
        "tf",
        "вход",
        "что меняется",
        "вариантов",
        f"прибыльных {EARLY}, %",
        f"прибыльных {LATE}, %",
    ]
    cols += [f"медиана {EARLY}", f"медиана {LATE}", f"лучший на {EARLY}", f"он же в {LATE}"]
    return pd.DataFrame(rows, columns=cols)


def fig_ml() -> None:
    frames = ["M15", "H1", "D1"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    title(fig, "Сколько SAR знает о будущем: точность AUC, среднее 2024 и 2025–2026")
    for ax, frame in zip(axes, frames, strict=True):
        d = rd(f"forecast_{frame}")["auc"]
        z = d.groupby(["features", "goal"], sort=False).auc.mean().unstack()
        image = show(ax, z.to_numpy() - 0.5, 0.15)
        ax.invert_yaxis()
        for (i, j), v in np.ndenumerate(z.to_numpy()):
            ax.text(
                j, i, ru(v, 3), ha="center", va="center", fontsize=8.5, color=shade(v - 0.5, 0.15)
            )
        ax.set_xticks(range(z.shape[1]), list(z.columns), fontsize=7.5)
        ax.set_yticks(range(len(z)), list(z.index) if ax is axes[0] else [], fontsize=8.5)
        ax.grid(visible=False)
        ax.set_title(frame)
    bar = fig.colorbar(image, ax=axes, shrink=0.85, pad=0.01, label="AUC")
    bar.set_ticks([-0.15, 0, 0.15], labels=["0,35", "0,5", "0,65"])
    finish(fig, "25_forecast.png")


def share_table() -> pd.DataFrame:
    d = pd.concat([rd(f"forecast_{f}")["share"] for f in ("M15", "H1", "D1")])
    d["loss"] *= 1000
    return d.pivot_table(index="group", columns=["goal", "tf"], values="loss", sort=False)


def fig_variants() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    title(fig, "Следование: 22 версии SAR. Выбрано на 2015–2023 → что стало потом")
    for ax, frame in zip(axes, ("H1", "H4"), strict=True):
        d = rd(f"variants_{frame}").sort_values("first").reset_index(drop=True)
        ax.hlines(
            d.index,
            d[["first", "second"]].min(axis=1),
            d[["first", "second"]].max(axis=1),
            "#cfcfcf",
            lw=2,
        )
        ax.scatter(d["first"], d.index, s=42, color=BLUE, zorder=3, label=EARLY)
        ax.scatter(d["second"], d.index, s=42, color=ORANGE, zorder=3, label=LATE)
        plain = d[d.variant == "обычный SAR"].iloc[0]
        ax.axvline(plain["first"], color=BLUE, lw=1, ls=":")
        ax.axvline(plain["second"], color=ORANGE, lw=1, ls=":")
        ax.set_yticks(d.index, d.variant, fontsize=8.5)
        ax.grid(axis="y", visible=False)
        ax.set(title=frame, xlabel="Шарп лучшего плато, пунктир — обычный SAR")
    axes[0].legend(frameon=False, loc="lower left")
    finish(fig, "26_variants.png")


def same_table() -> pd.DataFrame:
    frames = ["M15", "H1", "H4", "D1"]
    d = all_tf("same", frames).groupby(["indicator", "tf"])[["r2", "agree"]].mean().unstack()
    return pd.concat(
        {"r²": d["r2"][frames], "совпадение стороны, %": d["agree"][frames]}, axis=1
    ).sort_values(("r²", "H1"), ascending=False)


def stretch_table() -> pd.DataFrame:
    d = all_tf("stretch", TF)
    rows = []
    for (tf, period), q in d.groupby(["tf", "period"], sort=False):
        real, mirror = (q[q.mirror == k].iloc[0] for k in (0, 1))
        span = f"{signed(real['mean'], 3)} ({signed(real.low, 3)} … {signed(real.high, 3)})"
        what = (
            "ход продолжается"
            if real.low > 0
            else ("цена возвращается" if real.high < 0 else "не ясно")
        )
        good = f"{int(real.assets)} из 6"
        rows.append((tf, period, span, what, signed(mirror["mean"], 3), good, real.bp, real.cost))
    cols = ["tf", "период", "ход и интервал 95%, ATR·√h", "что видно", "случайный рынок"]
    return pd.DataFrame(
        rows, columns=[*cols, "инструментов с этим знаком", "ход, б.п.", "издержки, б.п."]
    )


def interval(x: np.ndarray, draws: int = 4000, block: int = 20) -> tuple[float, float]:
    """95% интервал Шарпа: история перемешивается блоками по 20 дней."""
    n, rng = len(x), np.random.default_rng(15)
    start = rng.integers(0, n, (draws, n // block + 1))
    at = ((start[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    v = x[at]
    low, high = np.percentile(np.sqrt(252) * v.mean(1) / v.std(1), [2.5, 97.5])
    return float(low), float(high)


def tested() -> dict[str, int]:
    """Сколько проверок каждого вида сделано."""
    e = exits_table()
    q = [len(rd(f"filters_{f}").dropna(subset=["t"]).query("period == 'IS'")) for f in ("H1", "H4")]
    pairs = rd("pairs_H4")
    return {
        "grid": 5 * len(PAIRS) * len(MECHS),
        "cross": int(cross_table()["проверок"].sum()),
        "pairs": 2 * sum(pairs[f"{k}_is"].size for k in ("sar", "sma", "atr", "split")),
        "exits": int(e["вариантов"].sum()),
        "filters": sum(q),
        "variants": 2 * len(rd("variants_H4")) * len(PAIRS),
    }


def catalog() -> pd.DataFrame:
    """Закономерности с эффектом, интервалом и проверкой. Уровни 0–4 объяснены в отчёте."""
    d = all_tf("stretch", TF)
    rows: list[tuple[Any, ...]] = []

    def far(tf: str, name: str, level: int) -> None:
        a, b = (d[(d.tf == tf) & (d.period == p)] for p in (EARLY, LATE))
        x, y, m = a[a.mirror == 0].iloc[0], b[b.mirror == 0].iloc[0], a[a.mirror == 1].iloc[0]
        money = f"{ru(abs(x.bp))} б.п. против {ru(x.cost)} издержек"
        test = f"{signed(y['mean'], 3)} ({signed(y.low, 3)} … {signed(y.high, 3)})"
        span = f"{signed(x.low, 3)} … {signed(x.high, 3)}"
        control = f"случайный рынок {signed(m['mean'], 3)}"
        rows.append((name, tf, f"{signed(x['mean'], 3)} ATR·√h", span, test, control, money, level))

    def rule(tf: str, way: str, name: str, level: int) -> None:
        c = candidates_table().set_index(["tf", "система"]).loc[(tf, way)]
        net = rd(f"candidates_{tf}")["cost1"][way]
        early = years(net) < 2024
        spans = [interval(net[use].to_numpy()) for use in (early, ~early)]
        a, b = (f"{ru(low)} … {ru(high)}" for low, high in spans)
        alpha = f"t сверх обычного тренда {ru(c[f't альфы {EARLY}'], 1)} и {ru(c[f't альфы {LATE}'], 1)}"
        money = f"при двойных издержках {ru(c[f'{LATE}, двойные издержки'])}"
        rows.append(
            (name, tf, f"Шарп {ru(c[EARLY])}", a, f"{ru(c[LATE])} ({b})", alpha, money, level)
        )

    far("H1", "цена ушла от SAR на 2–5 ATR — ход чаще продолжается", 3)
    far("M5", "цена ушла от SAR на 2–5 ATR — чаще возвращается", 3)
    rule("H4", WAYS[2], "вход по SAR только по тренду, стоп 3 ATR", 3)
    rule("H1", WAYS[2], "то же правило на H1", 3)
    rule("H4", WAYS[0], "классический переворот 0,02 / 0,2", 2)
    rule("D1", WAYS[0], "классический переворот 0,02 / 0,2", 2)
    rule("H4", WAYS[1], "торговля против SAR убыточна", 3)
    q = rd("filters_H4")
    q = q[(q["filter"] == "по стороне: EMA(200)") & q.entry.str.startswith("SAR 0")]
    a, b = (q[q.period == p].t for p in ("IS", "после"))
    first, second = (f"t {ru(v.min(), 1)}–{ru(v.max(), 1)}" for v in (a, b))
    text = "вход в сторону EMA(200) лучше входа против неё"
    rows.append(
        (text, "H4", first, "—", second, "4 скорости SAR из 4", "делает SAR обычным трендом", 3)
    )
    cols = [
        "закономерность",
        "таймфрейм",
        "эффект",
        "интервал 95%",
        "вне выборки",
        "контроль",
        "экономика",
    ]
    out = pd.DataFrame(rows, columns=[*cols, "уровень"])
    out.insert(0, "id", [f"P{i + 1}" for i in range(len(out))])
    return out


def rejected() -> pd.DataFrame:
    n = tested()
    better = []
    for f in ("H1", "H4"):
        v = rd(f"variants_{f}").set_index("variant")
        base = v.loc["обычный SAR"]
        better.append(int(((v["first"] > base["first"]) & (v["second"] > base["second"])).sum()))
    e = exits_table().set_index(["tf", "вход", "что меняется"])[f"прибыльных {EARLY}, %"]
    contra = [e[f, WAYS[1], "стоп × цель"] for f in ("H1", "H4")]
    k = rd("filters_H4")
    k = k[(k.entry == "SAR по тренду") & (k.period == "IS")].t
    vol = pd.concat([rd(f"forecast_{f}")["auc"] for f in ("M15", "H1", "D1")])
    vol = vol[vol.goal.str.startswith("рост\nвол")].groupby(["features", "tf"]).auc.mean()
    both, price = vol["SAR-модель + цена"], vol["только цена"]
    gain = (both - price).max()
    change = ru(gain, 3)
    count = f"{n['cross']:,}".replace(",", " ")
    rows = [
        (
            "смена точек сама предсказывает ход",
            f"0 из {count} проверок прошли поправку",
            "не подтверждено",
        ),
        (
            "стоп и цель спасут торговлю против SAR",
            f"прибыльных {ru(contra[0], 0)}% и {ru(contra[1], 0)}% на H1 и H4",
            "опровергнуто",
        ),
        (
            "«улучшенный» SAR лучше обычного",
            f"в обоих периодах лучше {better[0]} из 21 на H1 и {better[1]} из 21 на H4",
            "не подтверждено",
        ),
        (
            "фильтры улучшат SAR по тренду на H4",
            f"лучший t = {ru(k.max(), 1)} из {k.notna().sum()} фильтров",
            "не подтверждено",
        ),
        (
            "SAR помогает прогнозу волатильности",
            f"к обычным признакам цены добавляет AUC не больше {change}",
            "не подтверждено",
        ),
        (
            "история прошлых фаз подскажет следующую",
            "выигрыш для цены около нуля",
            "не подтверждено",
        ),
        (
            "модель сама решит, следовать или идти против",
            "убыток на M15 и H1, на H4 ни одна версия не прибыльна в обоих периодах",
            "не подтверждено",
        ),
        (
            "SAR лучше обычных трендовых систем",
            f"SPA против обычного тренда на H4: p = {ru(rd('validation_H4')['spa_control'], 3)}",
            "не доказано",
        ),
    ]
    out = pd.DataFrame(rows, columns=["гипотеза", "результат", "вывод"])
    out.insert(0, "id", [f"N{i + 1}" for i in range(len(out))])
    return out


def coverage() -> pd.DataFrame:
    n = tested()
    full = "полностью"
    exits = "M5, M15, D1; трейлинг проверен только 3 ATR и в разделе 7"
    rows = [
        (
            "шаг × максимум × 8 механик",
            "5 таймфреймов",
            n["grid"],
            full,
            "шаг выше 0,1, максимум выше 0,6",
        ),
        (
            "смена точек × 7 горизонтов",
            "5 таймфреймов",
            n["cross"],
            full,
            "настройки, где меньше 100 случаев",
        ),
        ("пары правил", "H1, H4", n["pairs"], "частично", "M5, M15, D1"),
        ("стоп, цель, срок, задержка", "H1, H4", n["exits"], "частично", exits),
        (
            "фильтры × 7 входов",
            "H1, H4",
            n["filters"],
            "частично",
            "сочетания фильтров, стакан, объём",
        ),
        ("версии SAR × 428 настроек", "H1, H4", n["variants"], "частично", "только следование"),
        ("правило: SAR × SMA × стоп", "H4", 756, full, "—"),
        ("опубликованные правила", "как у авторов", 12, full, "платные и без точного описания"),
    ]
    cols = ["эксперимент", "где", "проверок", "статус", "что исключено"]
    return pd.DataFrame(rows, columns=cols)
