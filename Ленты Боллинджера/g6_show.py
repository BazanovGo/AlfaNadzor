"""Графики презентации G6: устройство сделки, доказательства, портфель."""

from functools import cache
from typing import Any

import g6
import g6_plots as G  # первым: добавляет пути и данные G6
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import vince as V
from plots import table
from psar_charts import BLUE, GRAY, HEAT, INK, ORANGE, SOFT, ru, title

NAMES = G.P.NAMES | {"G6": "G6"}
GROUP = {"G6": "только G6", "шесть": "шесть систем без G6", "семь": "семь систем вместе с G6"}
OLD, NEW = G.OLD, G.NEW
SHORT = {"G6": "G6", "BB_H1": "Канал H1", "BB_H4": "Канал H4", "SAR_H4": "SAR", "SMA_H4": "SMA 200", "EMA_H4": "EMA", "ADX_H1": "Пробой ADX"}  # fmt: skip


@cache
def market(a: str) -> g6.Market:
    return g6.Market(a)


@cache
def folio() -> dict[str, Any]:
    out: dict[str, Any] = pd.read_pickle(g6.OUT / "portfolio.pkl")
    return out


@cache
def shifts() -> pd.DataFrame:
    out: pd.DataFrame = pd.read_pickle(g6.OUT / "shifts.pkl")
    return out


# --- Сделка на графике


def deal(asset: str, entry: str) -> tuple[pd.DataFrame, float]:
    """Части кампании и её результат после тарифа, в единицах 3 ATR."""
    d = G.study()
    t, c = d["legs"], d["trades"]
    at = pd.Timestamp(entry)
    first = t[(t.asset == asset) & (t.start == at) & (t.leg == 0)]["first"].iloc[0]
    got = c[(c.asset == asset) & (c.entry == at)].r.iloc[0]
    return t[(t.asset == asset) & (t["first"] == first)], float(got)


def draw(
    ax: Any, asset: str, entry: str, before: int = 14, after: int = 8, marks: bool = False
) -> None:
    """Свечи, полосы и события сделки в ценах контракта на входе."""
    k = market(asset)
    t, r = deal(asset, entry)
    f, e, d = int(t.bar.iloc[0]), int(t.end_bar.iloc[0]), int(t.d.iloc[0])
    a, b = max(f - before, 0), min(e + after, len(k.c) - 1)
    i, j0 = np.arange(a, b + 1), k.J[f]
    up, mid, low = (v[i] / k.K[i] - k.J[i] + j0 for v in (k.up, k.mid, k.low))
    o, h, lo, c = (v[i] + j0 for v in (k.o, k.h, k.l, k.c))
    ax.fill_between(i, low, up, color=GRAY, alpha=0.16, lw=0)
    ax.plot(i, up, color=GRAY, lw=1)
    ax.plot(i, low, color=GRAY, lw=1)
    ax.plot(i, mid, color=INK, lw=1.3, ls="--")
    ax.vlines(i, lo, h, color=SOFT, lw=0.9)
    w = max(1.2, min(5.5, 330 / len(i)))
    ax.vlines(
        i,
        np.minimum(o, c),
        np.maximum(o, c) + 1e-9,
        color=np.where(c >= o, "#8fb4dd", "#e9a98a"),
        lw=w,
    )
    ax.axvspan(f - 0.5, e + 0.5, color=BLUE if d > 0 else ORANGE, alpha=0.07, lw=0)
    shape, tone = ("^", BLUE) if d > 0 else ("v", ORANGE)
    notes = []
    for n, z in enumerate(t.itertuples()):
        ax.plot(z.bar, z.entry + j0, shape, color=tone, ms=11, mec="white", mew=1.2, zorder=6)
        notes.append((z.bar, z.entry + j0, "1" if n == 0 else "2"))
    half = int(t.half_bar.iloc[0])
    if half > 0:
        ax.plot(
            half, t.partial_price.iloc[0] + j0, "o", color=INK, ms=8, mec="white", mew=1.2, zorder=6
        )
        notes.append((half, t.partial_price.iloc[0] + j0, "3"))
    x_end = e if d > 0 or t.closing.iloc[0] else e + 1
    ax.plot(x_end, t.exit.iloc[0] + j0, "X", color=INK, ms=10, mec="white", mew=1.2, zorder=6)
    notes.append((x_end, t.exit.iloc[0] + j0, "4"))
    if marks:
        ax.annotate(
            "сигнал",
            (f - 1, (h if d > 0 else lo)[f - 1 - a]),
            (-34, 30 if d > 0 else -30),
            textcoords="offset points",
            ha="center",
            color=INK,
            arrowprops={"arrowstyle": "-", "color": SOFT},
        )
        for x, y, n in notes:
            ax.annotate(
                n,
                (x, y),
                (15, -15 if d > 0 else 15),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=9,
                color="white",
                fontweight="bold",
                bbox={"boxstyle": "circle,pad=0.25", "fc": INK, "ec": "none"},
            )
    step = max(1, len(i) // 5)
    ax.set_xticks(i[::step], [f"{x:%d.%m %H:%M}" for x in k.begin[i[::step]]])
    ax.grid(axis="x", visible=False)
    sign = "+" if r > 0 else ""
    ax.set_title(
        f"{asset} · {'Long' if d > 0 else 'Short'} · {k.begin[f]:%d.%m.%Y} · {sign}{ru(r, 2)} R",
        fontsize=11,
    )


def fig_scheme() -> None:
    """Путь решения слева направо."""
    steps = [
        ("1. Направление", "SMA(20) растёт: Long\nснижается: Short\nровная: ждём"),
        ("2. Касание", "цена дошла\nдо полосы\nБоллинджера"),
        ("3. Фильтры", "ширина канала,\nобъём,\nдневной тренд"),
        ("4. Вход", "следующее\nчасовое открытие"),
        ("5. Добавление", "движение усилилось:\nещё 1 часть в Long,\nдо 2 в Short"),
        ("6. Выход", "Long: касание средней\nShort: цена вернулась\nв канал"),
    ]
    fig, ax = plt.subplots(figsize=(15, 2.5), layout="constrained")
    for i, (head, body) in enumerate(steps):
        color = BLUE if i in (3, 4) else INK if i == 5 else SOFT
        ax.add_patch(plt.Rectangle((i, 0), 0.86, 1, fc=color, alpha=0.1, ec="none"))
        ax.add_patch(plt.Rectangle((i, 0), 0.02, 1, fc=color, ec="none"))
        ax.text(i + 0.07, 0.84, head, fontsize=13, fontweight="bold", va="center", color=INK)
        ax.text(i + 0.07, 0.36, body, fontsize=11.5, va="center", color=INK, linespacing=1.5)
        if i < 5:
            ax.annotate(
                "", (i + 0.99, 0.5), (i + 0.87, 0.5), arrowprops={"arrowstyle": "->", "color": INK}
            )
    ax.set_xlim(-0.01, 5.88)
    ax.set_ylim(0, 1)
    ax.axis("off")


def fig_anatomy() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.4), layout="constrained")
    title(fig, "Сделка по шагам: 1 вход, 2 добавление, 3 фиксация половины, 4 выход")
    draw(a, "GOLD", first_gold(), marks=True)
    draw(b, "MXI", first_mxi(), marks=True)
    a.plot([], [], color=GRAY, lw=6, alpha=0.4, label="канал Боллинджера, SMA(20) ± 2σ")
    a.plot([], [], color=INK, ls="--", label="середина канала, SMA(20)")
    a.legend(frameon=False, loc="upper left")


def on_day(asset: str, day: str, d: int) -> str:
    t = G.study()["legs"]
    x = t[(t.asset == asset) & (t.leg == 0) & (t.d == d) & (t.start.dt.strftime("%Y-%m-%d") == day)]
    return str(x.start.iloc[0])


def first_gold() -> str:
    return on_day("GOLD", "2026-01-19", 1)


def first_mxi() -> str:
    return on_day("MXI", "2022-02-21", -1)


def typical() -> list[tuple[str, Any]]:
    """Сделки выбраны правилом, а не глазами: медианный убыток, медианная прибыль и крайности 2024–2026."""
    c = G.study()["trades"]
    c = c[c.oos].sort_values("r")
    lose, win = c[c.r <= 0], c[c.r > 0]
    return [
        ("обычный убыток", lose.iloc[len(lose) // 2]),
        ("обычная прибыль", win.iloc[len(win) // 2]),
        ("лучшая", c.iloc[-1]),
        ("худшая", c.iloc[0]),
    ]


def fig_deals() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.6), layout="constrained")
    title(fig, f"Четыре сделки {NEW}: медианный убыток, медианная прибыль, лучшая и худшая")
    for ax, (name, z) in zip(axes.flat, typical(), strict=True):
        draw(ax, z.asset, str(z.entry))
        ax.set_title(f"{name} · {ax.get_title(loc='left')}", fontsize=11)


@cache
def months() -> pd.DataFrame:
    """Итоги каждого месяца каждого рынка после комиссий, по дате входа."""
    c = G.study()["trades"]
    g = c.assign(month=c.entry.dt.strftime("%Y-%m")).groupby(["asset", "month"]).r
    return g.agg(n="size", win=lambda r: (r > 0).mean(), r="sum").reset_index()


def best_months(each: int = 2, least: int = 8) -> pd.DataFrame:
    """По два самых прибыльных месяца на рынок, где было не меньше восьми сделок."""
    m = months()
    m = m[m.n >= least].sort_values("r", ascending=False).groupby("asset").head(each)
    return m.assign(o=m.asset.map(g6.TEAM.index)).sort_values(["o", "month"])


def draw_month(ax: Any, asset: str, month: str) -> None:
    """Цена, канал и все сделки, открытые за месяц."""
    k, t = market(asset), G.study()["legs"]
    i = np.flatnonzero(k.begin.strftime("%Y-%m") == month)
    use = t[(t.asset == asset) & (t.leg == 0) & (t.bar >= i[0]) & (t.bar <= i[-1])]
    i = np.arange(i[0], max(i[-1], use.end_bar.max()) + 1)
    j0 = k.J[i[-1]]
    up, mid, low = (v[i] / k.K[i] - k.J[i] + j0 for v in (k.up, k.mid, k.low))
    ax.fill_between(i, low, up, color=GRAY, alpha=0.18, lw=0)
    ax.plot(i, mid, color=GRAY, lw=0.9, ls="--")
    ax.plot(i, k.c[i] + j0, color=SOFT, lw=0.9)
    for z in use.itertuples():
        color = BLUE if z.d > 0 else ORANGE
        s = np.arange(z.bar, z.end_bar + 1)
        x = np.r_[s - 0.5, s[-1] + 0.5]
        ax.plot(x, np.r_[z.entry, k.c[s[:-1]], z.exit] + j0, color=color, lw=2.4)
        ax.plot(
            x[0], z.entry + j0, "^" if z.d > 0 else "v", color=color, ms=7, mec="white", zorder=5
        )
    new = i[np.r_[True, k.day[i[1:]] != k.day[i[:-1]]]]
    new = new[:: max(1, len(new) // 6)]
    ax.set_xticks(new, [f"{x:%d.%m}" for x in k.day[new]])
    ax.grid(axis="x", visible=False)
    m = months().set_index(["asset", "month"]).loc[(asset, month)]
    ax.set_title(
        f"{asset} · {month[5:]}.{month[:4]} · {'+' if m.r > 0 else ''}{ru(m.r, 1)} R · сделок {int(m.n)}, в плюсе {ru(m.win * 100, 0)}%",
        fontsize=10.5,
    )


def fig_months() -> None:
    best = best_months()
    fig, axes = plt.subplots(len(best) // 2, 2, figsize=(15, 15.5), layout="constrained")
    title(fig, "Десять лучших месяцев: по два самых прибыльных на каждый рынок, после комиссий")
    for ax, m in zip(axes.flat, best.itertuples(), strict=True):
        draw_month(ax, m.asset, m.month)
    top = axes.flat[0]
    top.plot([], [], "^-", color=BLUE, lw=2.4, label="в Long")
    top.plot([], [], "v-", color=ORANGE, lw=2.4, label="в Short")
    top.plot([], [], color=SOFT, lw=1, label="цена, система ждёт")
    top.legend(frameon=False, loc="best")


# --- Доказательства


def fig_proof() -> None:
    d = G.study()
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(15, 5.4), width_ratios=[1, 1.35], layout="constrained"
    )
    title(fig, "Слева: вход против случайного. Справа: что будет, если сдвинуть одно число правила")
    r = np.array([v[0] for v in d["chance"]])
    a.hist(r[1:], 24, color=GRAY)
    a.axvline(r[0], color=BLUE, lw=2.4)
    top = a.get_ylim()[1]
    a.text(r[0], top * 0.92, f"G6: {ru(r[0], 0)} R ", ha="right")
    a.text(
        float(np.median(r[1:])),
        top * 1.0,
        "200 портфелей\nсо случайным входом",
        ha="left",
        va="top",
        color=SOFT,
    )
    a.set_ylim(0, top * 1.08)
    a.set_xlabel("итог до издержек, R журнала")
    a.set_ylabel("портфелей")
    s = shifts()
    base = s.iloc[0]["Шарп"]
    x = s.iloc[1:]
    names = list(dict.fromkeys(x["число"]))
    low = [x[x["число"] == n]["Шарп"].min() for n in names]
    names = [n for _, n in sorted(zip(low, names, strict=True), reverse=True)]
    for y, n in enumerate(names):
        g = x[x["число"] == n]
        v = g["Шарп"].to_numpy()
        b.plot([min(*v, base), max(*v, base)], [y, y], color=GRAY, lw=2, zorder=1)
        for w, mark, color in zip(v, ("o", "s"), (ORANGE, BLUE), strict=True):
            b.plot(w, y, mark, color=color, ms=8, zorder=3)
        lo = int(np.argmin(v))
        b.annotate(
            g["значение"].iloc[lo],
            (v[lo], y),
            (-9, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8.5,
            color=SOFT,
        )
    b.plot([], [], "o", color=ORANGE, ms=8, label="число уменьшено")
    b.plot([], [], "s", color=BLUE, ms=8, label="число увеличено")
    b.axvline(base, color=INK, lw=1.3, label=f"исходное правило, Шарп {ru(base)}")
    b.axvline(0, color=INK, lw=0.8, ls=":")
    b.set_xlim(-0.05, 1.5)
    b.set_yticks(range(len(names)), names)
    b.set_xlabel("Шарп после комиссий, 2015–2026")
    b.legend(frameon=False, loc="lower left")


def fig_result() -> None:
    d = G.study()
    x = d["daily"].cumsum()
    fig, (a, b) = plt.subplots(
        2, 1, figsize=(15, 6.4), height_ratios=[2.4, 1], sharex=True, layout="constrained"
    )
    title(fig, "Результат после комиссий: накопленная прибыль и просадка, R")
    y = d["daily"].groupby(d["daily"].index.year).sum()
    a.plot(x.index, x, color=BLUE, lw=1.8)
    G.P.shade(a, x.index[-1])
    for year, v in y.items():
        at = pd.Timestamp(year, 7, 1)
        a.text(
            at,
            x.max() * 1.07,
            f"{'+' if v > 0 else ''}{ru(v, 0)}",
            ha="center",
            color=INK if v > 0 else ORANGE,
        )
    a.set_ylim(top=x.max() * 1.16)
    a.set_ylabel("сумма, R")
    b.fill_between(x.index, x - x.cummax().clip(lower=0), 0, color=ORANGE, alpha=0.6, lw=0)
    b.axvspan(V.CUT, x.index[-1], color="#f1f1f1", zorder=0)
    b.set_ylabel("просадка, R")


# --- Портфель


def fig_portfolio() -> None:
    f = folio()
    x = f["raw"] * f["w"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.2), width_ratios=[1.3, 1], layout="constrained")
    title(fig, "G6 в портфеле: вклад в общий результат и связь с другими системами")
    for g, color, lw in (("семь", BLUE, 2.4), ("шесть", ORANGE, 1.8), ("G6", GRAY, 1.6)):
        use = ["G6"] if g == "G6" else V.SYSTEMS if g == "шесть" else list(x)
        s = x[use].sum(axis=1)
        s = s / s[s.index < V.CUT].std()
        own = G.study()["daily"] if g == "G6" else s
        c = s.cumsum()
        a.plot(
            c.index, c, color=color, lw=lw, label=f"{GROUP[g]}: Шарп {ru(V.sharpe(own.to_numpy()))}"
        )
    G.P.shade(a, c.index[-1])
    a.set_ylabel("результат при одинаковых колебаниях\nна 2015–2023")
    a.legend(frameon=False, loc="upper left")
    m = x.corr()
    b.imshow(m, cmap=HEAT, vmin=-1, vmax=1)
    for i in range(len(m)):
        for j in range(len(m)):
            b.text(
                j,
                i,
                ru(m.iloc[i, j], 2) if i != j else "—",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if 0.55 < m.iloc[i, j] < 1 else INK if i != j else "white",
            )
    names = [SHORT[c] for c in m]
    b.set_xticks(range(len(m)), names, rotation=35, ha="right")
    b.set_yticks(range(len(m)), names)
    b.set_title("корреляция по дням")
    b.grid(visible=False)


def fig_limits() -> None:
    f = folio()["plans"]
    fig, axes = plt.subplots(
        2, 2, figsize=(15, 7.6), width_ratios=[1.5, 1], sharey="row", layout="constrained"
    )
    title(fig, "Счёт 1 млн ₽ при двух пределах просадки, млн ₽, прибыль реинвестируется")
    for row, limit in zip(axes, (0.15, 0.5), strict=True):
        for ax, part, name in zip(row, ("was", "now"), (OLD, NEW), strict=True):
            for g, color, up in (("семь", BLUE, 6), ("G6", ORANGE, -6)):
                p = f[g, 1e6, limit]
                w = p[part]
                ax.plot(
                    w.index,
                    w,
                    color=color,
                    lw=1.8,
                    label=f"{GROUP[g]}, риск {ru(p['q'] * 100, 3).rstrip('0').rstrip(',')}% на 1 R",
                )
                ax.annotate(
                    ru(w.iloc[-1], 1),
                    (w.index[-1], w.iloc[-1]),
                    (4, up),
                    textcoords="offset points",
                    va="center",
                )
            ax.axhline(1, color=INK, lw=0.7)
            ax.set_yscale("log")
            ax.yaxis.set_minor_locator(plt.NullLocator())
            ax.set_title(f"предел {int(limit * 100)}% · {name}")
            ax.margins(x=0.04)
            first, last = w.index[0].year, w.index[-1].year
            years = range(first, last + 1, 2 if last - first > 5 else 1)
            ax.set_xticks([pd.Timestamp(y, 1, 1) for y in years], [str(y) for y in years])
        high = max(f[g, 1e6, limit][k].max() for g in ("семь", "G6") for k in ("was", "now"))
        fit = [v for v in (0.7, 1, 1.5, 2, 3, 5, 7, 10, 15, 20) if v <= high * 1.1]
        row[0].set_yticks(fit, [f"{v:g}".replace(".", ",") for v in fit])
        row[0].legend(frameon=False, loc="upper left")


def t_limits(cash: float = 1e6) -> Any:
    rows = []
    for limit in (0.15, 0.5):
        for g in GROUP:
            p = folio()["plans"][g, cash, limit]
            x = p["row"]
            rows.append(
                (
                    f"{int(limit * 100)}%",
                    GROUP[g],
                    *(
                        v * 100
                        for v in (
                            p["q"],
                            x["CAGR: было"],
                            x["просадка: было"],
                            x["CAGR: стало"],
                            x["просадка: стало"],
                            x["P"],
                            x["без контракта: стало"],
                        )
                    ),
                )
            )
    cols = [
        "предел просадки",
        "что торгуем",
        "риск на 1 R, %",
        f"доход в год, % ({OLD})",
        "просадка, %",
        f"доход в год, % ({NEW})",
        "просадка, % ",
        "шанс пробить предел за 3 года, %",
        f"пропущено: мал счёт, % ({NEW})",
    ]
    return table(pd.DataFrame(rows, columns=cols), 0, c2=3, c7=1)


def t_stats() -> Any:
    """Характеристики системы после комиссий за три отрезка."""
    d = G.study()
    c, x = d["trades"], d["daily"]
    out = {}
    for name, a, b in (
        (OLD, c[~c.oos], x[x.index < V.CUT]),
        (NEW, c[c.oos], x[x.index >= V.CUT]),
        ("весь период", c, x),
    ):
        r, v = a.r.to_numpy(), b.to_numpy()
        lo, hi = V.spread(v, V.sharpe)
        top = b.cumsum()
        win, lose = r[r > 0], -r[r <= 0]
        hours = (a.exit - a.entry).dt.total_seconds() / 3600
        out[name] = {
            "сделок": ru(len(r), 0), "в плюсе": f"{ru(len(win) / len(r) * 100, 0)}%", "средняя сделка": f"{ru(r.mean(), 3)} R",
            "средняя прибыль / средний убыток": f"{ru(win.mean())} / {ru(lose.mean())} R", "Profit Factor": ru(win.sum() / lose.sum()),
            "Шарп, интервал 95%": f"{ru(V.sharpe(v))} ({ru(lo)} … {ru(hi)})", "итог": f"{ru(r.sum(), 0)} R",
            "наибольшая просадка": f"{ru((top.cummax().clip(lower=0) - top).max(), 0)} R",
            "прибыльных месяцев": f"{ru((b.groupby(b.index.to_period('M')).sum() > 0).mean() * 100, 0)}%",
            "половина сделок короче": f"{ru(hours.median(), 1)} ч", "убытков подряд на одном рынке": max(V.longest((g.r <= 0).to_numpy()) for _, g in a.sort_values("entry").groupby("asset")),
            "без скольких лучших сделок прибыли нет": f"{ru(V.gone(r), 1)}%",
        }  # fmt: skip
    return pd.DataFrame(out).style


def t_risks() -> Any:
    """Сколько процентов счёта ставить на 1 R в каждой системе портфеля."""
    f = folio()
    d = pd.DataFrame({"система": [NAMES[c] for c in f["w"].index]})
    for limit in (0.15, 0.5):
        d[f"риск на 1 R, % (предел {int(limit * 100)}%)"] = (
            f["w"] * f["plans"]["семь", 1e6, limit]["q"] * 100
        ).to_numpy()
    return table(d, 3)
