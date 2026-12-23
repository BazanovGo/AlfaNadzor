"""Every trade with its prices as a list, a CSV and a chart, in pages that GitHub renders."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd

from fw.reporting.figures import (
    BLUE,
    CARD,
    FOOTER,
    INK,
    INK2,
    LOSS,
    MUTED,
    RC,
    View,
    _bars,
    _card,
    _plot,
    _png,
    _short,
    num,
)

FOLDER = "trades"
PAGE, LIMIT = 40, 40


def chunks(v: View) -> list[pd.DataFrame]:
    """Pages of one instrument and period. Long journals get longer pages, not more of them."""
    t = v.journal()
    size = max(PAGE, -(-len(t) // LIMIT))
    out = []
    for _, group in t.groupby(["period", "ticker"], sort=False):
        total = group.pnl.cumsum()
        group = group.assign(total=total)
        out += [group.iloc[i : i + size] for i in range(0, len(group), size)]
    return out


def _draw_prices(ax: Any, bars: pd.DataFrame, low: int, high: int) -> None:
    """Contract prices. Candles while they are readable, then a line, broken at rolls."""
    part = bars.iloc[low:high]
    xs = np.arange(low, high)
    if len(part) > 400:
        ax.plot(xs, part.close.where(~part.roll.astype(bool)), color=MUTED, linewidth=1.1)
        return
    up = (part.close >= part.open).to_numpy()
    ax.vlines(xs, part.low, part.high, color=MUTED, linewidth=0.8)
    for mask, fill in ((up, MUTED), (~up, CARD)):
        body = part.loc[mask]
        ax.bar(
            xs[mask],
            (body.close - body.open).abs(),
            bottom=body[["open", "close"]].min(axis=1),
            width=0.7,
            color=fill,
            edgecolor=MUTED,
            linewidth=0.8,
        )


def path_chart(v: View, t: pd.DataFrame, page: str) -> bytes:
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    bars = v.bars[str(t.ticker.iloc[0])]
    begin = pd.DatetimeIndex(bars.begin)
    x0, x1 = (begin.searchsorted(pd.DatetimeIndex(t[k])) for k in ("entry", "exit"))
    p0, p1 = t.entry_price.to_numpy(float), t.exit_price.to_numpy(float)
    pad = max(5, int((x1.max() - x0.min()) * 0.02))
    low, high = max(0, int(x0.min()) - pad), min(len(bars), int(x1.max()) + pad + 1)

    with rc_context(RC):
        fig = Figure(figsize=(20, 12))
        title = f"{v.card['folder']} · {t.ticker.iloc[0]} · {t.period.iloc[0]} · сделки {page}"
        fig.text(0.5, 0.977, _short(title, 90), ha="center", va="top", fontsize=24, weight="bold")
        fig.text(
            0.5,
            0.932,
            "▲ покупка (Long), ▼ продажа (Short). Линия ведёт от входа к выходу: "
            "синяя — прибыль, красная — убыток. Число — номер сделки в списке",
            ha="center",
            va="top",
            fontsize=12.5,
            color=INK2,
        )
        _card(fig, 0.3, 4.4, 19.4, 6.3, "Где система входила и выходила", "цена контракта")
        ax = _plot(fig, 1.4, 5.0, 18.0, 4.7, "path")
        _draw_prices(ax, bars, low, high)
        won = t.pnl.to_numpy() > 0
        for i in range(len(t)):
            color = BLUE if won[i] else LOSS
            ax.plot([x0[i], x1[i]], [p0[i], p1[i]], color=color, linewidth=2.4)
        for side, marker in (("Long", "^"), ("Short", "v")):
            m = (t.side == side).to_numpy()
            colors = np.where(won[m], BLUE, LOSS)
            ax.scatter(x0[m], p0[m], marker=marker, s=75, c=colors, edgecolor=INK, lw=0.6, zorder=3)
        if len(t) <= 60:
            for i, number in enumerate(t.index):
                below = t.side.iloc[i] == "Long"
                ax.annotate(
                    str(number),
                    (x0[i], p0[i]),
                    (0, -15 if below else 9),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                    color=INK,
                )
        ax.set_xlim(low, max(high, low + 2))
        # Candle bodies would otherwise pin the lower limit and cut the wicks.
        ax.use_sticky_edges = False
        ax.margins(y=0.09)
        ax.autoscale_view(scalex=False)
        # Bars are evenly spaced, so nights and weekends take no room.
        ticks = np.unique(np.linspace(low, high - 1, 9).astype(int))
        shown = begin[ticks]
        form = "%d.%m.%y" if shown[-1] - shown[0] > pd.Timedelta(days=60) else "%d.%m %H:%M"
        ax.set_xticks(ticks, list(shown.strftime(form)))
        _card(fig, 0.3, 0.5, 19.4, 3.7, "Результат каждой сделки", v.card["unit"])
        ax = _plot(fig, 1.4, 1.0, 18.0, 2.2, "pnl")
        _bars(ax, range(len(t)), t.pnl, 0.75)
        step = len(t) // 45 + 1
        ax.set_xticks(range(0, len(t), step), [str(i) for i in t.index[::step]], fontsize=9)
        ax.set_xlim(-0.7, len(t) - 0.3)
        fig.text(0.3 / 20, 0.01, FOOTER, fontsize=9.5, color=MUTED)
        return _png(fig)


def _note(leg: Any) -> str:
    notes = ["начало после смены контракта"] * bool(leg.roll_in)
    notes += ["смена контракта"] * bool(leg.roll_out) + ["не закрыта"] * (not leg.closed)
    return ", ".join(notes)


def write_pages(v: View, folder: Path, stem: str) -> dict[str, Any]:
    """Replace this study's pages. Returns the index stored in the public card."""
    target = folder / FOLDER
    target.mkdir(parents=True, exist_ok=True)
    for old in target.iterdir():
        if re.fullmatch(re.escape(stem) + r"(_p\d{2,}\.(md|png)|\.csv)", old.name):
            old.unlink()
    parts = chunks(v)
    v.journal().rename_axis("id").to_csv(target / (stem + ".csv"), encoding="utf-8-sig")
    pages = []
    names = [f"{stem}_p{i:02d}" for i in range(1, len(parts) + 1)]
    for i, (name, t) in enumerate(zip(names, parts, strict=True)):
        label = f"№ {t.index[0]}–{t.index[-1]}"
        (target / (name + ".png")).write_bytes(path_chart(v, t, label))
        nav = [f"[← Страница стратегии](../README.md#{stem.lower().replace('.', '')})"]
        nav += [f"[← Предыдущие]({quote(names[i - 1])}.md)"] if i else []
        nav += [f"[Следующие →]({quote(names[i + 1])}.md)"] if i + 1 < len(names) else []
        rows = [
            f"| {n} | {r.secid} | {'▲' if r.side == 'Long' else '▼'} {r.side} | "
            f"{r.entry:%Y-%m-%d %H:%M} | {r.entry_price:g} | {r.exit:%Y-%m-%d %H:%M} | "
            f"{r.exit_price:g} | {r.bars} | "
            f"{'⬜' if abs(r.pnl) < 0.005 else '🟦' if r.pnl > 0 else '🟥'} {num(float(r.pnl))} | {num(float(r.total))} | "
            f"{num(float(r.mae))} | {num(float(r.mfe))} | {_note(r)} |"
            for n, r in zip(t.index, t.itertuples(), strict=True)
        ]
        text = [
            f"# {folder.name} · {stem} · сделки {label}",
            "",
            f"Страница {i + 1} из {len(names)}. {' · '.join(nav)}",
            "",
            f"**{t.ticker.iloc[0]}, {t.period.iloc[0]}.** Сделок {len(t)}, прибыльных "
            f"{int((t.pnl > 0).sum())}, результат {num(float(t.pnl.sum()))} {v.card['unit']}"
            f"{'' if v.mode == 'net' else ' до издержек'}.",
            "",
            f"![Сделки {label} на графике цены]({quote(name)}.png)",
            "",
            "**Как читать.** Найдите номер на графике и тот же номер в таблице. "
            "Синяя линия — сделка заработала, красная — потеряла. "
            "«Худший момент» показывает, сколько сделка теряла по пути, «лучший» — сколько "
            "была в плюсе. Время московское. "
            f"[Все сделки в CSV для Excel]({quote(stem)}.csv).",
            "",
            "| № | Контракт | Сторона | Вход | Цена входа | Выход | Цена выхода | Баров | Результат | Накоплено | "
            "Худший момент | Лучший момент | Примечание |",
            "| " + " | ".join(["---"] * 13) + " |",
            *rows,
            "",
            " · ".join(nav),
            "",
        ]
        (target / (name + ".md")).write_text("\n".join(text), encoding="utf-8")
        pages.append(
            dict(
                file=name + ".md",
                period=str(t.period.iloc[0]),
                ticker=str(t.ticker.iloc[0]),
                first_id=int(t.index[0]),
                last_id=int(t.index[-1]),
                start=f"{t.entry.iloc[0]:%Y-%m-%d}",
                end=f"{t.exit.iloc[-1]:%Y-%m-%d}",
                n=len(t),
                wins=int((t.pnl > 0).sum()),
                pnl=float(t.pnl.sum()),
            )
        )
    located = {n: name + ".md" for name, t in zip(names, parts, strict=True) for n in t.index}
    x = v.journal()
    x = x.loc[(x.period == "IS") & x.closed.eq(True)]
    ranked = x.sort_values("pnl")

    def entry(frame: pd.DataFrame) -> list[dict[str, Any]]:
        return [
            dict(id=int(n), pnl=float(r.pnl), side=str(r.side), start=f"{r.entry:%Y-%m-%d %H:%M}")
            | dict(file=located[n])
            for n, r in zip(frame.index, frame.itertuples(), strict=True)
        ]

    run = v.anatomy["streaks"][:1]
    return dict(
        csv=stem + ".csv",
        legs=len(v.journal()),
        pages=pages,
        worst=entry(ranked.loc[ranked.pnl < 0].head(3)),
        best=entry(ranked.loc[ranked.pnl > 0].tail(3).iloc[::-1]),
        streak=[s | {"file": located[s["first_id"]]} for s in run],
        mean_win=float(x.pnl[x.pnl > 0].mean()) if (x.pnl > 0).any() else None,
        mean_loss=float(x.pnl[x.pnl < 0].mean()) if (x.pnl < 0).any() else None,
        p_holm=min((f["p_holm"] for f in v.anatomy["factors"]), default=None),
    )
