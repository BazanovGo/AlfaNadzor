"""What separates winning and losing positions on IS. Material for filters, never a verdict.

Entry features use bars and results known when the signal was formed. OOS is never analysed,
otherwise a filter would be fitted to the sample kept for its check.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

WINDOW = 20
MIN_POSITIONS = 30
MIN_GROUP = 5
FACTORS = {
    "side": "Направление",
    "time": "Время входа, Москва",
    "weekday": "День недели",
    "previous": "Прошлая закрытая сделка",
    "streak": "Убытков подряд до входа",
    "volatility": f"Волатильность за {WINDOW} баров",
    "trend": f"Движение за {WINDOW} баров",
    "volume": f"Объём к среднему за {WINDOW} баров",
}
DAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]


def positions(trades: pd.DataFrame) -> pd.DataFrame:
    """Join roll legs of one exposure, drop unfinished ones. id is the first leg's number."""
    columns = ["id", "ticker", "side", "entry", "exit", "closed", "bars", "hours"]
    columns += ["mae", "mfe", "cost", "pnl"]
    rows: list[dict[str, Any]] = []
    for _, group in trades.sort_values(["ticker", "entry"], kind="stable").groupby("ticker"):
        prev = None
        for i, leg in zip(group.index, group.itertuples(), strict=True):
            if prev is not None and prev.roll_out and leg.roll_in and prev.side == leg.side:
                row = rows[-1]
                row["mae"] = min(row["mae"], row["pnl"] + leg.mae)
                row["mfe"] = max(row["mfe"], row["pnl"] + leg.mfe)
                for key in ("pnl", "cost", "bars", "hours"):
                    row[key] += getattr(leg, key)
                row.update(exit=leg.exit, closed=leg.closed)
            else:
                rows.append({"id": i} | {k: getattr(leg, k) for k in columns[1:]})
            prev = leg
    frame = pd.DataFrame(rows, columns=columns)
    return frame.loc[frame.closed.eq(True)].reset_index(drop=True)


def _terciles(x: pd.Series) -> pd.Series:
    """Bounds are printed, so a filter can reuse them. They come from IS as a whole."""
    known = x.dropna()
    if known.nunique() < 3:
        return pd.Series(None, index=x.index, dtype=object)
    low, high = known.quantile([1 / 3, 2 / 3])
    if low >= high:
        return pd.Series(None, index=x.index, dtype=object)
    names = [f"1. до {low:.3g}", f"2. {low:.3g}–{high:.3g}", f"3. от {high:.3g}"]
    label = np.select([x <= low, x <= high], names[:2], default=names[2])
    return pd.Series(label, index=x.index, dtype=object).where(x.notna(), None)


def features(p: pd.DataFrame, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = p.copy()
    for name in ("volatility", "trend", "volume"):
        out[name] = np.nan
    out["previous"] = pd.Series(None, index=p.index, dtype=object)
    out["streak"] = pd.Series(None, index=p.index, dtype=object)
    for ticker, g in p.groupby("ticker"):
        b = bars[str(ticker)]
        # The signal is formed at the close of the last bar before the entry open.
        last = b.index.searchsorted(pd.DatetimeIndex(g.entry), side="left") - 1
        decision = b.index[np.maximum(last, 0)]
        close = b.signal_close.astype(float)
        table = pd.DataFrame(
            {
                "volatility": close.pct_change(fill_method=None).rolling(WINDOW).std() * 100,
                "trend": close.pct_change(WINDOW, fill_method=None),
                "volume": b.volume / b.volume.rolling(WINDOW).mean(),
            }
        )
        for name in table:
            out.loc[g.index, name] = np.where(last >= 0, table[name].to_numpy()[last], np.nan)
        # In a reversal the previous exit shares this open, so its result is not known yet.
        done = g.sort_values("exit")
        known = pd.DatetimeIndex(done.exit).searchsorted(decision, side="right")
        run, runs = 0, [0]
        for value in done.pnl:
            run = run + 1 if value <= 0 else 0
            runs.append(run)
        for i, n in zip(g.index, known, strict=True):
            if n:
                out.at[i, "previous"] = "прибыль" if done.pnl.iloc[n - 1] > 0 else "убыток"
                out.at[i, "streak"] = "3 и больше" if runs[n] >= 3 else str(runs[n])
    entry = pd.to_datetime(out.entry).dt.tz_convert("Europe/Moscow")
    out["time"] = pd.cut(
        entry.dt.hour,
        [-1, 9, 13, 18, 24],
        labels=["до 10", "10–14", "14–19", "после 19"],
    ).astype(object)
    out["weekday"] = [f"{d + 1}. {DAYS[d]}" for d in entry.dt.weekday]
    direction = np.sign(out.trend) * np.where(out.side == "Long", 1, -1)
    out["trend"] = direction.map({1.0: "по движению", -1.0: "против движения"}).astype(object)
    for name in ("volatility", "volume"):
        out[name] = _terciles(out[name])
    return out


def _spread(codes: np.ndarray, x: np.ndarray, size: np.ndarray) -> float:
    return float((np.bincount(codes, x, len(size)) ** 2 / size).sum())


def factor_table(f: pd.DataFrame, seed: int, draws: int) -> list[dict[str, Any]]:
    """Group results and a permutation test of equal means, Holm over all factors."""
    rng = np.random.default_rng(seed)
    total = float(f.pnl.sum())
    found: list[dict[str, Any]] = []
    for key, title in FACTORS.items():
        x = f.loc[f[key].notna(), [key, "pnl"]]
        sizes = x.groupby(key).size()
        x = x.loc[x[key].isin(sizes.index[sizes >= MIN_GROUP])]
        if x[key].nunique() < 2 or len(x) < MIN_POSITIONS or np.ptp(x.pnl) == 0:
            continue
        codes, names = pd.factorize(x[key], sort=True)
        pnl = x.pnl.to_numpy(float)
        size = np.bincount(codes)
        actual = _spread(codes, pnl, size)
        hits = sum(
            _spread(codes, rng.permutation(pnl), size) >= actual - 1e-12 for _ in range(draws)
        )
        groups = []
        for code, name in enumerate(names):
            part = pnl[codes == code]
            loss = -part[part < 0].sum()
            groups.append(
                dict(
                    group=str(name),
                    n=len(part),
                    pnl=float(part.sum()),
                    mean=float(part.mean()),
                    win_rate=float((part > 0).mean()),
                    profit_factor=float(part[part > 0].sum() / loss) if loss else None,
                    rest=total - float(part.sum()),
                )
            )
        found.append(dict(key=key, title=title, p=(hits + 1) / (draws + 1), groups=groups))
    ceiling = 0.0
    for i, row in enumerate(sorted(found, key=lambda r: r["p"])):
        ceiling = max(ceiling, min(1.0, row["p"] * (len(found) - i)))
        row["p_holm"] = ceiling
    return found


def streaks(p: pd.DataFrame, limit: int = 10) -> list[dict[str, Any]]:
    """Losing runs of two and more, the most expensive first."""
    rows: list[dict[str, Any]] = []
    for ticker, g in p.sort_values("exit", kind="stable").groupby("ticker"):
        lost = g.pnl <= 0
        for _, run in g.loc[lost].groupby((~lost).cumsum()[lost]):
            if len(run) > 1:
                rows.append(
                    dict(
                        ticker=str(ticker),
                        n=len(run),
                        pnl=float(run.pnl.sum()),
                        start=str(run.entry.iloc[0]),
                        end=str(run.exit.iloc[-1]),
                        first_id=int(run.id.iloc[0]),
                        last_id=int(run.id.iloc[-1]),
                    )
                )
    return sorted(rows, key=lambda r: r["pnl"])[:limit]


def contrast(p: pd.DataFrame) -> dict[str, Any]:
    """Known only after entry. Useful for exits, invalid as an entry filter."""
    result: dict[str, Any] = {}
    for name, part in (("Прибыльные", p.loc[p.pnl > 0]), ("Убыточные", p.loc[p.pnl <= 0])):
        result[name] = dict(n=len(part), pnl=float(part.pnl.sum()))
        for key in ("pnl", "hours", "bars", "mae", "mfe"):
            result[name]["median_" + key] = float(part[key].median()) if len(part) else None
    return result


def questions(
    r: dict[str, Any], unit: str, gross: float | None, net: float | None, oos_opened: bool
) -> list[dict[str, Any]]:
    """Decisions for the researcher. The framework never applies a filter itself."""

    def money(x: float) -> str:
        return f"{x:,.2f}".replace(",", " ") + " " + unit

    asked: list[dict[str, Any]] = []

    def ask(topic: str, data: str, question: str, *options: str) -> None:
        asked.append(dict(topic=topic, data=data, question=question, options=list(options)))

    if r["positions"] < MIN_POSITIONS:
        ask(
            "Объём данных",
            f"Закрытых позиций {r['positions']}, для сравнения групп нужно не меньше {MIN_POSITIONS}.",
            "Как получить больше сделок?",
            "Расширить период IS",
            "Добавить инструменты",
            "Разобрать имеющиеся сделки вручную",
        )
    groups = [(f, g) for f in r["factors"] for g in f["groups"]]

    def describe(f: dict[str, Any], g: dict[str, Any]) -> str:
        return (
            f"{f['title']}: {g['group']}. Сделок {g['n']}, P&L {money(g['pnl'])}, "
            f"прибыльных {g['win_rate']:.0%}. Остальные сделки дали {money(g['rest'])}. "
            f"p с поправкой Холма {f['p_holm']:.3f}."
        )

    seen: set[str] = set()
    same: set[tuple[int, float]] = set()
    for f, g in sorted(groups, key=lambda x: x[1]["pnl"]):
        if g["pnl"] >= 0 or len(seen) == 2:
            break
        # Two factors can select the same positions, e.g. a previous win and a zero losing streak.
        rows = (g["n"], round(g["pnl"], 6))
        if f["key"] not in seen and rows not in same:
            seen.add(f["key"])
            same.add(rows)
            ask(
                "Убыточные сделки",
                describe(f, g),
                "Проверить фильтр, который ограничит такие входы?",
                "Проверить отдельным расчётом на IS",
                "Сначала посмотреть эти сделки на свечах",
                "Не ограничивать",
            )
    best = max(groups, key=lambda x: x[1]["mean"], default=None)
    if best and best[1]["pnl"] > 0:
        ask(
            "Прибыльные сделки",
            describe(*best),
            "Развивать стратегию вокруг этих условий?",
            "Проверить вход только при этих условиях на IS",
            "Искать дополнительные признаки этой группы",
            "Оставить как наблюдение",
        )
    if r["streaks"]:
        s = r["streaks"][0]
        ask(
            "Серии убытков",
            f"{s['ticker']}: убытков подряд {s['n']}, P&L {money(s['pnl'])}, "
            f"ID сделок {s['first_id']}–{s['last_id']}, {s['start'][:16]} — {s['end'][:16]}.",
            "Что сделать с такими сериями?",
            "Разобрать серию на свечах",
            "Проверить паузу после нескольких убытков",
            "Проверить фильтр рыночного режима",
        )
    if r["losers_once_ahead"]:
        ask(
            "Выход из позиции",
            f"{r['losers_once_ahead']:.0%} убыточных сделок были в прибыли не меньше своего "
            "итогового убытка.",
            "Менять правило выхода?",
            "Проверить перенос в безубыток или трейлинг",
            "Проверить фиксацию прибыли",
            "Оставить выход",
        )
    if gross is not None and net is not None and gross > 0 >= net:
        ask(
            "Издержки",
            f"P&L до издержек {money(gross)}, после {money(net)}.",
            "Как уменьшить влияние издержек?",
            "Сократить число сделок фильтром",
            "Перейти на старший интервал",
            "Уточнить модель издержек",
        )
    ask(
        "Следующий шаг",
        "OOS уже открыт. Фильтр, придуманный после этого, требует нового нетронутого периода."
        if oos_opened
        else "OOS закрыт. Фильтры выбираются на IS, каждый вариант увеличивает число испытаний.",
        "Что делать дальше?",
        "Продолжить поиск закономерностей",
        "Добавить согласованный фильтр и повторить расчёт на IS",
        "Выделить новый период для проверки" if oos_opened else "Согласовать сетку параметров",
        "Провести формальную оценку",
    )
    return asked


def study_trades(
    trades: pd.DataFrame,
    bars: dict[str, pd.DataFrame],
    *,
    seed: int,
    draws: int,
    unit: str,
    gross: float | None = None,
    net: float | None = None,
    oos_opened: bool = False,
) -> dict[str, Any]:
    if not trades.period.eq("IS").all():
        raise ValueError("Закономерности ищутся только на IS")
    p = positions(trades)
    losers = p.loc[p.pnl < 0]
    result: dict[str, Any] = dict(
        sample="IS",
        exploratory=True,
        positions=len(p),
        draws=draws,
        factors=factor_table(features(p, bars), seed, draws) if len(p) >= MIN_POSITIONS else [],
        streaks=streaks(p),
        contrast=contrast(p),
        losers_once_ahead=float((losers.mfe >= -losers.pnl).mean()) if len(losers) else 0.0,
    )
    result["questions"] = questions(result, unit, gross, net, oos_opened)
    return result
