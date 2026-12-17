from __future__ import annotations

import pandas as pd

from fw.core import Query


def continuous(q: Query, raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Forward ratio-link at simultaneous tradable opens. Never revise older signals."""
    bars = raw.loc[raw.ticker == ticker].copy()
    if bars.empty:
        raise ValueError(f"Нет баров {ticker}")
    if q.automatic:
        selected = bars.loc[bars.active].set_index("end").sort_index()
    else:
        chain = q.chains.get(ticker, {q.start: ticker})
        active = pd.Series(chain).sort_index().reindex(bars.begin.dt.date, method="ffill")
        selected = bars.loc[bars.secid == active.to_numpy()].set_index("end").sort_index()
    if selected.empty or selected.index.has_duplicates:
        raise ValueError("Не удалось определить однозначную цепочку контрактов")
    prev = selected.secid.shift()
    roll = prev.notna() & prev.ne(selected.secid)
    selected["roll"] = roll
    selected["old_open"] = selected.open.astype(float)
    terms = ["minstep", "stepprice", "lotvolume", "volume"] if q.automatic else ["volume"]
    for field in terms:
        selected["old_" + field] = selected[field].astype(float)
    if roll.any():
        prev_open = bars.set_index(["begin", "secid"]).open
        if prev_open.index.has_duplicates:
            raise ValueError("Повторная цена открытия контракта")
        keys = pd.MultiIndex.from_arrays([selected.begin[roll], prev[roll]])
        old = prev_open.reindex(keys)
        if old.isna().any() or (old <= 0).any() or (selected.open[roll] <= 0).any():
            raise ValueError("Для ролла нужны одновременные положительные цены двух серий")
        selected.loc[roll, "old_open"] = old.to_numpy()
        for field in terms:
            vals = bars.set_index(["begin", "secid"])[field].reindex(keys)
            selected.loc[roll, "old_" + field] = vals.to_numpy()
    factor = (selected.old_open / selected.open).where(roll, 1.0).cumprod()
    for col in ("open", "high", "low", "close"):
        selected["signal_" + col] = selected[col] * factor
    return selected


def views(
    q: Query,
    raw: pd.DataFrame,
    higher: tuple[str, ...],
    *,
    signal_prices: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    out = {}
    for ticker in q.tickers:
        bars = continuous(q, raw, ticker)
        data = bars[["signal_open", "signal_high", "signal_low", "signal_close", "volume"]].copy()
        data.columns = ["open", "high", "low", "close", "volume"]
        if signal_prices and ticker in signal_prices:
            changed = signal_prices[ticker]
            cols = ["open", "high", "low", "close"]
            if (
                changed.index.has_duplicates
                or not changed.index.isin(data.index).all()
                or changed[cols].isna().any().any()
            ):
                raise ValueError("Неверные цены стресс-сценария")
            data = data.astype(dict.fromkeys(cols, "float64"))
            data.loc[changed.index, cols] = changed[cols]
        for tf in higher:
            freq = {"1M": "MS", "1Q": "QS", "1W": "W-MON"}.get(tf, tf)
            res = data.resample(freq, label="right", closed="left").agg(
                {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
            )
            data = data.join(res.dropna().reindex(data.index, method="ffill").add_prefix(tf + "_"))
        out[ticker] = data
    return out
