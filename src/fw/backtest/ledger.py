from typing import Any

import numpy as np
import pandas as pd

COLUMNS = [
    "ticker",
    "secid",
    "side",
    "entry",
    "exit",
    "entry_price",
    "exit_price",
    "closed",
    "roll_in",
    "roll_out",
    "bars",
    "hours",
    "mae",
    "mfe",
    "cost",
    "pnl",
]


def round_trips(
    piece: pd.DataFrame,
    block: pd.DataFrame,
    leg: pd.Series,
    price: pd.Series,
    multiplier: pd.Series,
    costs: pd.Series,
) -> list[dict[str, Any]]:
    rows = []
    changes = np.flatnonzero(leg.diff().fillna(leg.iloc[0]).to_numpy())
    pieces = np.append(changes, len(block))
    for a, b in zip(pieces[:-1], pieces[1:], strict=True):
        side = leg.iloc[a]
        if side == 0:
            continue
        closed = b < len(block)
        start = block.begin.iloc[a]
        end = block.begin.iloc[b] if closed else block.index[-1]
        entry_px = price.iloc[a]
        exit_px = price.iloc[b] if closed else block.close.iloc[-1]
        first_cost = costs.iloc[a] / (2 if a and leg.iloc[a - 1] else 1)
        last_cost = costs.iloc[b] / (2 if leg.iloc[b] else 1) if closed else 0.0
        part = block.iloc[a:b]
        prev = part.close.shift().fillna(entry_px)
        scale = multiplier.iloc[a:b] * side
        moves = ((part.close - prev) * scale).cumsum()
        base = moves.shift(fill_value=0) - first_cost
        exc = pd.concat([base + (part.low - prev) * scale, base + (part.high - prev) * scale])
        pnl = moves.iloc[-1] - first_cost - last_cost
        if closed:
            pnl += (exit_px - part.close.iloc[-1]) * side * multiplier.iloc[b]
        rows.append(
            dict(
                ticker=piece.ticker.iloc[0],
                secid=piece.secid.iloc[0],
                side="Long" if side > 0 else "Short",
                entry=start,
                exit=end,
                entry_price=entry_px,
                exit_price=exit_px,
                closed=closed,
                roll_in=bool(a == 0 and piece.roll.iloc[0]),
                roll_out=bool(closed and b == len(piece)),
                bars=b - a,
                hours=(end - start).total_seconds() / 3600,
                mae=min(0.0, exc.min(), pnl),
                mfe=max(0.0, exc.max(), pnl),
                cost=first_cost + last_cost,
                pnl=pnl,
            )
        )
    return rows
