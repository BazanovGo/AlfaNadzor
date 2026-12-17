"""Exploratory dependence tests on chronological, completed positions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def positions(ledger: pd.DataFrame) -> pd.DataFrame:
    """Combine roll legs of the same exposure, never opposing sides or different instruments."""
    columns = ["ticker", "side", "entry", "exit", "pnl"]
    if ledger.empty:
        return pd.DataFrame(columns=columns)
    x = ledger.copy()
    if "pnl" not in x and "gross_points" in x:
        x["pnl"] = x.gross_points
    if missing := set(columns + ["closed"]) - set(x):
        raise ValueError(f"Журнал без полей {sorted(missing)}")
    for flag in ("roll_in", "roll_out", "closed"):
        if flag not in x:
            x[flag] = False
        if not pd.api.types.is_bool_dtype(x[flag]):
            raise ValueError(f"Ожидается логическое поле {flag}")
    for col in ("entry", "exit"):
        x[col] = pd.to_datetime(x[col], utc=True)
    if x[columns].isna().any().any() or not np.isfinite(x.pnl).all() or (x.exit < x.entry).any():
        raise ValueError("Некорректная запись журнала")
    rows = []
    for _, group in x.sort_values(["ticker", "entry", "exit"]).groupby("ticker"):
        prev = None
        for leg in group.itertuples():
            if prev is not None and (not prev.closed or prev.exit > leg.entry):
                raise ValueError("Пересекающиеся позиции одного инструмента")
            if prev is not None and prev.roll_out and leg.roll_in and prev.side == leg.side:
                rows[-1]["exit"] = leg.exit
                rows[-1]["pnl"] += leg.pnl
            else:
                rows.append({k: getattr(leg, k) for k in columns})
            if not leg.closed:
                rows.pop()
            prev = leg
    return pd.DataFrame(rows, columns=columns).sort_values("exit", kind="stable")


def vince_z(pnl: np.ndarray) -> float | None:
    wins = pnl > 0
    n = len(pnl)
    x = 2 * int(wins.sum()) * int(n - wins.sum())
    if n < 30 or x <= n:
        return None
    r = 1 + int(np.count_nonzero(wins[1:] != wins[:-1]))
    return float((n * (r - 0.5) - x) / np.sqrt(x * (x - n) / (n - 1)))


def corr(x: np.ndarray, k: int) -> float:
    a = x[:-k] - x[:-k].mean()
    b = x[k:] - x[k:].mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom > 0 else np.nan


def _statistics(x: np.ndarray, ranks: np.ndarray, lags: int) -> dict[str, float]:
    win = x > 0
    signs = np.concatenate(([-1], np.flatnonzero(win), [len(x)]))
    return {
        "vince_pearson_lag1": corr(x, 1),
        "runs": float(1 + np.count_nonzero(win[1:] != win[:-1])),
        "spearman_lag1": corr(ranks, 1),
        "absolute_pnl_lag1": corr(np.abs(x), 1),
        "longest_loss_streak": float(np.diff(signs).max() - 1),
        **{f"pearson_lag{k}": corr(x, k) for k in range(2, lags + 1)},
    }


def scan(
    ledger: pd.DataFrame, *, seed: int, draws: int, lags: int = 5, alpha: float = 0.05
) -> dict[str, Any]:
    if draws < 99 or not 1 <= lags <= 20 or not 0 < alpha < 1:
        raise ValueError("Проверьте draws, lags и alpha")
    complete = positions(ledger)
    rng = np.random.default_rng(seed)
    reports = []
    tests = []
    for ticker, group in complete.groupby("ticker"):
        x = group.pnl.to_numpy(float)
        n = len(x)
        row: dict[str, Any] = dict(ticker=ticker, n=n, tests={})
        reports.append(row)
        if n < 30 or np.ptp(x) == 0:
            row["unavailable"] = "Нужно ≥30 завершённых позиций с различными результатами"
            continue
        ranks = rankdata(x)
        values = _statistics(x, ranks, lags)
        wins = int((x > 0).sum())
        expected = 1 + 2 * wins * (n - wins) / n
        z = vince_z(x)
        row.update(wins=wins, losses_including_zero=n - wins, vince_z=z, expected_runs=expected)
        if z is None:
            values["runs"] = np.nan
        counts = dict.fromkeys(values, 0)
        for _ in range(draws):
            order = rng.permutation(n)
            perm = _statistics(x[order], ranks[order], lags)
            for name, v in values.items():
                center = expected if name == "runs" else 0
                if (
                    not np.isfinite(perm[name])
                    or abs(perm[name] - center) >= abs(v - center) - 1e-12
                ):
                    counts[name] += 1
        for name, value in values.items():
            if not np.isfinite(value) or (wins in (0, n) and name == "longest_loss_streak"):
                row["tests"][name] = None
                continue
            test = dict(value=value, p=(counts[name] + 1) / (draws + 1))
            tests.append(test)
            row["tests"][name] = test
    # One family across all instruments and lags in this request.
    ceiling = 0.0
    for i, test in enumerate(sorted(tests, key=lambda t: t["p"])):
        ceiling = max(ceiling, min(1.0, test["p"] * (len(tests) - i)))
        test["p_holm"] = ceiling
        test["discovery"] = bool(ceiling <= alpha)
    return dict(
        exploratory=True,
        seed=seed,
        draws=draws,
        alpha=alpha,
        lags=lags,
        positions=len(complete),
        tested=len(tests),
        discoveries=sum(bool(t["discovery"]) for t in tests),
        instruments=reports,
    )
