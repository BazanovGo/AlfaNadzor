from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from fw.backtest import execute
from fw.core import Query
from fw.core.config import Instrument
from fw.core.statistics import adjusted, significant
from fw.data.series import continuous
from fw.strategies import LookAhead, Targets, Views, checked


def _leak(data: Views, params: dict[str, Any]) -> Targets:
    return {k: np.sign(v.close.shift(-1) - v.close).fillna(0) for k, v in data.items()}


def controls(
    query: Query, raw: pd.DataFrame, seed: int, quick: bool = False, family: int = 1
) -> dict[str, Any]:
    """family is the number of series checked together, it corrects the false alarm rate."""
    if query.source != "algopack":
        raise ValueError("Для controls нужен кэш AlgoPack")
    verdicts: dict[str, Any] = {}
    for ticker in query.tickers:
        bars = continuous(query, raw, ticker)
        if quick:
            bars = bars.iloc[:2048]
        status = statistical_checks(bars.signal_close, ticker, seed, quick, family)
        verdicts[ticker] = status
        if "reason" in status:
            continue
        execution_ok = True
        if query.automatic:
            # Exercise the actual order engine and both legs of a historical roll.
            spec = Instrument(commission=0, slippage_ticks=1)
            target = pd.Series(1, index=bars.index)
            if bars.minstep.isna().all():
                # No archived tick size. Check fills and rolls in points before costs.
                # The RUB engine keeps rejecting such a series.
                gross, ledger = execute(bars, target, spec, False, seed, points=True)
                mirror, _ = execute(bars, -target, spec, False, seed, points=True)
                costs_ok = bool(np.isclose(gross.sum(), -mirror.sum(), atol=1e-7))
                status["execution_unit"] = "points_before_costs"
            else:
                gross, ledger = execute(bars, target, spec, False, seed)
                net, _ = execute(bars, target, spec, True, seed)
                costs_ok = bool(gross.sum() > net.sum())
                status["execution_unit"] = "RUB"
            execution_ok = bool(
                len(ledger) and ledger.entry.iloc[0] == bars.begin.iloc[1] and costs_ok
            )
        status["execution_ok"] = execution_ok if query.automatic else None
        status["passed"] = bool(status["passed"] and execution_ok)
    return dict(
        passed=all(v["passed"] for v in verdicts.values()),
        details=verdicts,
        seed=seed,
        quick=quick,
        family=family,
        source=query.source,
    )


def statistical_checks(
    close: pd.Series, ticker: str, seed: int, quick: bool = False, family: int = 1
) -> dict[str, Any]:
    changes = close.pct_change(fill_method=None).dropna().to_numpy()
    if len(changes) < 128 or np.count_nonzero(changes) < 32:
        return dict(passed=False, reason="Мало изменений цены для контроля")
    rng = np.random.default_rng(seed)
    # Permute the observed returns only. Positive control deliberately pairs
    # the direction label with its own move. Neither is a trading signal.
    noise = rng.permutation(changes)
    null = np.sign(noise[:-1]) * noise[1:]
    oracle = np.sign(changes) * changes
    draws = 199 if quick else 1999
    # The noise test is repeated on every series, so its alarm needs the common correction and
    # enough permutations to reach it. The sensitivity test keeps the threshold of one series.
    trials = 2 * family
    tests = [
        adjusted(null, trials, 0.0, max(draws, math.ceil(trials / 0.05) + 1), seed),
        adjusted(oracle, 2, 0.0, draws, seed),
    ]
    caught = False
    # Find at least one real move in the diagnostic window.
    pos = int(np.flatnonzero(changes)[0])
    probe = close.iloc[max(0, pos - 1) : pos + 3].to_frame("close")
    try:
        checked(_leak, {ticker: probe}, {})
    except LookAhead:
        caught = True
    random_hit, effect_hit = [significant(t, 0.05, 0.95) for t in tests]
    return dict(
        passed=bool(not random_hit and effect_hit and caught),
        null_test=tests[0],
        effect_test=tests[1],
        lookahead_caught=caught,
        observations=len(changes),
        null_verdict="STRONG" if random_hit else "WEAK",
    )
