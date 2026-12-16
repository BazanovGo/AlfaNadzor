from __future__ import annotations

import math

import numpy as np
from scipy.stats import kurtosis, norm, skew


def sharpe(r: np.ndarray) -> float:
    sd = np.std(r, ddof=1) if len(r) > 1 else 0.0
    return float(np.mean(r) / sd) if sd > 0 else 0.0


def adjusted(
    r: np.ndarray, trials: int, variance: float, draws: int, seed: int
) -> dict[str, float]:
    """One-sided block sign randomization, Bonferroni FWER, deflated per-bar SR."""
    if trials < 1 or draws < 1 or not np.isfinite(r).all():
        raise ValueError("Неверное число испытаний или доходности")
    n = len(r)
    if n < 8 or not r.std():
        return dict(dsr=0.0, p_raw=1.0, p_adjusted=1.0)
    sr = sharpe(r)
    if trials == 1:
        benchmark = 0.0
    else:
        from vectorbt.returns.metrics import approx_exp_max_sharpe

        benchmark = approx_exp_max_sharpe(0, max(variance, 1 / (n - 1)), trials)
    denom = 1 - skew(r) * sr + (kurtosis(r, fisher=False) - 1) * sr**2 / 4
    dsr = float(norm.cdf((sr - benchmark) * math.sqrt((n - 1) / denom))) if denom > 0 else 0.0
    size = max(1, round(n ** (1 / 3)))
    blocks = np.add.reduceat(r, np.arange(0, n, size))
    rng = np.random.default_rng(seed)
    larger = 0
    for start in range(0, draws, 128):
        signs = 2 * rng.integers(2, size=(min(128, draws - start), len(blocks)), dtype=np.int8) - 1
        larger += int(np.count_nonzero(signs @ blocks >= blocks.sum() - 1e-14))
    p = (larger + 1) / (draws + 1)
    return dict(dsr=dsr, p_raw=p, p_adjusted=min(1.0, p * trials))


def significant(test: dict[str, float], alpha: float, minimum: float) -> bool:
    return test["p_adjusted"] <= alpha and test["dsr"] >= minimum
