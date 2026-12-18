import math
from typing import Any

import numpy as np


def monte_carlo(x: np.ndarray, draws: int, seed: int, block: int) -> dict[str, Any]:
    """Circular block bootstrap of observed returns; no invented price process."""
    if not 1 <= block < len(x) or draws < 99:
        raise ValueError("Недостаточный размер выборки или число повторов")
    rng = np.random.default_rng(seed)
    sums = []
    dds = []
    for _ in range(draws):
        start = rng.integers(len(x), size=math.ceil(len(x) / block))
        sample = x[((start[:, None] + np.arange(block)) % len(x)).ravel()[: len(x)]]
        equity = np.r_[0.0, np.cumsum(sample)]
        sums.append(equity[-1])
        dds.append(float((np.maximum.accumulate(equity) - equity).max()))
    return dict(
        method="circular_block_bootstrap",
        block=block,
        draws=draws,
        return_p05_p50_p95=np.quantile(sums, [0.05, 0.5, 0.95]).tolist(),
        drawdown_of_initial_p95=float(np.quantile(dds, 0.95)),
        loss_frequency=float(np.mean(np.array(sums) < 0)),
    )
