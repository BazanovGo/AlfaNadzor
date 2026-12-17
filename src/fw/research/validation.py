"""Analysis of fixed candidate return streams. All inner folds are inside IS."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from exchange.stats.cv import CombinatorialPurgedCV, WalkForward, assert_no_overlap
from exchange.stats.pbo import probability_of_backtest_overfitting
from exchange.stats.reality_check import reality_check, superior_predictive_ability

from fw.core.statistics import sharpe


@dataclass(frozen=True)
class Options:
    groups: int = 6
    test_groups: int = 2
    horizon: int = 1
    embargo: int = 1
    partitions: int = 8
    lookback: int = 20
    train: int | None = None
    test: int | None = None
    block: int | None = None

    def __post_init__(self) -> None:
        if not (
            3 <= self.groups <= 16
            and 1 <= self.test_groups < self.groups
            and self.horizon >= 1
            and self.embargo >= 0
            and 4 <= self.partitions <= 14
            and self.partitions % 2 == 0
            and self.lookback >= 2
            and (self.block is None or self.block >= 1)
            and (self.train is None or self.train >= 10)
            and (self.test is None or self.test >= 5)
        ):
            raise ValueError("Недопустимые параметры разбиения или статистики")


def _choose(a: np.ndarray, rows: np.ndarray) -> int:
    x = a[rows]
    sd = x.std(axis=0, ddof=1)
    scores = np.divide(x.mean(axis=0), sd, where=sd > 0, out=np.full(a.shape[1], -np.inf))
    if not np.isfinite(scores).any():
        raise ValueError("Нет изменяющихся доходностей в обучающем окне")
    return int(np.argmax(scores))


def folds(matrix: pd.DataFrame, opts: Options) -> dict[str, Any]:
    n = len(matrix)
    a = matrix.to_numpy(float)
    cv = CombinatorialPurgedCV(
        opts.groups, opts.test_groups, horizon=opts.horizon, embargo=opts.embargo
    )
    walk = WalkForward(
        train_size=opts.train if opts.train is not None else n // 2,
        test_size=opts.test if opts.test is not None else max(5, n // 10),
        horizon=opts.horizon,
        embargo=opts.embargo,
    )
    splits = list(cv.split(n))
    forward = list(walk.split(n))
    assert_no_overlap(splits + forward)
    winners = {}
    result: dict[str, Any] = {}
    for key, parts in [("walk_forward", forward), ("cpcv", splits)]:
        rows = []
        for split in parts:
            if len(split.train) < 2 or len(split.test) < 2:
                raise ValueError("Недостаточно данных после очистки пересечений")
            winner = _choose(a, split.train)
            winners[split.label] = winner
            test = a[split.test, winner]
            rows.append(
                dict(
                    **split.describe(),
                    selected=winner,
                    train_end=str(matrix.index[split.train.max()]),
                    test_start=str(matrix.index[split.test.min()]),
                    test_end=str(matrix.index[split.test.max()]),
                    test_sharpe=sharpe(test),
                    test_mean=float(test.mean()),
                )
            )
        result[key] = dict(
            splits=rows, positive_fraction=float(np.mean([r["test_mean"] > 0 for r in rows]))
        )
    bounds = cv.group_bounds(n)
    paths = []
    for path in cv.paths(n):
        stream = np.concatenate([a[slice(*bounds[g]), winners[s.label]] for g, s in path])
        paths.append(sharpe(stream))
    result["cpcv"]["path_sharpes"] = paths
    return result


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


def regimes(market: pd.Series, returns: pd.Series, lookback: int) -> dict[str, Any]:
    """Directional trend and volatility labels use only previous closes."""
    prev = market.shift(1)
    move = prev.pct_change(lookback, fill_method=None)
    vol = prev.pct_change(fill_method=None).rolling(lookback).std()
    median = vol.expanding(min_periods=lookback).median().shift(1)
    usable = move.notna() & median.notna() & vol.notna()
    band = vol * np.sqrt(lookback)
    trend = pd.Series(
        np.select([move > band, move < -band], ["up", "down"], default="range"), index=market.index
    )
    labels = trend + np.where(vol > median, "_high", "_low")
    sample = returns.reindex(market.index)
    if sample.isna().any():
        raise ValueError("Несовместимые временные шкалы режима и доходности")
    return dict(
        warmup=int((~usable).sum()),
        buckets={
            k: dict(n=len(v), mean=float(v.mean()), sharpe=sharpe(v.to_numpy()))
            for k, v in sample[usable].groupby(labels[usable])
        },
    )


def analyze(
    matrix: pd.DataFrame,
    params: list[dict[str, Any]],
    best: int,
    grid: dict[str, tuple[Any, ...]],
    markets: dict[str, pd.Series],
    *,
    seed: int,
    draws: int,
    opts: Options,
    cutoff: str,
) -> dict[str, Any]:
    n, m = matrix.shape
    a = matrix.to_numpy(float)
    if (
        m < 2
        or n < max(30, 4 * opts.partitions, opts.groups * 4)
        or m != len(params)
        or not 0 <= best < m
        or not matrix.index.is_monotonic_increasing
        or matrix.index.has_duplicates
        or not np.isfinite(a).all()
        or str(matrix.index[-1])[:10] >= cutoff
    ):
        raise ValueError(
            "Нужны минимум две конфигурации с синхронными доходностями IS и достаточно дней"
        )
    if all(np.array_equal(a[:, 0], a[:, i]) for i in range(1, m)):
        raise ValueError("Все конфигурации идентичны по доходности")
    if draws < 99 or (opts.train or n // 2) + (opts.test or max(5, n // 10)) > n:
        raise ValueError("Недостаточно данных или повторов")
    chosen = a[:, best]
    scores = np.array([sharpe(col) for col in a.T])
    neighbours = []
    for i, record in enumerate(params):
        diff = [k for k in grid if record[k] != params[best][k]]
        if len(diff) != 1:
            continue
        k = diff[0]
        values = grid[k]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            values = tuple(sorted(values))
        if abs(values.index(record[k]) - values.index(params[best][k])) == 1:
            neighbours.append(i)
    pbo = probability_of_backtest_overfitting(a, n_partitions=opts.partitions, max_splits=None)
    snooping = {}
    for fn in (reality_check, superior_predictive_ability):
        test = fn(a, n_bootstrap=draws, seed=seed, block_length=opts.block)
        snooping[fn.__name__] = float(test.p_value)
    idx = matrix.index
    return dict(
        sample="IS",
        basis="daily_net_pnl_over_initial_cash",
        first=str(idx[0]),
        last=str(idx[-1]),
        cutoff=cutoff,
        options=asdict(opts),
        seed=seed,
        parameters=params,
        selected=best,
        days=n,
        configurations=m,
        draws=draws,
        pbo=dict(probability=pbo.pbo, splits=pbo.n_splits, loss_frequency=pbo.prob_oos_loss),
        snooping_p_values=snooping,
        parameter_stability=dict(
            sharpes=scores.tolist(),
            positive_fraction=float(np.mean(scores > 0)),
            neighbours=neighbours,
            neighbour_median=float(np.median(scores[neighbours])) if neighbours else None,
            neighbour_positive_fraction=float(np.mean(scores[neighbours] > 0))
            if neighbours
            else None,
        ),
        monte_carlo=monte_carlo(chosen, draws, seed, opts.block or max(1, round(n ** (1 / 3)))),
        regimes={
            k: regimes(v.reindex(idx), matrix.iloc[:, best], opts.lookback)
            for k, v in markets.items()
        },
        **folds(matrix, opts),
    )
