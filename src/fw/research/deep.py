"""IS-only diagnostics. No portfolio P&L in mixed contract units."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.optimize import minimize
from scipy.stats import ecdf, entropy, kurtosis, norm, skew
from sklearn.cluster import KMeans
from sklearn.metrics import mutual_info_score
from sklearn.preprocessing import StandardScaler

from fw.core.statistics import adjusted, sharpe


def confidence(x: np.ndarray, trials: int, variance: float, seed: int) -> dict[str, Any]:
    if len(x) < 8 or not np.isfinite(x).all() or x.std() == 0:
        raise ValueError("Недостаточно изменяющихся дневных результатов")
    sr = sharpe(x)
    v = 1 - skew(x) * sr + (kurtosis(x, fisher=False) - 1) * sr**2 / 4
    if v <= 0:
        raise ValueError("Вырожденная оценка Sharpe")
    return dict(
        **adjusted(x, trials, variance, 999, seed),
        trials=trials,
        daily_sr=sr,
        psr=float(norm.cdf(sr * np.sqrt((len(x) - 1) / v))),
        min_days_95=int(np.ceil(1 + v * (norm.ppf(0.95) / sr) ** 2)) if sr > 0 else None,
    )


def nested(
    x: np.ndarray, fit: Callable[..., Any] | None = None, grid: tuple[Any, ...] = (1, 3, 5)
) -> list[dict[str, Any]]:
    """One-step forecasts. The callback receives only training history and a parameter."""

    def train(history: np.ndarray, k: int) -> Any:
        from sklearn.linear_model import Ridge

        windows = np.lib.stride_tricks.sliding_window_view(history, k + 1)
        model = Ridge(alpha=1.0).fit(windows[:, :-1], windows[:, -1])
        return lambda past: model.predict(past[-k:].reshape(1, -1))[0]

    def loss(a: int, b: int, k: Any) -> float:
        predict = (fit or train)(x[:a].copy(), k)
        pred = np.array([float(predict(x[:j].copy())) for j in range(a, b)])
        if not np.isfinite(pred).all():
            raise ValueError("Некорректный прогноз")
        return float(np.mean((pred - x[a:b]) ** 2))

    if len(x) < 32 or not grid:
        raise ValueError("Недостаточно истории для nested WF")
    outer = np.linspace(len(x) // 2, len(x), 4, dtype=int)
    rows = []
    for a, b in zip(outer[:-1], outer[1:], strict=True):
        inner = np.linspace(a // 2, a, 4, dtype=int)
        scores = [
            float(np.mean([loss(i, j, k) for i, j in zip(inner[:-1], inner[1:], strict=True)]))
            for k in grid
        ]
        chosen = grid[int(np.argmin(scores))]
        rows.append(
            dict(
                train_size=int(a),
                test_end_exclusive=int(b),
                inner_mse=scores,
                selected=chosen,
                test_mse=loss(a, b, chosen),
                zero_mse=float(np.mean(x[a:b] ** 2)),
            )
        )
    return rows


def dependence(x: np.ndarray, seed: int) -> dict[str, Any]:
    if len(x) < 32 or not x.std():
        return dict(unavailable="need 32 varying observations")
    bins = np.unique(np.quantile(x, [0.25, 0.5, 0.75]))
    labels = np.searchsorted(bins, x)
    wins = (x > 0).astype(int)
    counts = np.bincount(2 * wins[:-1] + wins[1:], minlength=4).reshape(2, 2)
    lags = np.arange(2, min(len(x) // 4, 65))
    path = np.cumsum(x)
    spread = np.array([np.std(path[k:] - path[:-k]) for k in lags])
    valid = spread > 0
    z = (x - x.mean()) / x.std()
    model = GaussianHMM(n_components=2, n_iter=100, random_state=seed, min_covar=0.001)
    model.fit(z[:, None])
    states = model.predict(z[:, None])
    cusum = np.cumsum(z) / np.sqrt(len(x))
    return dict(
        mi_nats=float(mutual_info_score(labels[:-1], labels[1:])),
        entropy_bits=float(entropy(np.bincount(labels), base=2)),
        markov_counts=counts.tolist(),
        markov=[(r / r.sum()).tolist() if r.sum() else None for r in counts],
        conditional_mean=[
            float(x[1:][wins[:-1] == i].mean()) if counts[i].sum() else None for i in range(2)
        ],
        hurst=float(np.polyfit(np.log(lags[valid]), np.log(spread[valid]), 1)[0])
        if valid.sum() > 2
        else None,
        cusum_candidate=int(np.argmax(abs(cusum))),
        cusum_max=float(abs(cusum).max()),
        hmm=dict(
            transition=model.transmat_.tolist(),
            counts=np.bincount(states, minlength=2).tolist(),
            means=(model.means_.ravel() * x.std() + x.mean()).tolist(),
            iterations=model.monitor_.iter,
        ),
    )


def journal(legs: pd.DataFrame, seed: int) -> dict[str, Any]:
    from fw.research.patterns import positions

    trades = positions(legs)
    if trades.empty:
        return dict(unavailable="no closed positions")
    t = trades.entry.dt.tz_convert("Europe/Moscow")
    buckets = {}
    for key, v in dict(hour=t.dt.hour, weekday=t.dt.weekday, month=t.dt.month).items():
        buckets[key] = {
            str(i): dict(n=len(g), mean=float(g.pnl.mean())) for i, g in trades.groupby(v)
        }
    hours = (trades.exit - trades.entry).dt.total_seconds() / 3600
    sf = ecdf(hours).sf
    complete = legs.loc[legs.closed]
    features = complete[["mae", "mfe"]].to_numpy(float)
    clusters = []
    if len(np.unique(features, axis=0)) >= 3:
        ids = KMeans(n_clusters=3, n_init=10, random_state=seed).fit_predict(
            StandardScaler().fit_transform(features)
        )
        for _, g in complete.groupby(ids):
            clusters.append(
                dict(
                    n=len(g),
                    mae=float(g.mae.mean()),
                    mfe=float(g.mfe.mean()),
                    mean=float(g.pnl.mean()),
                )
            )
    return dict(
        n=len(trades),
        calendar=buckets,
        closed_survival={str(h): float(sf.evaluate(h)) for h in [1, 8, 24, 72, 168]},
        duration_pnl=[
            dict(
                n=len(g), mean=float(g.pnl.mean()), median_hours=float(hours.loc[g.index].median())
            )
            for _, g in trades.groupby(
                pd.cut(hours, [-1, 1, 8, 24, 72, 168, np.inf]), observed=True
            )
        ],
        leg_clusters=clusters,
        sequence=dependence(trades.pnl.to_numpy(float), seed),
    )


def portfolio(frame: pd.DataFrame, seed: int) -> dict[str, Any]:
    df = frame.dropna().sort_index()
    if len(df) < 32 or df.shape[1] < 2:
        return dict(unavailable="need 32 shared days and two streams", days=len(df))
    train = df.iloc[: len(df) // 2]
    sd = train.std()
    if (sd <= 0).any():
        return dict(unavailable="constant train stream")
    z = df / sd
    c = z.loc[train.index].cov().to_numpy()
    reg = c + np.eye(len(c)) * 1e-6
    sol = minimize(
        lambda w: 0.5 * w @ reg @ w - np.log(w).sum(),
        np.ones(len(c)),
        jac=lambda w: reg @ w - 1 / w,
        bounds=[(1e-8, None)] * len(c),
        method="L-BFGS-B",
    )
    if not sol.success:
        raise ValueError("Risk parity did not converge")
    w = sol.x / sol.x.sum()
    risk = w * (reg @ w) / (w @ reg @ w)
    test = z.iloc[len(train) :]
    pnl = test.to_numpy() @ w
    cov = test.cov().to_numpy()
    if w @ cov @ w <= 0:
        return dict(unavailable="zero portfolio variance")
    realized = w * (cov @ w) / (w @ cov @ w)
    eq = test.cumsum()
    underwater = eq < eq.cummax().clip(lower=0)
    from fw.research.bootstrap import monte_carlo

    crisis = {}
    for start, end in [("2020-02-20", "2020-05-01"), ("2022-02-21", "2022-05-01")]:
        chunk = z.loc[start:end]
        crisis[start] = dict(
            days=len(chunk),
            equal_weight_sum=float(chunk.mean(axis=1).sum()) if len(chunk) else None,
        )
    return dict(
        streams=list(df),
        days=len(df),
        first=str(df.index[0]),
        last=str(df.index[-1]),
        test_from=str(test.index[0]),
        unit="training daily volatility",
        risk_parity=w.tolist(),
        risk_shares=risk.tolist(),
        realized_shares=realized.tolist(),
        risk_hhi=float(np.sum((abs(realized) / abs(realized).sum()) ** 2)),
        correlation=test.corr().astype(object).where(test.corr().notna(), None).values.tolist(),
        diversification_ratio=float((w @ test.std().to_numpy()) / np.sqrt(w @ cov @ w)),
        joint_drawdown_fraction=float(underwater.all(axis=1).mean()),
        max_simultaneous=int(underwater.sum(axis=1).max()),
        crisis_descriptive=crisis,
        worst_day=float(pnl.min()),
        monte_carlo=monte_carlo(pnl, 999, seed, 5),
    )
