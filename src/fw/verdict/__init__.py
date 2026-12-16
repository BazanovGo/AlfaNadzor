from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from fw.backtest import Run
from fw.core import Study, metrics, rules
from fw.core.statistics import sharpe, significant


def ratio(a: float, b: float) -> float | None:
    return float(a / b) if b else None


def trade_stats(trades: pd.DataFrame) -> dict[str, Any]:
    x = trades.loc[trades.closed.eq(True)]
    pnl = x.pnl.astype(float)
    return dict(
        trades=len(x),
        marked_profit=float(trades.pnl.sum()),
        realized=float(pnl.sum()),
        profit_factor=ratio(pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()),
        win_rate=float((pnl > 0).mean()) if len(x) else None,
        expectancy=float(pnl.mean()) if len(x) else None,
        mean_hours=float(x.hours.mean()) if len(x) else None,
        mean_bars=float(x.bars.mean()) if len(x) else None,
        mae=float(x.mae.mean()) if len(x) else None,
        mfe=float(x.mfe.mean()) if len(x) else None,
    )


def measure(run: Run, study: Study) -> dict[str, Any]:
    r = run.returns.to_numpy()
    drawdown = run.equity - run.equity.cummax().clip(lower=study.cash)
    downside = math.sqrt(float(np.mean(np.minimum(r, 0) ** 2)))
    result = dict(
        net_profit=run.pnl,
        costs=run.costs,
        sharpe=sharpe(r),
        sortino=ratio(float(np.mean(r)), downside),
        max_drawdown=float(-drawdown.min()),
        recovery_factor=ratio(run.pnl, -drawdown.min()),
        **trade_stats(run.trades),
    )
    for side in ("Long", "Short"):
        other = trade_stats(run.trades.loc[run.trades.side == side])
        result.update({side + "_" + k: v for k, v in other.items()})
    for key in study.metrics:
        value = float(metrics.get(key)(run))
        if not math.isfinite(value):
            raise ValueError(f"Метрика {key} не конечна")
        result["custom_" + key] = value
    return result


def decide(
    study: Study,
    train: dict[str, Any],
    test: dict[str, Any] | None,
    control: dict[str, Any],
    override: bool,
) -> dict[str, Any]:
    if not control["passed"] and not override:
        return dict(label="BLOCKED", reason="Контрольные испытания не пройдены")
    if test is None:
        return dict(label="IS_ONLY", reason="OOS закрыт. Итоговый вердикт не рассчитан")
    t = study.thresholds
    issues = []
    for period, row in (("IS", train), ("OOS", test)):
        if not significant(row, t.alpha, t.min_dsr):
            issues.append(period + " не прошёл поправки DSR и Bonferroni")
        if row["trades"] < t.min_trades:
            issues.append(period + " недостаточно закрытых сделок")
        if row["sharpe"] < t.min_sharpe or row["net_profit"] <= 0:
            issues.append(period + " неудовлетворительная доходность")
    for rule in study.rules:
        if not rules.get(rule)(train.copy(), test.copy()):
            issues.append(f"Не пройдено правило {rule}")
    label = "REJECT" if test["net_profit"] <= 0 else "WEAK" if issues else "STRONG"
    return dict(
        label=label,
        reason=" | ".join(issues) or "Пройдены все пороги на IS и OOS",
        degradation={
            k: train[k] - test[k]
            for k in train
            if train[k] is not None
            and test[k] is not None
            and k not in ("trials", "p_adjusted", "p_raw")
        },
    )
