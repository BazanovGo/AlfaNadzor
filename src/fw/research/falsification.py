"""Invoke Exchange Research OS, retaining VectorBT for AlfaNadzor replays."""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from exchange.backtest.engine import BacktestConfig
from exchange.core.errors import ConfigError
from exchange.core.timeframe import empirical_bars_per_year
from exchange.execution.assumptions import ExecutionAssumptions
from exchange.execution.costs import CommissionModel, CostModel, SlippageModel
from exchange.falsification import engine

from fw.backtest import Run, simulate
from fw.core.config import Instrument, Study
from fw.data.series import continuous
from fw.research.patterns import positions


def falsify(result: Any, **kwargs: Any) -> Any:
    """Direct Python bridge for an original Exchange FunnelResult."""
    return engine.falsify(result, **kwargs)


def recorded(experiment_id: str, registry: Path, contracts: Path | None = None) -> dict[str, Any]:
    from exchange.cli.runner import alternative_constructions, falsify_experiment
    from exchange.core.config import ResearchConfig
    from exchange.registry.store import ExperimentStore

    if (
        not experiment_id
        or Path(experiment_id).name != experiment_id
        or experiment_id in (".", "..")
    ):
        raise ValueError("Недопустимый идентификатор эксперимента")
    if not registry.is_dir():
        raise ValueError("Нет каталога экспериментов Exchange")
    store = ExperimentStore(registry)
    record = store.load(experiment_id)
    source = (record.dataset.get("provenance") or {}).get("source", "")
    if not str(source).startswith("moex:"):
        raise ValueError("Требуется исходный эксперимент Exchange на данных moex: AlgoPack")
    report = falsify_experiment(
        experiment_id,
        config=ResearchConfig(),
        store=store,
        attach=False,
        alternative_bars=alternative_constructions(contracts) if contracts else None,
    )
    return report.to_dict()


def _result(run: Run) -> Any:
    closed = positions(run.trades).rename(columns={"pnl": "net_pnl"})
    return SimpleNamespace(returns=run.returns, trades=closed)


class VectorContext(engine.AttackContext):
    """Exchange supplies each perturbation. AlfaNadzor calculates the trades."""

    study: Study
    raw: pd.DataFrame
    since: pd.Timestamp

    def run(
        self, bars: pd.DataFrame | None = None, *, params: Any = None, execution: Any = None
    ) -> Any:
        study = self.study
        ex = execution or self.config.execution
        cost = ex.costs
        spec = Instrument.model_validate(
            study.instruments[self.symbol].model_dump()
            | {"commission": cost.commission.per_contract, "slippage_ticks": cost.slippage.ticks}
        )
        study = study.model_copy(update={"instruments": {self.symbol: spec}})
        first = None
        override = None
        if bars is not None:
            if bars.index.equals(self.bars.index):
                override = {self.symbol: bars}
            elif bars.index.equals(self.bars.index[-len(bars) :]):
                first = bars.index[0]
            else:
                raise ValueError("Несовместимые временные шкалы")
        random.seed(study.seed)
        np.random.seed(study.seed)
        runs = simulate(
            study,
            self.raw,
            dict(self.params) | dict(params or {}),
            self.since,
            signal_prices=override,
            first_bar=first,
            delay=ex.latency_bars,
        )
        return _result(runs["net"])


def _unavailable(name: str, severity: str) -> Any:
    def unavailable(ctx: Any) -> Any:
        return engine.AttackOutcome(
            name, name, severity, None, detail="No nonzero cost component to stress"
        )

    unavailable.__name__ = name
    return unavailable


def attack(
    study: Study, raw: pd.DataFrame, params: dict[str, Any], baseline: Run
) -> dict[str, Any]:
    if len(study.data.tickers) != 1 or not study.oos_from:
        raise ValueError("Для атак требуется одноинструментальное исследование с OOS")
    symbol = study.data.tickers[0]
    spec = study.instruments[symbol]
    since = pd.Timestamp(study.oos_from, tz=study.data.tz)
    bars = continuous(study.data, raw, symbol)
    test = bars.loc[baseline.returns.index]
    cols = ["open", "high", "low", "close"]
    signals = test[["signal_" + k for k in cols] + ["volume"]].copy()
    signals.columns = cols + ["volume"]
    alternatives = {}
    if test.roll.any():
        shifted = bars[cols].add((bars.old_open - bars.open).where(bars.roll, 0.0).cumsum(), axis=0)
        shifted["volume"] = bars.volume
        alternatives["forward_additive"] = shifted.loc[test.index]
    costs = CostModel(
        commission=CommissionModel(per_contract=spec.commission),
        slippage=SlippageModel(ticks=spec.slippage_ticks),
    )
    cfg = BacktestConfig(initial_cash=study.cash, execution=ExecutionAssumptions(costs=costs))
    grid = {
        k: sorted(v) if all(type(t) in (float, int) for t in v) else v
        for k, v in study.grid.items()
    }
    ctx = VectorContext(
        bars=signals,
        hypothesis=SimpleNamespace(hypothesis_id=study.name, param_space=grid),
        params=params,
        config=cfg,
        symbol=symbol,
        bars_per_year=empirical_bars_per_year(test.index),
        seed=study.seed,
        n_resamples=study.permutations,
        alternative_bars=alternatives,
        baseline=_result(baseline),
    )
    ctx.study, ctx.raw, ctx.since = study, raw, since
    checks = []
    for fn in engine.ATTACKS:
        name = fn.__name__
        if name == "slippage_shock" and not spec.slippage_ticks:
            checks.append(_unavailable(name, engine.MAJOR))
        elif (
            name in ("cost_double", "cost_triple")
            and not spec.commission
            and not spec.slippage_ticks
        ):
            checks.append(
                _unavailable(name, engine.CRITICAL if name == "cost_double" else engine.MAJOR)
            )
        else:
            checks.append(fn)
    report = engine.run_attacks(ctx, attacks=checks)
    if len(report.outcomes) != 11:
        raise ConfigError("Версия Exchange не совпадает с закреплённой")
    return dict(
        **report.to_dict(),
        sample="OOS",
        execution="AlfaNadzor VectorBT",
        spread_model=False,
        perturbation="signal OHLC only",
        roll_variant="forward_additive",
        complete=not report.skipped,
        skipped=[o.name for o in report.skipped],
    )
