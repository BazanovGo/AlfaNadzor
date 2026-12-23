"""Deep diagnostics for AlgoPack IS panels and frozen research runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from fw.core.statistics import sharpe
from fw.research.deep import confidence, dependence, journal, nested, portfolio
from fw.research.runner import store_report


def capacity(bars: pd.DataFrame, trades: pd.DataFrame) -> dict[str, Any]:
    volume = bars.set_index("begin").volume
    if "old_volume" in bars:
        old = (
            bars.loc[bars.roll]
            .set_index("old_begin" if "old_begin" in bars else "begin")
            .old_volume
        )
    else:
        old = pd.Series(dtype=float)
    orders = []
    for row in trades.itertuples():
        orders.append((row.entry, False))
        if row.closed:
            orders.append((row.exit, bool(row.roll_out)))
    if not orders:
        return dict(unavailable="no orders")
    from collections import Counter

    sizes = Counter(orders)
    limits = [(old if roll else volume).get(t, np.nan) / n for (t, roll), n in sizes.items()]
    if not np.isfinite(limits).all():
        return dict(unavailable="missing execution volume")
    return dict(
        participation=0.01,
        minimum_contracts=int(0.01 * min(limits)),
        p05_contracts=int(0.01 * np.quantile(limits, 0.05)),
        events=len(sizes),
    )


def panel(streams: dict[str, pd.Series], seed: int, trials: int) -> dict[str, Any]:
    from scipy.stats import false_discovery_control

    variance = (
        float(np.var([sharpe(v.to_numpy()) for v in streams.values()], ddof=1))
        if len(streams) > 1
        else 0.0
    )
    stats = {k: confidence(v.to_numpy(), trials, variance, seed) for k, v in streams.items()}
    for item, q in zip(
        stats.values(),
        false_discovery_control([v["p_raw"] for v in stats.values()], method="by"),
        strict=True,
    ):
        item["by_across_streams"] = float(q)
    return dict(family=stats, portfolio=portfolio(pd.DataFrame(streams), seed))


def diagnostics(
    flow: pd.Series, legs: pd.DataFrame, bars: pd.DataFrame, seed: int
) -> dict[str, Any]:
    values = flow.to_numpy()
    return dict(
        days=len(flow),
        first=str(flow.index[0]),
        last=str(flow.index[-1]),
        nested_pnl_ridge=nested(values),
        daily=dependence(values, seed),
        market=dependence(
            bars.adjusted_close.groupby(bars.tradedate)
            .last()
            .pct_change(fill_method=None)
            .dropna()
            .to_numpy(),
            seed,
        ),
        trades=journal(legs, seed),
        capacity=capacity(bars, legs),
    )


def points() -> int:
    from fw.controls.points import ROOT, Instrument, Profile, boundary, execute, load_bars

    profile = Profile.load(Path("configs/forts.yaml"))
    spec = Instrument(commission=0, slippage_ticks=profile.slippage_ticks)
    out = ROOT / "point_controls" / "deep.json"
    runs: dict[str, Any] = {}
    panels: dict[str, Any] = {}
    trials = len(profile.timeframes) * len(profile.research_assets)
    for tf in profile.timeframes:
        streams = {}
        groups: dict[str, dict[str, pd.Series]] = {}
        for ticker in profile.research_assets:
            folder = ROOT / ticker
            days = sorted(
                pd.read_parquet(folder / "M5.parquet", columns=["tradedate"]).tradedate.unique()
            )
            split = boundary(days, profile)
            bars = load_bars(folder, tf, split)

            # Fixed calendar exposure, never fitted to prices.
            def target(b: pd.DataFrame) -> pd.Series:
                return (pd.factorize(b.tradedate)[0] % 3 != 2).astype(int) * pd.Series(
                    1, index=b.index
                )

            signal = target(bars)
            for i in (len(bars) // 3, len(bars) // 2, len(bars) - 2):
                if not signal.iloc[:i].equals(target(bars.iloc[:i])):
                    raise ValueError("Lookahead")
            signal.iloc[-2:] = 0
            pnl, legs = execute(bars, signal, spec, False, profile.seed, points=True)
            daily = pnl.groupby(bars.tradedate).sum()
            key = f"{ticker}_{tf}"
            result = diagnostics(daily, legs, bars, profile.seed)
            if result["trades"]["n"] < 32 or daily.index[-1] >= split or not legs.closed.all():
                raise ValueError(f"Недостаточная выборка {key}")
            runs[key] = dict(
                **result,
                cutoff=split,
                prefix_checks=3,
                gross_points=float(pnl.sum()),
                sequential_rolls=int(bars.sequential.sum()),
                calendar_flags=int(bars.calendar_conflict.sum()),
            )
            streams[ticker] = daily
            brief = profile.short_history_days and len(daily) < profile.short_history_days
            groups.setdefault("short" if brief else "standard", {})[ticker] = daily
            print(key, len(daily), result["trades"]["n"], flush=True)
        p = panel(streams, profile.seed, trials)
        for start in ["2020-02-20", "2022-02-21"]:
            groups[start] = {k: s for k, s in streams.items() if s.index[0] <= start <= s.index[-1]}
        p["cross_market_fixed_exposure"] = {
            k: dict(days=len(s), gross_points=float(s.sum()), daily_sr=sharpe(s.to_numpy()))
            for k, s in streams.items()
        }
        p["cohorts"] = {k: portfolio(pd.DataFrame(v), profile.seed) for k, v in groups.items()}
        panels[tf] = p
    store_report(
        out,
        dict(
            sample="IS",
            unit="gross_points",
            seed=profile.seed,
            validated_for_strategy=False,
            exposure="two days on one day off; next bar",
            runs=runs,
            panels=panels,
        ),
    )
    print(out, len(runs), "/", trials)
    return int(len(runs) != trials)


def run(args: Any) -> int:
    if args.external and (args.points or len(args.config) != 1):
        raise ValueError("Для переноса нужен один исходный конфиг")
    with threadpool_limits(limits=1):
        if args.points:
            return points()
        return studies(args)


def nested_strategy(
    study: Any, raw: pd.DataFrame, grid: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Rebuild signals from scratch up to every fold end. Start each test flat."""
    from fw.backtest import simulate

    clock = (raw.tradedate if study.data.automatic else raw.begin.dt.date).astype(str)
    days = sorted(clock.unique())
    if len(days) < 24:
        raise ValueError("Для вложенных окон нужны 24 торговых дня")

    def evaluate(a: int, b: int, params: dict[str, Any]) -> dict[str, float]:
        sample = raw.loc[clock <= days[b - 1]]
        since = pd.Timestamp(days[a], tz=study.data.tz)
        run = simulate(study, sample, params, since=since)["net"]
        flows = run.equity - run.equity.shift(1, fill_value=study.cash)
        if study.data.automatic:
            dates = sample.loc[sample.active].set_index("end").tradedate.astype(str)
            labels = dates.groupby(level=0).first().reindex(flows.index)
        else:
            labels = (
                pd.Series(sample.begin.dt.date.astype(str).values, index=sample.end)
                .groupby(level=0)
                .first()
                .reindex(flows.index)
            )
        if labels.isna().any():
            raise ValueError("Нет дат вложенного окна")
        return dict(net=float(run.pnl), sharpe=sharpe(flows.groupby(labels).sum().to_numpy()))

    rows = []
    outer = np.linspace(len(days) // 2, len(days), 4, dtype=int)
    for a, b in zip(outer[:-1], outer[1:], strict=True):
        bounds = np.linspace(a // 2, a, 4, dtype=int)
        scores = [
            float(
                np.mean(
                    [
                        evaluate(i, j, p)["sharpe"]
                        for i, j in zip(bounds[:-1], bounds[1:], strict=True)
                    ]
                )
            )
            for p in grid
        ]
        chosen = grid[int(np.argmax(scores))]
        rows.append(
            dict(
                train_end=days[a - 1],
                start=days[a],
                end=days[b - 1],
                params=chosen,
                inner_scores=scores,
                **evaluate(a, b, chosen),
            )
        )
    return rows


def transfer(source: Any, target: Any, params: dict[str, Any]) -> dict[str, Any]:
    from fw.backtest import simulate
    from fw.data import read

    if (
        target.data.source != "algopack"
        or not target.oos_from
        or set(source.data.tickers) & set(target.data.tickers)
        or (target.strategy, target.data.tf, target.higher_tf, target.plugins)
        != (source.strategy, source.data.tf, source.higher_tf, source.plugins)
    ):
        raise ValueError(
            "Нужны другие инструменты AlgoPack, та же стратегия, таймфреймы и граница IS"
        )
    frozen = target.model_copy(update={"seed": source.seed, "cash": source.cash})
    raw = read(target.data, before=target.oos_from)
    net = simulate(frozen, raw, params)["net"]
    return dict(
        markets=target.data.tickers,
        cutoff=str(target.oos_from),
        params=params,
        net=float(net.pnl),
        legs=len(net.trades),
        sharpe_per_bar=sharpe(net.returns.to_numpy()),
    )


def studies(args: Any) -> int:
    from fw.core.config import digest, load
    from fw.data import read
    from fw.data.series import continuous, views
    from fw.research.runner import reproduce_is, verify

    streams = {}
    results = {}
    trials = 0
    for file in args.config:
        study = load(file)
        key = digest(study.model_dump(mode="json"))
        if key in streams:
            raise ValueError("Повтор исследования")
        state = json.loads((Path("data/runs") / (key + ".json")).read_text(encoding="utf-8"))
        verify(study, state)
        selection = state["selection"]
        record = selection["records"][selection["best"]]
        raw = read(study.data, before=study.oos_from)
        baseline = reproduce_is(study, raw, record)
        # Also audit preprocessing, upstream of the per-bar strategy prefix test.
        full = views(study.data, raw, study.higher_tf)
        clock = sorted(raw.end.unique())
        for i in (len(clock) // 3, len(clock) // 2, len(clock) - 2):
            end = clock[i]
            partial = views(study.data, raw.loc[raw.end <= end], study.higher_tf)
            for ticker, frame in partial.items():
                if not frame.equals(full[ticker].loc[:end]):
                    raise ValueError(
                        f"Изменились прошлые признаки {ticker} при удалении будущих данных"
                    )
        pnl = baseline.equity - baseline.equity.shift(1, fill_value=study.cash)
        markets = {}
        clocks = []
        for symbol in study.data.tickers:
            b = continuous(study.data, raw, symbol)
            clock = b.tradedate if study.data.automatic else b.index.to_series().dt.date
            clocks.append(clock.astype(str))
            legs = baseline.trades.loc[baseline.trades.ticker == symbol]
            markets[symbol] = dict(
                market=dependence(
                    b.signal_close.groupby(clock)
                    .last()
                    .pct_change(fill_method=None)
                    .dropna()
                    .to_numpy(),
                    study.seed,
                ),
                journal=journal(legs, study.seed),
                capacity=capacity(
                    b,
                    legs,
                )
                if not legs.empty
                else None,
            )
        joined = pd.concat(clocks, axis=1)
        if joined.nunique(axis=1).gt(1).any():
            raise ValueError("Конфликт торговых дат")
        daily = pnl.groupby(joined.bfill(axis=1).iloc[:, 0]).sum()
        streams[key] = daily
        trials += max(1, len(selection["records"]))
        results[key] = dict(
            name=study.name,
            feature_prefix_checks=3,
            markets=markets,
            daily=dependence(daily.to_numpy(), study.seed),
            nested_pnl_ridge=nested(daily.to_numpy()) if len(daily) >= 32 else None,
            nested_strategy=nested_strategy(
                study, raw, [r["params"] for r in selection["records"]]
            ),
            params=record["params"],
        )
        if args.external:
            results[key]["external"] = transfer(study, load(args.external), record["params"])
    report = panel(streams, study.seed, trials)
    out = Path("data/runs") / (
        digest(
            [list(streams), load(args.external).model_dump(mode="json") if args.external else None]
        )
        + ".deep.json"
    )
    store_report(out, dict(sample="IS", results=results, **report))
    print(out)
    return 0
