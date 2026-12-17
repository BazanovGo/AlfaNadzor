"""Saved experiment checks, IS analysis and read-only OOS refutation."""

from __future__ import annotations

import importlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fw.backtest import Run, simulate
from fw.core.config import Study, digest
from fw.core.security import inspect_text
from fw.data import manifest, read
from fw.data.series import continuous
from fw.research.patterns import scan
from fw.verdict import measure


def verify(study: Study, state: dict[str, Any]) -> None:
    if not study.oos_from or not state.get("optimized") or study.data.source != "algopack":
        raise ValueError("Нужна завершённая оптимизация AlgoPack с границей OOS")
    cfg = study.model_dump(mode="json")
    if state["config"] != cfg or state["checksum"] != manifest(study.data)["checksum"]:
        raise ValueError("Изменён конфиг или кэш эксперимента")
    receipt = dict(
        config=cfg,
        checksum=state["checksum"],
        selection=digest(state["selection"]),
        trials=state["trials"],
    )
    lock = Path("data/locks") / (digest([study.data.key, study.oos_from, study.strategy]) + ".json")
    if not lock.exists() or json.loads(lock.read_text(encoding="utf-8")) != receipt:
        raise ValueError("Не подтверждён зафиксированный выбор параметров")
    for plugin in study.plugins:
        importlib.import_module(plugin)


def reproduce_is(study: Study, train: pd.DataFrame, record: dict[str, Any]) -> Run:
    random.seed(study.seed)
    np.random.seed(study.seed)
    run = simulate(study, train, record["params"])["net"]
    if measure(run, study) != record["net"]:
        raise ValueError("Изменился расчёт IS")
    return run


def analyze_study(study: Study, state: dict[str, Any], opts: Any) -> dict[str, Any]:
    from fw.research.validation import analyze

    verify(study, state)
    assert study.oos_from
    train = read(study.data, before=study.oos_from)
    selection = state["selection"]
    records = selection["records"]
    markets = {}
    calendar = []
    for ticker in study.data.tickers:
        bars = continuous(study.data, train, ticker)
        days = bars.tradedate if study.data.automatic else bars.index.to_series().dt.date
        markets[ticker] = bars.signal_close.groupby(days).last()
        calendar.append(days)
    # Match the research clock before aggregating fixed-size position P&L.
    joined = pd.concat(calendar, axis=1)
    if joined.nunique(axis=1).gt(1).any():
        raise ValueError("Конфликт торговых дат портфеля")
    clock = joined.bfill(axis=1).iloc[:, 0]
    curves = []
    for record in records:
        run = reproduce_is(study, train, record)
        if not run.returns.index.equals(clock.index):
            raise ValueError("Неполная шкала доходностей")
        pnl = run.equity - run.equity.shift(1, fill_value=study.cash)
        curves.append(pnl.groupby(clock).sum() / study.cash)
    matrix = pd.concat(curves, axis=1, ignore_index=True)
    return analyze(
        matrix,
        [r["params"] for r in records],
        selection["best"],
        study.grid,
        markets,
        seed=study.seed,
        draws=study.permutations,
        opts=opts,
        cutoff=study.oos_from.isoformat(),
    )


def patterns_study(study: Study, state: dict[str, Any], lags: int) -> dict[str, Any]:
    verify(study, state)
    selected = state["selection"]
    run = reproduce_is(
        study, read(study.data, before=study.oos_from), selected["records"][selected["best"]]
    )
    return dict(
        sample="IS",
        unit="net",
        **scan(
            run.trades,
            seed=study.seed,
            draws=study.permutations,
            lags=lags,
            alpha=study.thresholds.alpha,
        ),
    )


def attack_study(study: Study, state: dict[str, Any]) -> dict[str, Any]:
    from fw.reporting import replay
    from fw.research.falsification import attack

    verify(study, state)
    if not state["controls"]["passed"] or state.get("override"):
        raise ValueError("Атаки OOS требуют пройденных controls без обхода")
    baseline = replay(state).runs["OOS"]["net"]
    selected = state["selection"]
    params = selected["records"][selected["best"]]["params"]
    report = attack(study, read(study.data), params, baseline)
    report["original_verdict"] = state["verdict"]["label"]
    report["effective_verdict"] = cap(state["verdict"], report)["label"]
    return report


def cap(verdict: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    result = verdict.copy()
    if verdict["label"] == "STRONG" and (
        not report["complete"] or report["grade"] in ("FRAGILE", "MIXED")
    ):
        result.update(
            label="WEAK",
            reason="Falsification Engine: "
            + report["grade"]
            + ", пропущено "
            + str(len(report["skipped"])),
        )
    return result


def store_report(path: Path, report: dict[str, Any]) -> None:
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    inspect_text(payload)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def apply_report(
    state_path: Path, state: dict[str, Any], verdict: dict[str, Any]
) -> dict[str, Any]:
    file = state_path.with_suffix(".falsify.json")
    if not file.exists():
        return verdict
    record = json.loads(file.read_text(encoding="utf-8"))
    if record["run_hash"] != digest(state):
        raise ValueError("Отчёт атак относится к иному запуску")
    return cap(verdict, record)
