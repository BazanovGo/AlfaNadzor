"""Local CLI, reproducible points experiments and structured responses."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
from datetime import date
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import yaml

from fw.core.config import Instrument, Model, Query, digest
from fw.core.security import inspect_text

EXCHANGE = "git+https://github.com/BazanovGo/Exchange.git@5a605d77f65ef7c9adfe2c3d0981588352ef87eb#subdirectory=exchange"
DEMO = """name: br_control
data:
  source: algopack
  tickers: [BR]
  tf: 1min
  tz: Europe/Moscow
  start: 2023-02-13
  end: 2023-02-17
  futures: true
  routes:
    BR: {engine: futures, market: forts, board: RFUD}
  chains:
    BR: {2023-02-13: BRJ3}
oos_from: 2024-01-01
strategy: control
params: {}
seed: 20261216
"""


class PointStudy(Model):
    name: str
    data: Query
    oos_from: date
    strategy: str
    params: dict[str, Any]
    seed: int


def doctor() -> dict[str, Any]:
    import fw
    from fw.releases import FILES, ROOT, TAG

    return dict(
        version=fw.__version__,
        python=sys.version.split()[0],
        key_present=bool(os.getenv("MOEX_ALGOPACK_KEY")),
        release=TAG,
        local_archives=sorted(k for k in FILES if (ROOT / (k + ".zip")).is_file()),
        dependencies={
            k: find_spec(k) is not None
            for k in ("vectorbt", "exchange", "jupyterlab", "ipywidgets", "mcp", "hmmlearn")
        },
        forts_index=Path("data/forts-index.json").exists(),
        demo=Path("configs/demo.yaml").is_file(),
    )


def points(path: Path) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    from fw.backtest import execute
    from fw.core import strategies
    from fw.core.statistics import sharpe
    from fw.data import manifest, read
    from fw.data.series import continuous, views
    from fw.strategies import checked

    study = PointStudy.model_validate(yaml.safe_load(path.read_text(encoding="utf-8-sig")))
    q = study.data
    if q.source != "algopack" or not q.futures or len(q.tickers) != 1 or study.oos_from <= q.start:
        raise ValueError("Нужен один фьючерс AlgoPack и граница после начала IS")
    if not (Path("data") / q.key).exists():
        from fw.releases import materialize

        materialize(q)
    raw = read(q, before=study.oos_from)
    ticker = q.tickers[0]
    bars = continuous(q, raw, ticker)
    if len(bars) < 3:
        raise ValueError("Недостаточно баров")
    if study.strategy == "control":
        signal = pd.Series(1, index=bars.index)
    else:
        signal = checked(strategies.get(study.strategy), views(q, raw, ()), study.params)[
            ticker
        ].copy()
    if "eligible" in bars:
        signal = signal.where(bars.eligible, 0)
    signal.iloc[-2:] = 0
    pnl, ledger = execute(
        bars, signal, Instrument(commission=0, slippage_ticks=1), False, study.seed, points=True
    )
    equity = pnl.cumsum()
    info = dict(config=study.model_dump(mode="json"), checksum=manifest(q)["checksum"])
    from fw.reporting import export_points
    from fw.reporting.explore import companion
    from fw.reporting.layout import ROOT, strategy_folder
    from fw.research.anatomy import study_trades

    report = f"{strategy_folder(study.strategy)}/points_{digest(info)[:20]}"
    folder = ROOT / report
    result = dict(
        sample="IS",
        unit="gross_points",
        costs_applied=False,
        validated_for_strategy=False,
        bars=len(bars),
        legs=len(ledger),
        gross_points=float(pnl.sum()),
        max_drawdown=float((equity.cummax().clip(lower=0) - equity).max()),
        slippage_ticks=int(ledger.slippage_ticks.sum()),
        daily_sharpe=None,
        bar_sharpe=sharpe(pnl.to_numpy()),
        report=str(folder / "summary.json"),
    )
    daily = pnl.groupby(bars.tradedate if q.automatic else bars.index.date).sum()
    if len(daily) > 1 and np.std(daily) > 0:
        result["daily_sharpe"] = float(daily.mean() / daily.std())
    folder.mkdir(parents=True, exist_ok=True)
    ledger = ledger.assign(period="IS", mode="gross")
    ledger.to_parquet(folder / "trades.parquet")
    anatomy = study_trades(ledger, {ticker: bars}, seed=study.seed, draws=999, unit="п.")
    result.update(stage="research", questions=anatomy["questions"])
    daily.rename("gross_points").to_frame().to_parquet(folder / "daily.parquet")
    equity.rename("gross_points").to_frame().to_parquet(folder / "curve.parquet")
    for name, obj in [("run", info), ("summary", result), ("anatomy", anatomy)]:
        (folder / f"{name}.json").write_text(
            json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf8"
        )
    result["public_notebook"] = str(export_points(report))
    result["page"] = str(folder.parent / "README.md")
    result["notebook"] = str(companion(report))
    return result


def register(commands: Any) -> None:
    commands.add_parser("doctor", help="Local readiness without network requests")
    from fw.releases import ASSETS

    setup = commands.add_parser("setup")
    setup.add_argument("--research", action="store_true")
    setup.add_argument("--quotes", choices=("all", "none", "demo", *ASSETS), default="all")
    commands.add_parser("mcp", help="Local stdio server")
    commands.add_parser("points").add_argument("--config", type=Path, required=True)


def dispatch(a: argparse.Namespace) -> int:
    if a.action == "mcp":
        from fw.mcp_server import serve

        serve()
        return 0
    if a.action == "setup":
        for folder in ("configs", "data", "notebooks"):
            Path(folder).mkdir(exist_ok=True)
        demo = Path("configs/demo.yaml")
        if not demo.exists():
            demo.write_text(DEMO, encoding="utf8")
        from fw.releases import install, materialize

        archives = install(a.quotes)
        if archives:
            materialize(PointStudy.model_validate(yaml.safe_load(DEMO)).data)
        if a.research:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--quiet", EXCHANGE],
                check=True,
                stdout=subprocess.DEVNULL,
            )
        print(json.dumps(dict(**doctor(), archives=archives)))
        return 0
    print(json.dumps(points(a.config) if a.action == "points" else doctor(), ensure_ascii=False))
    return 0


def invoke(args: list[str]) -> dict[str, Any]:
    from fw.cli import run_cli

    stream, errors = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(errors):
        try:
            rc = run_cli(args)
        except SystemExit as exc:
            rc = int(exc.code or 0)
    body = stream.getvalue().strip() or errors.getvalue().strip()
    try:
        inspect_text(body)
    except ValueError:
        return dict(exit_code=2, ok=False, result="Output withheld")
    try:
        payload = json.loads(body)
    except ValueError:
        payload = body
    return dict(exit_code=rc, ok=rc == 0, result=payload)
