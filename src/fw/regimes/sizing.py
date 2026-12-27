"""Equal risk between markets and an average of breakout windows, against the frozen rule. IS only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import Field

from fw.core.config import Model, digest
from fw.regimes import economy, indicators, stage2
from fw.regimes.exit_grid import portfolio, sharpe
from fw.regimes.journal import Journal
from fw.regimes.oos import interval
from fw.regimes.source import holm

Array = np.ndarray
VARIANTS = ("base", "risk", "windows", "both")


class Settings(Model):
    economy: Path
    timeframe: str
    windows: tuple[int, ...]
    days: int = Field(ge=20)
    target: float = Field(gt=0)
    cap: float = Field(gt=0)
    bootstrap_days: int = Field(ge=5)
    draws: int = Field(ge=1000)
    version: int


def size(close: Array, day: Array, days: int, target: float, cap: float) -> Array:
    """Notional of a trade opened after every bar, from the volatility of finished days only."""
    code = np.unique(day, return_inverse=True)[1]
    last = np.flatnonzero(np.r_[code[1:] != code[:-1], True])
    change = pd.Series(np.log(close[last])).diff()
    risk = change.rolling(days).std().shift(1).to_numpy() * 252**0.5
    return np.nan_to_num(np.minimum(target / risk, cap))[code]


def targets(s: stage2.Series, cfg: Settings, base: economy.Settings) -> dict[str, Array]:
    b, seg = s.bars, s.segment
    adx, atr = indicators.adx(b, base.smoothing)["level"] * 100, b.atr(base.smoothing)
    ones = np.ones(len(b.close))
    scaled = size(b.close, s.day, cfg.days, cfg.target, cfg.cap)

    def rule(n: int, amount: Array) -> Array:
        top = indicators.lag(indicators.top(b.high, n), 1)
        low = indicators.lag(indicators.low(b.low, n), 1)
        cross = np.where(b.close > top, 1.0, np.where(b.close < low, -1.0, 0.0))
        return economy._managed(
            cross, b.close, atr, adx, amount, seg, base.fading_bars, 0.0, 0.0, 0.0
        )

    return dict(
        base=rule(base.window, ones),
        risk=rule(base.window, scaled),
        windows=np.mean([rule(n, ones) for n in cfg.windows], axis=0),
        both=np.mean([rule(n, scaled) for n in cfg.windows], axis=0),
    )


def study(cfg: Settings, base: economy.Settings, where: Path, config: str) -> None:
    journal = Journal(stage2.ROOT / "journal.db")
    journal.register(
        (("real", a, cfg.timeframe, "stage5_fading_exit", "trade", f"sizing_{v}", base.window,
          "is", "sizing") for a in (*base.assets, "portfolio") for v in VARIANTS),
        config,
    )  # fmt: skip
    journal.db.close()
    where.mkdir(parents=True, exist_ok=True)
    index = json.loads(Path("data/forts-index.json").read_text("utf-8"))
    for asset in base.assets:
        row = next(r for r in index if r["asset"] == asset and r["tf"] == cfg.timeframe)
        s = stage2.load(row)
        day = np.unique(s.day, return_inverse=True)[1]
        known = np.arange(len(day)) >= base.size_window
        out: dict[str, Any] = dict(days=np.unique(s.day))
        for name, x in targets(s, cfg, base).items():
            position = economy.held(x, s.segment) * known
            out[name] = np.bincount(day, economy.flow(position, s.bars.open))
            out[f"turn_{name}"] = np.bincount(day, np.abs(np.diff(position, prepend=0.0)))
            out[f"held_{name}"] = np.abs(position[known]).mean()
            out[f"most_{name}"] = np.abs(position).max()
        np.savez(where / f"{asset}.npz", **out)


def fall(x: Array) -> float:
    curve = np.r_[0.0, np.cumsum(x)]
    return float((np.maximum.accumulate(curve) - curve).max())


def infer(cfg: Settings, base: economy.Settings, where: Path) -> dict[str, Any]:
    files = {a: np.load(where / f"{a}.npz") for a in base.assets}
    whole = {v: portfolio(where, base.assets, v)[0].astype(float) for v in VARIANTS}
    days = portfolio(where, base.assets, "base")[1]
    years = 1970 + (days / 365.2425).astype(int)
    half = np.arange(len(days)) < len(days) // 2
    risk = whole["base"].std()
    out: dict[str, Any] = {}
    chance = {}
    for name, x in whole.items():
        same = x * risk / x.std()  # equal volatility makes returns and falls comparable
        turn = portfolio(where, base.assets, f"turn_{name}")[0]
        spread = np.array([f[name].var() * len(f[name]) for f in files.values()])
        out[name] = dict(
            sharpe=float(sharpe(x)),
            interval=interval(x, None, cfg.bootstrap_days, cfg.draws, base.seed)[:2],
            halves=[float(sharpe(x[half])), float(sharpe(x[~half]))],
            year=float(same.mean() * 252), raw_risk=float(x.std() * 252**0.5), fall=fall(same),
            years={int(y): round(float(same[years == y].sum()), 4) for y in np.unique(years)},
            turnover=float(turn.mean() * 252), bps=float(x.sum() / turn.sum() * 1e4),
            risk_share={
                a: round(float(z), 3) for a, z in zip(files, spread / spread.sum(), strict=True)
            },
            assets={a: round(float(sharpe(f[name])), 2) for a, f in files.items()},
            most={a: round(float(f[f"most_{name}"]), 2) for a, f in files.items()},
        )  # fmt: skip
        if name != "base":
            low, high, p = interval(x, whole["base"], cfg.bootstrap_days, cfg.draws, base.seed)
            chance[name] = p
            better = [
                sharpe(x[years == y]) > sharpe(whole["base"][years == y]) for y in np.unique(years)
            ]
            out[name] |= dict(
                gain=out[name]["sharpe"] - out["base"]["sharpe"], gain_interval=[low, high], p=p,
                years_better=int(sum(better)), correlation=float(np.corrcoef(x, whole["base"])[0, 1]),
            )  # fmt: skip
    for name, level in holm(chance).items():
        out[name]["p_adjusted"] = level
    (where / "result.json").write_text(json.dumps(out, indent=1), "utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_sizing.yaml"))
    cfg = Settings.model_validate(yaml.safe_load(parser.parse_args().config.read_text("utf-8")))
    base = economy.settings(cfg.economy)
    config = digest([cfg.model_dump(mode="json"), base.model_dump(mode="json")])
    where = stage2.ROOT / "stage5" / f"sizing-{config[:12]}"
    study(cfg, base, where, config)
    print(json.dumps(infer(cfg, base, where)))


if __name__ == "__main__":
    main()
