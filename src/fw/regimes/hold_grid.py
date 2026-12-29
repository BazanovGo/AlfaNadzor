"""How many bars: the breakout window and the holding time around the frozen rule. IS only."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numba import njit
from pydantic import Field

from fw.core.config import Model, digest
from fw.regimes import economy, indicators, stage2
from fw.regimes.exit_grid import daily, forward, portfolio, sharpe
from fw.regimes.journal import Journal
from fw.regimes.oos import interval
from fw.regimes.report import overfitting

Array = np.ndarray
FAMILIES = ("timed", "capped")


class Settings(Model):
    economy: Path
    timeframe: str
    windows: tuple[int, ...]
    holds: tuple[int, ...]
    nulls: int = Field(ge=20)
    first_test_year: int
    splits: int = Field(ge=4)
    bootstrap_days: int = Field(ge=5)
    version: int

    @property
    def variants(self) -> list[tuple[str, int, int]]:
        return list(product(FAMILIES, self.windows, self.holds))


@njit(cache=True)
def held_until(cross: Array, adx: Array, segment: Array, falls: int, bars: int) -> Array:
    """Breakout closed after `bars` bars, after `falls` bars of falling ADX (0 = never) or by
    the opposite breakout, whichever is first."""
    out = np.zeros(len(cross))
    pos, age, falling = 0.0, 0, 0
    for i in range(len(cross)):
        if i and segment[i] != segment[i - 1]:
            pos = 0.0
        if pos:
            before = pos
            age += 1
            falling = falling + 1 if adx[i] < adx[i - 1] else 0
            if cross[i] == -pos or age >= bars or (falls and falling >= falls):
                pos = 0.0
                if cross[i] != -before:
                    continue
        if not pos and cross[i]:
            pos, age, falling = cross[i], 0, 0
        out[i] = pos
    return out


def positions(s: stage2.Series, cfg: Settings, base: economy.Settings) -> Array:
    """Targets of every variant, the frozen rule is the last row."""
    b = s.bars
    adx = indicators.adx(b, base.smoothing)["level"] * 100
    cross = {}
    for n in {*cfg.windows, base.window}:
        top = indicators.lag(indicators.top(b.high, n), 1)
        low = indicators.lag(indicators.low(b.low, n), 1)
        cross[n] = np.where(b.close > top, 1.0, np.where(b.close < low, -1.0, 0.0))
    rows = [
        held_until(cross[n], adx, s.segment, base.fading_bars if f == "capped" else 0, k)
        for f, n, k in cfg.variants
    ]
    rows.append(held_until(cross[base.window], adx, s.segment, base.fading_bars, len(adx)))
    return np.array(rows)


def place(cfg: Settings, base: economy.Settings) -> tuple[Path, str]:
    config = digest([cfg.model_dump(mode="json"), base.model_dump(mode="json")])
    return stage2.ROOT / "stage5" / f"hold-{config[:12]}", config


def study(asset: str, cfg: Settings) -> None:
    base = economy.settings(cfg.economy)
    where, config = place(cfg, base)
    index = json.loads(Path("data/forts-index.json").read_text("utf-8"))
    row = next(r for r in index if r["asset"] == asset and r["tf"] == cfg.timeframe)
    journal = Journal(stage2.ROOT / "journal.db")
    journal.register(
        (("real", asset, cfg.timeframe, f"hold_{f}", "trade", f"bars{k}", n, "is", "hold_grid")
         for f, n, k in cfg.variants),
        config,
    )  # fmt: skip
    journal.db.close()
    s, start = stage2.load(row), base.size_window
    real = daily(positions(s, cfg, base), s, start)
    rng = np.random.default_rng(base.seed)
    nulls = np.zeros((cfg.nulls, *real.shape), dtype=np.float32)
    for i in range(cfg.nulls):
        x = stage2.shuffled(s, 1, rng)
        nulls[i] = daily(positions(x, cfg, base), x, start)
    where.mkdir(parents=True, exist_ok=True)
    np.savez(where / f"{asset}.npz", real=real, nulls=nulls, days=np.unique(s.day))


def infer(cfg: Settings) -> dict[str, Any]:
    base = economy.settings(cfg.economy)
    where, _ = place(cfg, base)
    whole, days = portfolio(where, base.assets, "real")
    whole = whole.astype(float)
    grid, frozen = whole[:-1], whole[-1]
    top = sharpe(portfolio(where, base.assets, "nulls")[0][:, :-1]).max(axis=1)
    years = 1970 + (days / 365.2425).astype(int)
    late = years >= cfg.first_test_year
    table = pd.DataFrame(cfg.variants, columns=["family", "window", "hold"])
    table["sharpe"] = sharpe(grid)
    table.to_parquet(where / "grid.parquet")
    out: dict[str, Any] = dict(
        frozen=float(sharpe(frozen)), frozen_late=float(sharpe(frozen[late])),
        null_top_95=float(np.quantile(top, 0.95)),
    )  # fmt: skip
    for name in (*FAMILIES, "all"):
        use = np.flatnonzero((table.family == name) | (name == "all"))
        part = grid[use]
        best = int(sharpe(part).argmax())
        chosen, picks = forward(part, years, cfg.first_test_year)
        out[name] = dict(
            best=list(cfg.variants[use[best]]), sharpe=float(sharpe(part[best])),
            median=float(np.median(sharpe(part))), profitable=float((sharpe(part) > 0).mean()),
            over_frozen=interval(part[best], frozen, cfg.bootstrap_days, base.draws, base.seed),
            forward=float(sharpe(chosen)),
            forward_over_frozen=interval(
                chosen, frozen[late], cfg.bootstrap_days, base.draws, base.seed
            ),
            picks=[list(cfg.variants[use[i]]) for i in picks],
            pbo=float(overfitting(part, cfg.splits)),
        )  # fmt: skip
    for name in FAMILIES:
        rows = table[table.family == name]
        out[f"{name}_by_hold"] = rows.groupby("hold").sharpe.mean().round(2).to_dict()
        out[f"{name}_by_window"] = rows.groupby("window").sharpe.mean().round(2).to_dict()
        out[f"{name}_window_{base.window}"] = (
            rows[rows.window == base.window].set_index("hold").sharpe.round(2).to_dict()
        )
    (where / "result.json").write_text(json.dumps(out, indent=1), "utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_hold_grid.yaml"))
    parser.add_argument("--asset")
    parser.add_argument("--infer", action="store_true")
    args = parser.parse_args()
    cfg = Settings.model_validate(yaml.safe_load(args.config.read_text("utf-8")))
    if args.infer:
        print(json.dumps(infer(cfg)))
    elif args.asset:
        study(args.asset, cfg)


if __name__ == "__main__":
    main()
