"""Neighbouring parameters of one stage 5 rule: breakout with an exit on fading ADX, IS only."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pydantic import Field

from fw.core.config import Model, digest
from fw.regimes import economy, indicators, stage2
from fw.regimes.journal import Journal

Array = np.ndarray


class Settings(Model):
    economy: Path
    timeframe: str
    windows: tuple[int, ...]
    smoothings: tuple[int, ...]
    fadings: tuple[int, ...]
    nulls: int = Field(ge=20)
    first_test_year: int
    version: int

    @property
    def variants(self) -> list[tuple[int, int, int]]:
        return list(product(self.windows, self.smoothings, self.fadings))


def positions(s: stage2.Series, cfg: Settings) -> tuple[Array, Array]:
    """Targets of every variant and of the plain breakout with each window."""
    b, seg = s.bars, s.segment
    c, ones = b.close, np.ones(len(b.close))
    state = {p: (indicators.adx(b, p)["level"] * 100, b.atr(p)) for p in cfg.smoothings}
    cross = {}
    for n in cfg.windows:
        top = indicators.lag(indicators.top(b.high, n), 1)
        low = indicators.lag(indicators.low(b.low, n), 1)
        cross[n] = np.where(c > top, 1.0, np.where(c < low, -1.0, 0.0))
    found = [
        economy._managed(cross[n], c, state[p][1], state[p][0], ones, seg, k, 0.0, 0.0, 0.0)
        for n, p, k in cfg.variants
    ]
    always = np.ones(len(c), dtype=bool)
    return np.array(found), np.array([economy._follow(cross[n], always, seg) for n in cfg.windows])


def daily(targets: Array, s: stage2.Series, start: int) -> Array:
    day = np.unique(s.day, return_inverse=True)[1]
    known = np.arange(len(day)) >= start
    return np.array(
        [
            np.bincount(day, economy.flow(economy.held(x, s.segment) * known, s.bars.open))
            for x in targets
        ]
    )


def study(asset: str, cfg: Settings) -> None:
    base = economy.settings(cfg.economy)
    config = digest([cfg.model_dump(mode="json"), base.model_dump(mode="json")])
    index = json.loads(Path("data/forts-index.json").read_text("utf-8"))
    row = next(r for r in index if r["asset"] == asset and r["tf"] == cfg.timeframe)
    journal = Journal(stage2.ROOT / "journal.db")
    journal.register(
        (("real", asset, cfg.timeframe, "stage5_fading_exit", "trade", f"adx{p}_fall{k}", n,
          "is", "exit_grid") for n, p, k in cfg.variants),
        config,
    )  # fmt: skip
    journal.db.close()
    s, start = stage2.load(row), base.size_window
    found, plain = positions(s, cfg)
    known = np.arange(len(s.day)) >= start
    b = s.bars
    trades = [
        economy.trades(economy.held(x, s.segment) * known, b.open, b.high, b.low) for x in found
    ]
    rng = np.random.default_rng(base.seed)
    nulls = np.zeros((cfg.nulls, len(found), len(np.unique(s.day))), dtype=np.float32)
    for i in range(cfg.nulls):
        x = stage2.shuffled(s, 1, rng)
        nulls[i] = daily(positions(x, cfg)[0], x, start)
    folder = stage2.ROOT / "stage5" / f"grid-{config[:12]}"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(
        folder / f"{asset}.npz",
        real=daily(found, s, start), plain=daily(plain, s, start), nulls=nulls,
        days=np.unique(s.day), trades=np.array([len(t) for t in trades]),
        bps=np.array([t[:, 3].mean() * 1e4 for t in trades]),
    )  # fmt: skip


def sharpe(x: Array) -> Array:
    sd = x.std(axis=-1, ddof=1)
    return np.divide(x.mean(axis=-1), sd, out=np.zeros_like(sd), where=sd > 0) * 252**0.5


def portfolio(folder: Path, assets: tuple[str, ...], key: str) -> tuple[Array, Array]:
    """Equal weights of the markets on their common calendar."""
    files = {a: np.load(folder / f"{a}.npz") for a in assets}
    days = np.unique(np.concatenate([f["days"] for f in files.values()]))
    out: Array | float = 0.0
    for f in files.values():
        x = f[key]
        whole = np.zeros((*x.shape[:-1], len(days)), dtype=np.float32)
        whole[..., np.searchsorted(days, f["days"])] = x / len(assets)
        out = out + whole
    return np.asarray(out), days


def forward(x: Array, years: Array, first: int) -> tuple[Array, list[int]]:
    """Every year is traded with the variant that was best on the years before it."""
    parts, picks = [], []
    for year in range(first, int(years.max()) + 1):
        picks.append(int(sharpe(x[:, years < year]).argmax()))
        parts.append(x[picks[-1], years == year])
    return np.concatenate(parts), picks


def infer(cfg: Settings) -> pd.DataFrame:
    base = economy.settings(cfg.economy)
    config = digest([cfg.model_dump(mode="json"), base.model_dump(mode="json")])
    folder = stage2.ROOT / "stage5" / f"grid-{config[:12]}"
    real, days = portfolio(folder, base.assets, "real")
    plain, _ = portfolio(folder, base.assets, "plain")
    nulls, _ = portfolio(folder, base.assets, "nulls")
    years = 1970 + (days / 365.2425).astype(int)
    table = pd.DataFrame(cfg.variants, columns=["window", "adx", "falls"])
    table["sharpe"] = sharpe(real)
    table["breakout"] = np.repeat(sharpe(plain), len(cfg.smoothings) * len(cfg.fadings))
    top = sharpe(nulls).max(axis=1)
    table["p_grid"] = [(1 + (top >= z).sum()) / (1 + cfg.nulls) for z in table.sharpe]
    chosen, picks = forward(real, years, cfg.first_test_year)
    table.to_parquet(folder / "grid.parquet")
    print(
        json.dumps(
            dict(
                variants=len(table),
                profitable=float((table.sharpe > 0).mean()),
                better=float((table.sharpe > table.breakout).mean()),
                forward_sharpe=round(float(sharpe(chosen)), 2),
                picks=[cfg.variants[i] for i in picks],
                null_top_95=round(float(np.quantile(top, 0.95)), 2),
            )
        )
    )
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_exit_grid.yaml"))
    parser.add_argument("--asset")
    parser.add_argument("--infer", action="store_true")
    args = parser.parse_args()
    cfg = Settings.model_validate(yaml.safe_load(args.config.read_text("utf-8")))
    if args.infer:
        infer(cfg)
    elif args.asset:
        study(args.asset, cfg)


if __name__ == "__main__":
    main()
