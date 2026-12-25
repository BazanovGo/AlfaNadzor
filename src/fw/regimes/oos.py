"""Stage 6: the frozen rule on the holdout. One run, protected by a lock."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numba import njit
from pydantic import Field

from fw.core.config import Model, digest
from fw.data.forts import Profile
from fw.regimes import economy, indicators, stage2
from fw.regimes.exit_grid import sharpe
from fw.regimes.journal import Journal

Array = np.ndarray
RULE, PLAIN, TIMED = "fading_exit", "breakout", "timed_exit"
EPOCH = date(1970, 1, 1)


class Settings(Model):
    economy: Path
    data: Path
    index: Path
    timeframe: str
    hold_bars: int = Field(ge=1)
    bootstrap_days: int = Field(ge=5)
    draws: int = Field(ge=1000)
    version: int


@njit(cache=True)
def _timed(cross: Array, segment: Array, bars: int) -> Array:
    """Breakout closed after a fixed number of bars or by the opposite breakout."""
    out = np.zeros(len(cross))
    pos, age = 0.0, 0
    for i in range(len(cross)):
        if i and segment[i] != segment[i - 1]:
            pos = 0.0
        if pos:
            age += 1
            if cross[i] == -pos:
                pos = 0.0
            elif age >= bars:
                pos = 0.0
                continue
        if not pos and cross[i]:
            pos, age = cross[i], 0
        out[i] = pos
    return out


def targets(s: stage2.Series, base: economy.Settings, hold: int) -> dict[str, Array]:
    b, n = s.bars, base.window
    top = indicators.lag(indicators.top(b.high, n), 1)
    low = indicators.lag(indicators.low(b.low, n), 1)
    cross = np.where(b.close > top, 1.0, np.where(b.close < low, -1.0, 0.0))
    found = economy.decisions(s, base)
    return {RULE: found[RULE], PLAIN: found[PLAIN], TIMED: _timed(cross, s.segment, hold)}


def same_history(whole: stage2.Series, known: stage2.Series, first: int) -> None:
    """The new download must repeat the in-sample series that the rule was chosen on."""
    past = whole.day < first
    # The last known day is skipped: its series was cut at the boundary.
    use = known.day < known.day.max()
    past &= whole.day < known.day.max()
    if not np.array_equal(whole.stamp[past], known.stamp[use]):
        raise ValueError("История до OOS не совпадает по времени свечей")
    for name in ("open", "high", "low", "close"):
        a, b = getattr(whole.bars, name)[past], getattr(known.bars, name)[use]
        if not np.allclose(a, b, rtol=1e-9):
            raise ValueError(f"История до OOS не совпадает: {name}")


def interval(x: Array, y: Array | None, block: int, draws: int, seed: int) -> list[float]:
    """Block bootstrap of the Sharpe ratio, or of the difference of two on the same days."""
    rng, n, out = np.random.default_rng(seed), len(x), []
    for _ in range(draws // 500):
        start = rng.integers(0, n, (500, n // block + 1))
        rows = ((start[:, :, None] + np.arange(block)) % n).reshape(500, -1)[:, :n]
        out.append(sharpe(x[rows]) - (0 if y is None else sharpe(y[rows])))
    z = np.concatenate(out)
    return [round(float(v), 3) for v in (*np.quantile(z, [0.025, 0.975]), (z <= 0).mean())]


def summary(daily: Array, trades: Array) -> dict[str, float]:
    curve = np.r_[0.0, np.cumsum(daily)]
    result = trades[:, 3] if len(trades) else np.zeros(1)
    lost = -result[result < 0].sum()
    return dict(
        sharpe=round(float(sharpe(daily)), 3), total=round(float(curve[-1]), 4),
        drawdown=round(float((np.maximum.accumulate(curve) - curve).max()), 4),
        trades=len(trades), trade_bps=round(float(result.mean() * 1e4), 3),
        profit_factor=round(float(result[result > 0].sum() / lost), 3) if lost else float("nan"),
        mae_bps=round(float(trades[:, 4].mean() * 1e4), 1) if len(trades) else 0.0,
        mfe_bps=round(float(trades[:, 5].mean() * 1e4), 1) if len(trades) else 0.0,
    )  # fmt: skip


def lock(cfg: Settings, base: economy.Settings, keys: list[str], folder: Path) -> str:
    """Written before the first result. Another rule or other data cannot reuse the holdout."""
    frozen = [cfg.model_dump(mode="json"), base.model_dump(mode="json")]
    rule = digest(frozen)
    receipt = dict(rule=rule, data=keys)
    path = folder / "regimes-oos.json"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as f:
            json.dump(receipt, f)
    except FileExistsError:
        if json.loads(path.read_text("utf-8")) != receipt:
            raise ValueError("OOS уже открыт с другим правилом или данными") from None
    return rule


def run(path: Path) -> dict[str, Any]:
    cfg = Settings.model_validate(yaml.safe_load(path.read_text("utf-8")))
    base, profile = economy.settings(cfg.economy), Profile.load(cfg.data)
    folder = stage2.ROOT / "stage6"
    if (folder / "result.json").exists():
        raise ValueError("OOS уже запущен. Результат в data/regimes/stage6/result.json")
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "src", "configs"], capture_output=True, text=True
    )
    if dirty.returncode or dirty.stdout.strip():
        raise ValueError("Сначала сохраните правило и код в Git")
    first = (profile.oos_from - EPOCH).days
    index = {r["asset"]: r for r in json.loads(cfg.index.read_text("utf-8"))}
    known = {
        r["asset"]: r
        for r in json.loads(Path("data/forts-index.json").read_text("utf-8"))
        if r["tf"] == cfg.timeframe
    }
    beyond = (profile.end + timedelta(days=1)).isoformat()
    series = {a: stage2.load(index[a] | {"oos_from": beyond}) for a in base.assets}
    for a, s in series.items():
        same_history(s, stage2.load(known[a]), first)
    rule = lock(cfg, base, [digest(index[a]["query"]) for a in base.assets], Path("data/locks"))
    journal = Journal(stage2.ROOT / "journal.db")
    journal.register(
        (("oos", a, cfg.timeframe, f"stage6_{r}", "trade", "both", base.window, "oos", "economy")
         for a in base.assets for r in (RULE, PLAIN, TIMED)),
        rule,
    )  # fmt: skip
    journal.db.close()
    days = np.unique(np.concatenate([s.day[s.day >= first] for s in series.values()]))
    streams: dict[str, Array] = {}
    markets: dict[str, Any] = {}
    for a, s in series.items():
        late = s.day >= first
        b = s.bars
        for r, x in targets(s, base, cfg.hold_bars).items():
            for name, side in economy.SIDES.items():
                p = economy.sided(economy.held(x, s.segment), side) * late
                flow = economy.flow(p, b.open)[late]
                daily = np.bincount(np.searchsorted(days, s.day[late]), flow, len(days))
                key = f"{r}|{name}"
                streams[key] = streams.get(key, 0.0) + daily / len(series)
                if name == "both":
                    markets.setdefault(r, {})[a] = summary(
                        daily, economy.trades(p, b.open, b.high, b.low)
                    )
    years = np.array([(EPOCH + timedelta(days=int(d))).year for d in days])
    empty = np.zeros((0, 6))
    portfolio = {
        k: {n: v for n, v in summary(x, empty).items() if n in ("sharpe", "total", "drawdown")}
        | dict(years=pd.Series(x).groupby(years).sum().round(4).rename(str).to_dict())
        for k, x in streams.items()
    }
    main_, plain, timed = (streams[f"{r}|both"] for r in (RULE, PLAIN, TIMED))
    options = (cfg.bootstrap_days, cfg.draws, base.seed)
    result = dict(
        rule=rule, first=str(EPOCH + timedelta(days=int(days[0]))),
        last=str(EPOCH + timedelta(days=int(days[-1]))), days=len(days),
        success=bool(sharpe(main_) > 0 and sharpe(main_) > sharpe(plain)),
        interval=interval(main_, None, *options),
        over_breakout=interval(main_, plain, *options),
        over_timed=interval(main_, timed, *options),
        portfolio=portfolio, markets=markets,
    )  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "daily.npz", days=days, **streams)  # type: ignore[arg-type]
    (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_oos.yaml"))
    parser.add_argument("--open-oos", action="store_true", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.config), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
