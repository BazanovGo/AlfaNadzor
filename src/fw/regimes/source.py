"""Where the profit of the fading exit rule comes from: entry, side, exit or spreading. IS only.

Every control keeps the rest of the rule and replaces one part with chance:
entry - the breakout signals are moved along the series by a random distance;
exit  - the same entries, holding times drawn from the rule's own holding times;
side  - the same trades, a random side for each of them;
bars  - the whole rule on shuffled bars.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numba import njit
from pydantic import Field

from fw.core.config import Model, digest
from fw.regimes import economy, indicators, stage2
from fw.regimes.exit_grid import portfolio, sharpe
from fw.regimes.journal import Journal

Array = np.ndarray
CONTROLS = ("entry", "exit", "side", "bars")


class Settings(Model):
    economy: Path
    timeframe: str
    runs: int = Field(ge=100)
    ages: tuple[int, ...]
    draws: int = Field(ge=1000)
    version: int


@njit(cache=True)
def held_for(cross: Array, segment: Array, bars: Array) -> Array:
    """Breakout entries, the k-th trade is closed after bars[k] bars whatever the price does."""
    out = np.zeros(len(cross))
    pos, left, k = 0.0, 0, 0
    for i in range(len(cross)):
        before = pos
        if i and segment[i] != segment[i - 1]:
            pos = before = 0.0
        if pos:
            left -= 1
            if left <= 0:
                pos = 0.0
                if cross[i] != -before:
                    continue
        if not pos and cross[i]:
            pos, left = cross[i], bars[k % len(bars)]
            k += 1
        out[i] = pos
    return out


def runs(target: Array, segment: Array) -> tuple[Array, Array]:
    """First bar and length of every trade in a target position."""
    new = np.r_[True, (target[1:] != target[:-1]) | (segment[1:] != segment[:-1])]
    start = np.flatnonzero(new)
    size = np.diff(np.r_[start, len(target)])
    use = target[start] != 0
    return start[use], size[use]


def aged(start: Array, side: Array, scale: Array, open_: Array, segment: Array, n: int) -> Array:
    """Signed return of every bar after the fill, in units of `scale`; empty after a data break."""
    at = start[:, None] + np.arange(1, n + 1)
    ok = at + 1 < len(open_)
    at = np.minimum(at, len(open_) - 2)
    ok &= segment[at + 1] == segment[start][:, None]
    r = (open_[at + 1] / open_[at] - 1) * side[:, None] / scale[:, None]
    return np.where(ok, r, np.nan)


def shape(position: Array, b: indicators.Bars) -> list[float]:
    """Trades, share of winners, average win to average loss, mean result in basis points."""
    t = economy.trades(position, b.open, b.high, b.low)[:, 3]
    win, lose = t[t > 0], t[t < 0]
    return [len(t), len(win) / len(t), float(win.mean() / -lose.mean()), float(t.mean() * 1e4)]


def folder(cfg: Settings, base: economy.Settings) -> tuple[Path, str]:
    config = digest([cfg.model_dump(mode="json"), base.model_dump(mode="json")])
    return stage2.ROOT / "stage5" / f"source-{config[:12]}", config


def study(asset: str, cfg: Settings) -> None:
    base = economy.settings(cfg.economy)
    where, config = folder(cfg, base)
    index = json.loads(Path("data/forts-index.json").read_text("utf-8"))
    row = next(r for r in index if r["asset"] == asset and r["tf"] == cfg.timeframe)
    journal = Journal(stage2.ROOT / "journal.db")
    journal.register(
        (("real", asset, cfg.timeframe, "stage5_fading_exit", "trade", f"random_{x}",
          base.window, "is", "source") for x in (*CONTROLS, "ages", "left")),
        config,
    )  # fmt: skip
    journal.db.close()
    s = stage2.load(row)
    b, seg, n = s.bars, s.segment, base.window
    top, low = (
        indicators.lag(indicators.top(b.high, n), 1),
        indicators.lag(indicators.low(b.low, n), 1),
    )
    cross = np.where(b.close > top, 1.0, np.where(b.close < low, -1.0, 0.0))
    adx, atr = indicators.adx(b, base.smoothing)["level"] * 100, b.atr(base.smoothing)
    ones = np.ones(len(cross))
    day = np.unique(s.day, return_inverse=True)[1]
    known = np.arange(len(day)) >= base.size_window

    def rule(signal: Array, x: stage2.Series, a: Array, u: Array) -> Array:
        return economy._managed(
            signal, x.bars.close, u, a, ones, x.segment, base.fading_bars, 0.0, 0.0, 0.0
        )

    def money(position: Array, x: stage2.Series = s) -> Array:
        return np.bincount(day, economy.flow(position, x.bars.open)).astype(np.float32)

    target = rule(cross, s, adx, atr)
    real = economy.held(target, seg) * known
    plain = economy.held(economy._follow(cross, ones > 0, seg), seg) * known
    start, bars = runs(target, seg)
    trade = np.cumsum(np.r_[1, np.diff(real) != 0])
    rng = np.random.default_rng(base.seed)
    out: dict[str, list[Array]] = {x: [] for x in CONTROLS}
    form: dict[str, list[list[float]]] = {x: [] for x in CONTROLS}
    held: dict[str, list[float]] = {x: [] for x in CONTROLS}
    for _ in range(cfg.runs):
        moved = np.roll(cross, rng.integers(base.size_window, len(cross) - base.size_window))
        x = stage2.shuffled(s, 1, rng)
        c = x.bars.close
        up = indicators.lag(indicators.top(x.bars.high, n), 1)
        down = indicators.lag(indicators.low(x.bars.low, n), 1)
        fresh = np.where(c > up, 1.0, np.where(c < down, -1.0, 0.0))
        fresh_adx = indicators.adx(x.bars, base.smoothing)["level"] * 100
        cases = dict(
            entry=(economy.held(rule(moved, s, adx, atr), seg) * known, s),
            exit=(economy.held(held_for(cross, seg, rng.permutation(bars)), seg) * known, s),
            side=(np.abs(real) * rng.choice([-1.0, 1.0], trade[-1] + 1)[trade], s),
            bars=(
                economy.held(rule(fresh, x, fresh_adx, x.bars.atr(base.smoothing)), x.segment)
                * known,
                x,
            ),
        )
        for name, (position, source) in cases.items():
            out[name].append(money(position, source))
            form[name].append(shape(position, source.bars))
            held[name].append(float((position != 0).mean()))
    use = (start >= base.size_window) & (start + 2 < len(cross))
    path = aged(start[use], target[start[use]], (atr / b.close)[start[use]], b.open, seg,
                cfg.ages[-1] - 1)  # fmt: skip
    where.mkdir(parents=True, exist_ok=True)
    extra: dict[str, Any] = {k: np.array(v) for k, v in out.items()}
    extra |= {f"form_{k}": np.array(v) for k, v in form.items()}
    extra |= {f"held_{k}": np.array(v) for k, v in held.items()}
    np.savez(
        where / f"{asset}.npz",
        real=money(real), plain=money(plain), days=np.unique(s.day),
        kept=money(np.where(real == plain, plain, 0)),
        left=money(np.where(real != plain, plain, 0)),
        ages=path, opened=s.day[start[use]], hold=bars[use],
        **extra,
        form_real=shape(real, b), form_plain=shape(plain, b),
        held_real=(real != 0).mean(), held_plain=(plain != 0).mean(),
    )  # fmt: skip


def holm(p: dict[str, float]) -> dict[str, float]:
    worst, out = 0.0, {}
    for i, (name, x) in enumerate(sorted(p.items(), key=lambda v: v[1])):
        worst = max(worst, min(1.0, x * (len(p) - i)))
        out[name] = worst
    return out


def means(values: Array, block: Array, draws: int, rng: np.random.Generator) -> list[float]:
    """Mean of a column set and its 95% interval over resampled calendar blocks."""
    code = np.unique(block, return_inverse=True)[1]
    total = np.bincount(code, np.nansum(values, axis=1))
    count = np.bincount(code, np.isfinite(values).sum(axis=1))
    pick = rng.integers(0, len(total), (draws, len(total)))
    z = total[pick].sum(axis=1) / count[pick].sum(axis=1)
    return [float(total.sum() / count.sum()), *map(float, np.quantile(z, [0.025, 0.975]))]


def infer(cfg: Settings) -> dict[str, Any]:
    base = economy.settings(cfg.economy)
    where, _ = folder(cfg, base)
    files = {a: np.load(where / f"{a}.npz") for a in base.assets}
    rng = np.random.default_rng(base.seed)
    streams = {k: portfolio(where, base.assets, k)[0] for k in ("real", "plain", "kept", "left")}
    whole = float(sharpe(streams["real"]))
    result: dict[str, Any] = dict(streams={}, controls={}, ages=[], assets={})
    for name, x in streams.items():
        result["streams"][name] = dict(
            sharpe=float(sharpe(x)), year=float(x.mean() * 252), risk=float(x.std() * 252**0.5)
        )
    p = {}
    for name in CONTROLS:
        z = sharpe(portfolio(where, base.assets, name)[0])
        p[name] = float((1 + (z >= whole).sum()) / (1 + len(z)))
        form = np.mean([f[f"form_{name}"].mean(axis=0) for f in files.values()], axis=0)
        result["controls"][name] = dict(
            mean=float(z.mean()), error=float(z.std() / len(z) ** 0.5),
            low=float(np.quantile(z, 0.025)), high=float(np.quantile(z, 0.975)),
            positive=float((z > 0).mean()), p=p[name], form=form.round(3).tolist(),
            held=float(np.mean([f[f"held_{name}"].mean() for f in files.values()])),
        )  # fmt: skip
    for name, level in holm(p).items():
        result["controls"][name]["p_adjusted"] = level
    for name in ("real", "plain"):
        form = np.mean([f[f"form_{name}"] for f in files.values()], axis=0)
        result["streams"][name] |= dict(
            form=form.round(3).tolist(),
            held=float(np.mean([f[f"held_{name}"] for f in files.values()])),
        )
    ages = np.concatenate([f["ages"] for f in files.values()])
    opened = np.concatenate([f["opened"] for f in files.values()]) // base.block_days
    hold = np.concatenate([f["hold"] for f in files.values()])
    inside = np.arange(ages.shape[1]) < hold[:, None]
    for first, last in zip(cfg.ages[:-1], cfg.ages[1:], strict=True):
        part, keep = ages[:, first - 1 : last - 1], inside[:, first - 1 : last - 1]
        result["ages"].append(
            dict(
                bars=[first, last - 1], all=means(part, opened, cfg.draws, rng),
                inside=means(np.where(keep, part, np.nan), opened, cfg.draws, rng),
                after=means(np.where(keep, np.nan, part), opened, cfg.draws, rng),
                alive=float(keep.mean()),
            )
        )  # fmt: skip
    for a, f in files.items():
        result["assets"][a] = dict(
            real=float(sharpe(f["real"])), plain=float(sharpe(f["plain"])),
            **{k: float(sharpe(f[k]).mean()) for k in CONTROLS},
        )  # fmt: skip
    days = np.unique(np.concatenate([f["days"] for f in files.values()]))
    table = np.zeros((len(files), len(days)))
    for i, f in enumerate(files.values()):
        table[i, np.searchsorted(days, f["days"])] = f["real"]
    pairs = np.corrcoef(table)[np.triu_indices(len(files), 1)]
    result["spread"] = dict(
        one=float(np.mean([v["real"] for v in result["assets"].values()])),
        together=whole, correlation=float(pairs.mean()),
    )  # fmt: skip
    best = np.sort(streams["real"])[::-1]
    result["top_days"] = {n: float(best[:n].sum() / best.sum()) for n in (10, 25, 50)}
    result["hold"] = np.quantile(hold, [0.1, 0.5, 0.9]).tolist() + [float(hold.mean())]
    (where / "result.json").write_text(json.dumps(result, indent=1), "utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_source.yaml"))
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
