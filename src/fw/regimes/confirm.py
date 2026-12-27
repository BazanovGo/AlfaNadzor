"""One confirmation of the frozen rule on data after the holdout. Criteria are in the config.

--rehearse runs the same code on the last five years of IS: it checks the program, not the rule.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import Field

from fw.core.config import Model, digest
from fw.regimes import economy, sizing, source, stage2
from fw.regimes.exit_grid import sharpe
from fw.regimes.journal import Journal
from fw.regimes.oos import EPOCH, interval, same_history, summary

Array = np.ndarray
MAIN, SECOND, PLAIN = "main", "second", "breakout"


class Settings(Model):
    economy: Path
    sizing: Path
    index: Path
    timeframe: str
    first: date
    last: date
    ages: tuple[int, int]
    later: tuple[int, int]
    alpha: float = Field(gt=0, lt=0.5)
    version: int


def shift(values: Array, block: Array, draws: int, seed: int) -> Array:
    """Resampled means of the columns, whole calendar blocks at a time. First row is the data."""
    code = np.unique(block, return_inverse=True)[1]
    n = int(code.max()) + 1
    total = np.array([np.bincount(code, np.nansum(v, axis=1), n) for v in values])
    count = np.array([np.bincount(code, np.isfinite(v).sum(axis=1), n) for v in values])
    pick = np.random.default_rng(seed).integers(0, n, (draws, n))
    pick = np.vstack([np.arange(n), pick])
    return total[:, pick].sum(axis=2) / count[:, pick].sum(axis=2)


def decide(passed: list[bool]) -> list[str]:
    """Fixed order: nothing after the first failure can be confirmed."""
    out, open_ = [], True
    for x in passed:
        out.append(("подтверждено" if x else "не подтверждено") if open_ else "справочно")
        open_ = open_ and x
    return out


def evaluate(
    series: dict[str, stage2.Series], first: int, cfg: Settings,
    base: economy.Settings, size: sizing.Settings,
) -> tuple[dict[str, Any], dict[str, Array]]:  # fmt: skip
    days = np.unique(np.concatenate([s.day[s.day >= first] for s in series.values()]))
    streams = {k: np.zeros(len(days)) for k in (MAIN, SECOND, PLAIN)}
    turnover = dict.fromkeys(streams, 0.0)
    markets: dict[str, Any] = {}
    paths, opened, holds = [], [], []
    for asset, s in series.items():
        b, late = s.bars, s.day >= first
        place = np.searchsorted(days, s.day[late])
        found = sizing.targets(s, size, base)
        rules = {MAIN: found["base"], SECOND: found["both"]}
        rules[PLAIN] = economy.decisions(s, base)["breakout"]
        for name, x in rules.items():
            position = economy.held(x, s.segment) * late
            daily = np.bincount(place, economy.flow(position, b.open)[late], len(days))
            streams[name] += daily / len(series)
            turnover[name] += float(np.abs(np.diff(position, prepend=0.0)).sum()) / len(series)
            if name == MAIN:
                markets[asset] = summary(daily, economy.trades(position, b.open, b.high, b.low))
        start, bars = source.runs(found["base"], s.segment)
        use = (s.day[start] >= first) & (start + 2 < len(b.close))
        start, bars = start[use], bars[use]
        scale = (b.atr(base.smoothing) / b.close)[start]
        side = found["base"][start]
        paths.append(source.aged(start, side, scale, b.open, s.segment, cfg.later[1]))
        opened.append(s.day[start] // base.block_days)
        holds.append(bars)
    path, block, hold = np.concatenate(paths), np.concatenate(opened), np.concatenate(holds)
    age = np.arange(1, path.shape[1] + 1)
    inside = age <= hold[:, None]
    window = (age >= cfg.ages[0]) & (age <= cfg.ages[1])
    later = (age >= cfg.later[0]) & (age <= cfg.later[1])
    drift, after, rest = shift(
        np.array(
            [
                np.where(inside & window, path, np.nan),
                np.where(~inside & window, path, np.nan),
                np.where(later, path, np.nan),
            ]
        ),
        block, base.draws, base.seed,
    )  # fmt: skip
    options = (size.bootstrap_days, base.draws, base.seed)
    result: dict[str, Any] = dict(rules={}, markets=markets)
    for name, x in streams.items():
        info = summary(x, np.zeros((0, 6)))
        result["rules"][name] = dict(
            sharpe=info["sharpe"], total=info["total"], drawdown=info["drawdown"],
            turnover=round(turnover[name], 1),
            zero_cost_bps=round(float(x.sum()) / turnover[name] * 1e4, 2),
        )  # fmt: skip
    level = interval(streams[MAIN], None, *options)
    gain = interval(streams[SECOND], streams[MAIN], *options)
    p_drift = float((drift[1:] <= 0).mean())
    score = {k: float(sharpe(x)) for k, x in streams.items()}

    def spread(z: Array) -> list[float]:
        return [round(float(v), 4) for v in (z[0], *np.quantile(z[1:], [0.025, 0.975]))]

    passed = [
        score[MAIN] > 0 and level[2] < cfg.alpha and score[MAIN] > score[PLAIN],
        bool(drift[0] > 0 and p_drift < cfg.alpha and drift[0] > after[0]),
        score[SECOND] > score[MAIN] and gain[2] < cfg.alpha,
    ]
    names = ("основное правило", "сдвиг после пробоя", "второе правило")
    result |= dict(
        verdict=dict(zip(names, decide(passed), strict=True)),
        main=dict(interval=level[:2], p=level[2]),
        over_breakout=interval(streams[MAIN], streams[PLAIN], *options),
        drift=dict(inside=spread(drift), after=spread(after), later=spread(rest), p=p_drift),
        second=dict(gain=score[SECOND] - score[MAIN], interval=gain[:2], p=gain[2]),
        first=str(EPOCH + timedelta(days=int(days[0]))),
        last=str(EPOCH + timedelta(days=int(days[-1]))), days=len(days), trades=len(hold),
    )  # fmt: skip
    return result, streams | dict(days=days)


def ready(cfg: Settings, today: date, rows: list[dict[str, Any]]) -> None:
    """The period must be over and the download must cover exactly the registered dates."""
    if today <= cfg.last:
        raise ValueError(f"Рано: проверка разрешена после {cfg.last}")
    if any(r["query"]["end"] != str(cfg.last) for r in rows):
        raise ValueError(f"Данные должны заканчиваться {cfg.last}")


def lock(receipt: dict[str, Any], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with (folder / "regimes-confirm.json").open("x", encoding="utf-8") as f:
            json.dump(receipt, f)
    except FileExistsError:
        raise ValueError("Проверка уже запускалась. Второй раз её проводить нельзя") from None


def run(cfg: Settings) -> dict[str, Any]:
    base, size = economy.settings(cfg.economy), sizing.Settings.model_validate(
        yaml.safe_load(cfg.sizing.read_text("utf-8"))
    )  # fmt: skip
    if date.today() <= cfg.last:
        raise ValueError(f"Рано: проверка разрешена после {cfg.last}")
    index = {
        r["asset"]: r for r in json.loads(cfg.index.read_text("utf-8")) if r["tf"] == cfg.timeframe
    }
    rows = [index[a] for a in base.assets]
    ready(cfg, date.today(), rows)
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "src", "configs"], capture_output=True, text=True
    )
    if dirty.returncode or dirty.stdout.strip():
        raise ValueError("Сначала сохраните правило и код в Git")
    first = (cfg.first - EPOCH).days
    beyond = str(cfg.last + timedelta(days=1))
    series = {r["asset"]: stage2.load(r | {"oos_from": beyond}) for r in rows}
    for r in json.loads(Path("data/oos-index.json").read_text("utf-8")):
        if r["asset"] in series:
            known = stage2.load(r | {"oos_from": str(cfg.first)})
            same_history(series[r["asset"]], known, first)
    for asset, s in series.items():
        if s.day.max() < (cfg.last - EPOCH).days - 7:
            raise ValueError(f"История {asset} обрывается раньше конца периода")
    rule = digest([x.model_dump(mode="json") for x in (cfg, base, size)])
    lock(dict(rule=rule, data=[digest(r["query"]) for r in rows]), Path("data/locks"))
    journal = Journal(stage2.ROOT / "journal.db")
    journal.register(
        (("confirm", a, cfg.timeframe, f"confirm_{x}", "trade", "both", base.window, "confirm",
          "economy") for a in base.assets for x in (MAIN, SECOND, PLAIN, "drift")),
        rule,
    )  # fmt: skip
    journal.db.close()
    result, streams = evaluate(series, first, cfg, base, size)
    folder = stage2.ROOT / "confirm"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "daily.npz", **streams)  # type: ignore[arg-type]
    (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
    return result


def rehearse(cfg: Settings) -> tuple[dict[str, Any], dict[str, Array]]:
    base = economy.settings(cfg.economy)
    size = sizing.Settings.model_validate(yaml.safe_load(cfg.sizing.read_text("utf-8")))
    index = json.loads(Path("data/forts-index.json").read_text("utf-8"))
    series = {
        r["asset"]: stage2.load(r)
        for a in base.assets
        for r in index
        if r["asset"] == a and r["tf"] == cfg.timeframe
    }
    return evaluate(series, (date(2020, 1, 1) - EPOCH).days, cfg, base, size)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_confirm.yaml"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--open", action="store_true", help="Единственный запуск на новых данных")
    mode.add_argument("--rehearse", action="store_true", help="Проверка программы на IS")
    args = parser.parse_args()
    cfg = Settings.model_validate(yaml.safe_load(args.config.read_text("utf-8")))
    result = run(cfg) if args.open else rehearse(cfg)[0]
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
