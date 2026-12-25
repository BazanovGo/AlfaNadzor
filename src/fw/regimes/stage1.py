"""Stage 1: reference labels on IS, their agreement and the null control."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import Field

from fw.core import Query
from fw.core.config import Model, digest
from fw.data import manifest, read
from fw.data.series import continuous
from fw.regimes import labels, null


class Settings(Model):
    sigma_window: int = Field(ge=20)
    now_lengths: tuple[int, ...]
    horizons: tuple[int, ...]
    k: tuple[float, ...]
    false_trend: float = Field(gt=0, lt=0.5)
    false_changes: float = Field(gt=0)
    least: int = Field(ge=5)
    cuts: tuple[float, ...]
    null_block: int = Field(ge=1)
    null_draws: int = Field(ge=2)
    null_bars: int = Field(ge=1000)
    seed: int
    penalties: tuple[float, ...]
    sign_draws: int = Field(ge=1)
    matched_k: float = Field(gt=0)
    bootstrap: int = Field(ge=100)


def prices(q: Query, boundary: date) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """Forward-linked close. Excluded periods split the history into separate segments."""
    bars = continuous(q, read(q, before=boundary), q.tickers[0])
    if bars.tradedate.max() >= boundary:
        raise ValueError("В разметку попал период OOS")
    excluded = bars.excluded.astype(bool)
    segment = excluded.ne(excluded.shift(fill_value=False)).cumsum()[~excluded]
    bars = bars[~excluded]
    return bars.signal_close.to_numpy(float), segment.to_numpy(int), bars.index


def scores(
    close: np.ndarray, segment: np.ndarray, s: Settings, cut: float, penalty: float
) -> dict[str, np.ndarray]:
    """Signed scores of all labels."""
    r = labels.log_returns(close, segment)
    sigma = labels.trailing_sigma(r, s.sigma_window)
    known = np.isfinite(sigma)
    out = {}
    for mode, lengths in (("now", s.now_lengths), ("next", s.horizons)):
        for n in lengths:
            out[f"{mode}_{n}_displacement"] = labels.displacement(close, sigma, segment, n, mode)
            if n >= 5:
                scan = labels.scan_score(close, segment, n, mode)
                out[f"{mode}_{n}_scan"] = np.where(known, scan, np.nan)
            if mode == "next" and n >= 2 * s.least:
                out[f"next_{n}_segments"] = labels.next_piece(r, sigma, segment, n, s.least, cut)
    out["now_all_segments"] = labels.change_points(r, sigma, segment, s.least, cut)[1]
    out["now_all_optimal"] = labels.optimal_points(r, sigma, segment, s.least, penalty)[1]
    return out


def split_threshold(
    paths: list[np.ndarray],
    s: Settings,
    values: tuple[float, ...],
    split: Callable[..., tuple[np.ndarray, np.ndarray]],
) -> float:
    """Smallest threshold with an acceptable density of false change points."""
    for cut in sorted(values):
        changes = bars = 0
        for close in paths:
            zero = np.zeros(len(close), dtype=int)
            r = labels.log_returns(close, zero)
            ids, _ = split(r, labels.trailing_sigma(r, s.sigma_window), zero, s.least, cut)
            ids = ids[ids >= 0]
            changes += len(np.unique(ids)) - 1
            bars += len(ids)
        if bars and 1000 * changes / bars <= s.false_changes:
            return cut
    raise ValueError("Ни один порог сегментации не прошёл калибровку")


def shares(label: np.ndarray) -> dict[str, float]:
    x = label[~np.isnan(label)]
    return {n: float(np.mean(x == v)) for n, v in (("up", 1), ("down", -1), ("flat", 0))}


def excess(real: np.ndarray, noise: np.ndarray, block: int, s: Settings) -> list[float] | None:
    """95% block bootstrap interval of the trend share above the control."""
    rng = np.random.default_rng(s.seed)
    draws = []
    for label in (real, noise):
        x = np.abs(label[~np.isnan(label)])
        count = len(x) // block
        if count < 20:
            return None
        means = x[: count * block].reshape(count, block).mean(axis=1, dtype=float)
        draws.append(np.array([rng.choice(means, count).mean() for _ in range(s.bootstrap)]))
    low, high = np.quantile(draws[0] - draws[1], [0.025, 0.975])
    return [float(low), float(high)]


def study(q: Query, boundary: date, s: Settings) -> dict[str, Any]:
    close, segment, clock = prices(q, boundary)
    r = labels.log_returns(close, segment)
    rng = np.random.default_rng([s.seed, int(digest([q.tickers, q.tf])[:8], 16)])

    def draw() -> np.ndarray:
        return null.path(null.shuffled(r, s.null_block, rng)[: s.null_bars])

    fit = [draw() for _ in range(s.null_draws)]
    cut = split_threshold(fit, s, s.cuts, labels.change_points)
    penalty = split_threshold(fit, s, s.penalties, labels.optimal_points)

    def pooled(paths: list[np.ndarray]) -> dict[str, np.ndarray]:
        found = [scores(p, np.zeros(len(p), dtype=int), s, cut, penalty) for p in paths]
        return {k: np.concatenate([f[k] for f in found]) for k in found[0]}

    noise_fit = pooled(fit)

    def allowed(key: str) -> float:
        """False trend share of displacement on the same window, the longest one for 'all'."""
        mode, n, _ = key.split("_")
        n = str(max(s.now_lengths)) if n == "all" else n
        z = noise_fit[f"{mode}_{n}_displacement"]
        return float(np.mean(np.abs(z[~np.isnan(z)]) > s.matched_k))

    calibrated = {}
    for key, v in noise_fit.items():
        if not key.endswith("displacement"):
            calibrated[key] = float(np.nanquantile(np.abs(v), 1 - s.false_trend))
            calibrated[f"{key}_matched"] = float(np.nanquantile(np.abs(v), 1 - allowed(key)))
    # Fresh draws: the control must not reuse the draws that set the thresholds.
    control = pooled([draw() for _ in range(s.null_draws)])
    # Second control: the order of volatility is kept, only the direction is random.
    steady = [null.path(null.signed(r, s.null_block, rng)) for _ in range(s.sign_draws)]
    real = scores(close, segment, s, cut, penalty)

    def expand(source: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {}
        for key, score in source.items():
            if key.endswith("displacement"):
                for k in s.k:
                    out[f"{key}_{k}"] = labels.classify(score, k)
            else:
                for name in (key, f"{key}_matched"):
                    out[name] = labels.classify(score, calibrated[name])
        return out

    marks, noise = expand(real), expand(control)
    # Full-length draws: only compact class codes are kept, scores of M1 do not fit in memory.
    parts = []
    for p in steady:
        found = expand(scores(p, np.zeros(len(p), dtype=int), s, cut, penalty))
        parts.append({k: v.astype(np.float16) for k, v in found.items()})
    calm = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    table = {}
    for key, label in marks.items():
        runs = labels.durations(label)
        window = key.split("_")[1]
        block = 5000 if window == "all" else max(250, 5 * int(window))
        table[key] = dict(
            n=int((~np.isnan(label)).sum()),
            real=shares(label),
            null=shares(noise[key]),
            signed=shares(calm[key]),
            excess=excess(label, noise[key], block, s),
            excess_signed=excess(label, calm[key], block, s),
            duration={
                name: dict(
                    runs=len(v),
                    median=float(np.median(v)) if len(v) else None,
                    p90=float(np.quantile(v, 0.9)) if len(v) else None,
                )
                for name, v in (("up", runs[1]), ("down", runs[-1]), ("flat", runs[0]))
            },
        )

    def agreement(source: dict[str, np.ndarray]) -> dict[str, float | None]:
        out = {}
        for mode, lengths in (("now", s.now_lengths), ("next", s.horizons)):
            for n in lengths:
                third = "now_all_segments" if mode == "now" else f"next_{n}_segments"
                names = [f"{mode}_{n}_displacement_{k}" for k in s.k]
                for base in (f"{mode}_{n}_scan", third, "now_all_optimal"):
                    if mode == "now" or not base.startswith("now"):
                        names += [base, f"{base}_matched"]
                names = [x for x in names if x in source]
                for i, a in enumerate(names):
                    for b in names[i + 1 :]:
                        if "displacement" not in b:
                            out[f"{a}|{b}"] = labels.kappa(source[a], source[b])
        return out

    sigma = labels.trailing_sigma(r, s.sigma_window)
    change = {}
    for h in s.horizons:
        x = labels.strengthening(close, sigma, segment, h)
        x = x[~np.isnan(x)]
        change[str(h)] = dict(n=len(x), stronger=float(np.mean(x > 0)) if len(x) else None)
    return dict(
        asset=q.tickers[0],
        tf=q.tf,
        sample="IS",
        bars=len(close),
        first=str(clock[0]),
        last=str(clock[-1]),
        cutoff=str(boundary),
        checksum=manifest(q)["checksum"],
        split_threshold=cut,
        penalty=penalty,
        thresholds=calibrated,
        labels=table,
        kappa=agreement(marks),
        kappa_null=agreement(noise),
        strengthening=change,
    )


def _job(args: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    row, body = args
    q = Query.model_validate(row["query"])
    try:
        out = study(q, date.fromisoformat(row["oos_from"]), Settings.model_validate(body))
        return out | {"short": row.get("short")}
    except ValueError as exc:
        return dict(asset=row["asset"], tf=row["tf"], blocked=str(exc))


def main(run: Callable[..., Any] = _job) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/regimes_labels.yaml"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    body = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = Settings.model_validate(body)
    index = Path("data/forts-index.json")
    if not index.exists():
        print("Нет кэша AlgoPack. Выполните alfanadzor fetch --profile configs/regimes.yaml")
        return 1
    rows = [r for r in json.loads(index.read_text(encoding="utf-8")) if "query" in r]
    out = Path("data/regimes")
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, [(r, body) for r in rows]))
    path = out / f"stage1-{digest(settings.model_dump(mode='json'))[:12]}.json"
    report = dict(settings=body, sample="IS", results=results)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    blocked = [r for r in results if "blocked" in r]
    for r in blocked:
        print(r["asset"], r["tf"], r["blocked"])
    print(f"{path}: рядов {len(results)}, заблокировано {len(blocked)}")
    return int(not results or bool(blocked))


if __name__ == "__main__":
    raise SystemExit(main())
