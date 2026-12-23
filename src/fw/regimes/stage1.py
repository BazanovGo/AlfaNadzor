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
    close: np.ndarray, segment: np.ndarray, s: Settings, cut: float | None = None
) -> dict[str, np.ndarray]:
    """Signed scores of labels 1 and 2, and of label 3 when its split threshold is known."""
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
            if cut is not None and mode == "next" and n >= 2 * s.least:
                out[f"next_{n}_segments"] = labels.next_piece(r, sigma, segment, n, s.least, cut)
    if cut is not None:
        out["now_all_segments"] = labels.change_points(r, sigma, segment, s.least, cut)[1]
    return out


def split_threshold(paths: list[np.ndarray], s: Settings) -> float:
    """Smallest threshold with an acceptable density of false change points."""
    for cut in sorted(s.cuts):
        changes = bars = 0
        for close in paths:
            zero = np.zeros(len(close), dtype=int)
            r = labels.log_returns(close, zero)
            ids, _ = labels.change_points(
                r, labels.trailing_sigma(r, s.sigma_window), zero, s.least, cut
            )
            ids = ids[ids >= 0]
            changes += len(np.unique(ids)) - 1
            bars += len(ids)
        if bars and 1000 * changes / bars <= s.false_changes:
            return cut
    raise ValueError("Ни один порог сегментации не прошёл калибровку")


def shares(label: np.ndarray) -> dict[str, float]:
    x = label[~np.isnan(label)]
    return {n: float(np.mean(x == v)) for n, v in (("up", 1), ("down", -1), ("flat", 0))}


def study(q: Query, boundary: date, s: Settings) -> dict[str, Any]:
    close, segment, clock = prices(q, boundary)
    r = labels.log_returns(close, segment)
    rng = np.random.default_rng([s.seed, int(digest([q.tickers, q.tf])[:8], 16)])

    def draw() -> np.ndarray:
        return null.path(null.shuffled(r, s.null_block, rng)[: s.null_bars])

    fit = [draw() for _ in range(s.null_draws)]
    cut = split_threshold(fit, s)

    def pooled(paths: list[np.ndarray]) -> dict[str, np.ndarray]:
        found = [scores(p, np.zeros(len(p), dtype=int), s, cut) for p in paths]
        return {k: np.concatenate([f[k] for f in found]) for k in found[0]}

    calibrated = {
        k: float(np.nanquantile(np.abs(v), 1 - s.false_trend))
        for k, v in pooled(fit).items()
        if not k.endswith("displacement")
    }
    # Fresh draws: the control must not reuse the draws that set the thresholds.
    control = pooled([draw() for _ in range(s.null_draws)])
    real = scores(close, segment, s, cut)

    def expand(source: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {}
        for key, score in source.items():
            if key.endswith("displacement"):
                for k in s.k:
                    out[f"{key}_{k}"] = labels.classify(score, k)
            else:
                out[key] = labels.classify(score, calibrated[key])
        return out

    marks, noise = expand(real), expand(control)
    table = {}
    for key, label in marks.items():
        runs = labels.durations(label)
        table[key] = dict(
            n=int((~np.isnan(label)).sum()),
            real=shares(label),
            null=shares(noise[key]),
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
                names = [f"{mode}_{n}_displacement_{k}" for k in s.k] + [f"{mode}_{n}_scan", third]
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
