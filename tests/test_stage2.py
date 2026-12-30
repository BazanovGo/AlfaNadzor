"""Stage 2 mechanics. Quotes come only from the AlgoPack IS cache, noise checks arithmetic."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fw.regimes import indicators as ind
from fw.regimes.inference import Group, step_down
from fw.regimes.journal import Journal
from fw.regimes.stage2 import Series, Settings, _count, folds, load, probabilities, shuffled, study

INDEX = Path("data/forts-index.json")


@pytest.fixture(scope="module")
def series() -> Series:
    rows = json.loads(INDEX.read_text("utf-8")) if INDEX.exists() else []
    row = next((r for r in rows if r.get("tf") == "H1"), None)
    if row is None:
        pytest.skip("Нужен ряд H1 профиля configs/regimes.yaml")
    return load(row)


def head(b: ind.Bars, n: int) -> ind.Bars:
    return ind.Bars(b.open[:n], b.high[:n], b.low[:n], b.close[:n], b.volume[:n], b.day[:n])


@pytest.mark.parametrize("period", [4, 30, 200])
def test_no_instrument_reads_the_future(series: Series, period: int) -> None:
    full = head(series.bars, 5000)
    cuts = (2999, 4321)
    for name in ind.INSTRUMENTS:
        parts = [list(ind.features(head(full, n), name, period, 250)) for n in cuts]
        for k, (output, derivative, x) in enumerate(ind.features(full, name, period, 250)):
            for n, part in zip(cuts, parts, strict=True):
                assert np.allclose(x[:n], part[k][2], rtol=1e-8, atol=1e-8, equal_nan=True), (
                    name, output, derivative,
                )  # fmt: skip


def test_formulas_match_independent_calculation(series: Series) -> None:
    b = head(series.bars, 4000)
    c, h, lo, v = (pd.Series(x) for x in (b.close, b.high, b.low, b.volume))
    p, tail = 14, slice(1000, None)

    def same(a: np.ndarray, x: pd.Series) -> None:
        assert np.allclose(a[tail], x.to_numpy()[tail], rtol=1e-6, atol=1e-9, equal_nan=True)

    def out(name: str, key: str, n: int = p) -> np.ndarray:
        return ind.INSTRUMENTS[name][1](b, n)[key]

    d = c.diff()
    up, down = (x.clip(lower=0).ewm(alpha=1 / p, adjust=False).mean() for x in (d[1:], -d[1:]))
    same(out("rsi", "level"), (2 * up / (up + down) - 1).reindex(c.index))
    top, bottom = h.rolling(p).max(), lo.rolling(p).min()
    same(out("stochastic", "k"), 2 * (c - bottom) / (top - bottom) - 1)
    same(out("efficiency", "level"), (c - c.shift(p)).abs() / d.abs().rolling(p).sum())
    same(out("bollinger", "place"), (c - c.rolling(p).mean()) / (2 * c.rolling(p).std(ddof=0)))
    typical = (h + lo + c) / 3
    mad = typical.rolling(p).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    same(out("cci", "level"), (typical - typical.rolling(p).mean()) / (0.015 * mad))
    same(out("obv", "balance"), (np.sign(d) * v).rolling(p).sum() / v.rolling(p).sum())
    tr = pd.concat([h - lo, (h - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    path = tr.rolling(p).sum() / (top - bottom)
    same(out("choppiness", "level"), np.log10(path) / np.log10(p))
    t = [
        (lambda s, r: s * np.sqrt((p - 2) / (1 - r * r)) / s * r if s else np.nan)(1, r)
        for r in np.log(c).rolling(p).corr(pd.Series(np.arange(len(c), dtype=float)))
    ]
    same(out("regression_slope", "t"), pd.Series(t))


def test_probabilities_use_only_the_past() -> None:
    cfg = Settings.model_validate(
        yaml.safe_load(Path("configs/regimes_stage2.yaml").read_text("utf-8"))
    )
    day = np.repeat(np.arange(16436, 16436 + 1500), 4)
    f = folds(day, cfg)
    rng = np.random.default_rng(1)
    code, y = rng.integers(4, size=len(day)), rng.integers(3, size=len(day)).astype(np.int8)
    reach = 20
    train = f.train(reach)
    years = np.unique(f.year[f.year > 0])
    changed = y.copy()
    start = np.flatnonzero(f.year[f.block] == years[-1])[0]
    changed[start - reach :] = 0  # labels that could overlap the last test year
    a, b = (
        probabilities(_count(f.block, code, x, f.count, 4), train, cfg.prior) for x in (y, changed)
    )
    assert np.array_equal(a, b)
    first = np.flatnonzero(f.year == years[-1])[0]
    assert f.block[start - reach] >= train[first]


def test_common_correction_keeps_family_error() -> None:
    rng = np.random.default_rng(2)
    hits = 0
    for i in range(40):
        x = rng.standard_t(4, (120, 52))
        y = rng.standard_normal((80, 13))
        groups = [
            Group(np.arange(120), x, np.arange(52)),
            Group(np.arange(120, 200), y, np.arange(39, 52)),
        ]
        hits += int((step_down(groups, 200, 400, 0.05, i)[1] <= 0.05).any())
    assert hits <= 6
    x[:3] += 1.5
    assert (step_down(groups, 200, 400, 0.05, 1)[1][:3] <= 0.05).all()


def test_trial_must_be_registered(
    series: Series, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    j = Journal(tmp_path / "j.db")
    key = ("real", "NG", "H1", "rsi", "level", "level", 14, "next_1_scan", "alone")
    j.register([key, key], "a")
    j.register([key], "b")
    assert j.count() == 2 and j.registered("real", "NG", "H1", "a") == {key[3:]}
    monkeypatch.setattr(Journal, "register", lambda *_: None)
    monkeypatch.setattr("fw.regimes.stage2.Journal", lambda _: j)
    monkeypatch.setattr("fw.regimes.stage2.load", lambda _: series)
    row = next(r for r in json.loads(INDEX.read_text("utf-8")) if r.get("tf") == "D1")
    cfg = Settings.model_validate(
        yaml.safe_load(Path("configs/regimes_stage2.yaml").read_text("utf-8"))
        | dict(logit_rows=1000, horizons=[1], now_lengths=[20], scan_from=20)
    )
    if not (Path("data/regimes/stage1") / f"{row['asset']}_1440min.json").exists():
        pytest.skip("Нужны результаты этапа 1")
    with pytest.raises(ValueError, match="не записано в журнал"):
        study(row, cfg)


def test_strict_control_keeps_only_the_multiset_of_bars(series: Series) -> None:
    s = shuffled(series, 1, np.random.default_rng(1))
    a, b = (np.diff(np.log(x.bars.close)) for x in (series, s))
    # Every shuffled return exists in the source, up to the common drift that was removed.
    drift = np.median(np.sort(a)[1:-1] - np.sort(b)[1:-1])
    pool = np.sort(a)
    place = np.clip(np.searchsorted(pool, b + drift), 1, len(pool) - 1)
    gap = np.minimum(np.abs(pool[place] - b - drift), np.abs(pool[place - 1] - b - drift))
    assert np.quantile(gap, 0.999) < 1e-5
    assert not np.allclose(a, b, atol=1e-5) and np.array_equal(series.day, s.day)
