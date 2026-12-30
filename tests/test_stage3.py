"""Stage 3 mechanics. Noise checks arithmetic, quotes come only from the AlgoPack IS cache."""

import json
from pathlib import Path

import numpy as np
import pytest

from fw.regimes import stage2
from fw.regimes.duplicates import groups, informational, medoids, settings, spearman
from fw.regimes.stage3 import CODES, higher, select

INDEX = Path("data/forts-index.json")
CONFIG, BASE = settings(Path("configs/regimes_stage3.yaml"))


def test_duplicates_are_grouped() -> None:
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal((2, 4000))
    x = np.array([a, np.exp(a), -a + 0.1 * b, b, a**2]).astype(np.float32)
    rank, info = spearman(x), informational(x)
    # The square is invisible to the rank correlation and visible to mutual information.
    assert rank[0, 4] < 0.1 < 0.7 < info[0, 4] and info[0, 3] < 0.1
    found = groups(np.maximum(rank, info), 0.7)
    assert found[0] == found[1] == found[2] != found[3]
    assert len(medoids(rank, found)) == len(np.unique(found))


def noise(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    codes = rng.integers(10, size=(100, 8000)).astype(np.int8)
    return codes, np.repeat(np.arange(40), 200), rng.random(8000)


def test_selection_finds_signal_and_stops_on_noise() -> None:
    f = np.zeros(8000)
    hits = 0
    for seed in range(20):
        codes, block, u = noise(seed)
        hits += bool(select(codes, block, (u < 0.5).astype(float), f, 1, 12.5, CONFIG))
    assert hits <= 4
    codes, block, u = noise(99)
    p = 0.5 + 0.12 * np.sign(codes[7] - 4.5) + 0.12 * np.sign(codes[30] - 4.5)
    chosen = [j for j, _ in select(codes, block, (u < p).astype(float), f, 1, 12.5, CONFIG)]
    assert sorted(chosen[:2]) == [7, 30] and len(chosen) <= 3
    assert codes.max() < CODES


@pytest.mark.parametrize("minutes", [60, 1440, 0])
def test_higher_timeframe_uses_only_closed_bars(minutes: int) -> None:
    rows = json.loads(INDEX.read_text("utf-8")) if INDEX.exists() else []
    row = next((r for r in rows if r.get("tf") == "M10"), None)
    if row is None:
        pytest.skip("Нужен ряд M10 профиля configs/regimes.yaml")
    s = stage2.load(row)

    def head(n: int) -> stage2.Series:
        b = s.bars
        cut = [x[:n] for x in (b.open, b.high, b.low, b.close, b.volume, b.day)]
        return stage2.Series(
            type(b)(*cut), s.segment[:n], s.day[:n], s.hour[:n], s.stamp[:n]
        )  # fmt: skip

    bars, last = higher(head(20000), minutes)
    for n in (9999, 10003, 10007, 15011):
        part, place = higher(head(n), minutes)
        assert np.array_equal(place, last[:n])
        k = place[-1] + 1
        for name in ("open", "high", "low", "close", "volume"):
            assert np.array_equal(getattr(part, name)[:k], getattr(bars, name)[:k])
