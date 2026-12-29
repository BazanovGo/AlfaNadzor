"""Математика BB Cloud: сверка с прямым определением, тождества, отсутствие взгляда в будущее."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "BB Cloud"))
pytest.importorskip("numba")

import bb_core as B  # noqa: E402

CASES = [
    ("SMA", 20),
    ("EMA", 0.1),
    ("WMA", 20),
    ("PWMA", 60, 5.5),
    ("VWMA", 20),
    ("VIDYA", 12, 9),
    ("KAMA", 10, 2, 30),
    ("ZLEMA", 21),
    ("TEMA", 15),
]


def sample(size: int = 900) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    x = 100 * np.exp(np.cumsum(rng.standard_t(4, size)) * 0.004)
    return x, rng.integers(1, 500, size).astype(float)


def test_lines_match_direct_sums() -> None:
    x, v = sample()
    s, size = pd.Series(x), pd.Series(v)
    same = np.testing.assert_allclose
    same(B.line("SMA", x, v, 20)[0], s.rolling(20).mean(), rtol=1e-10)
    vwma = (s * size).rolling(20).sum() / size.rolling(20).sum()
    same(B.line("VWMA", x, v, 20)[0], vwma, rtol=1e-10)
    for kind, *p in CASES:
        if kind in ("VWMA", "VIDYA", "KAMA"):
            continue
        w = B.weights(kind, len(x), *p)
        assert w.sum() == pytest.approx(1, abs=1e-6)
        assert B.line(kind, x, v, *p)[0][-1] == pytest.approx(w @ x[::-1], rel=1e-9), kind


@pytest.mark.parametrize("case", [c for c in CASES if c[0] in B.RECURSIVE])
def test_adaptive_weights_and_own_variance(case: tuple) -> None:
    x, v = sample()
    kind, *p = case
    a, _ = B.speeds(kind, x, *p)
    w = B.recovered(a, len(x) - 1, len(x))
    mid, own = B.line(kind, x, v, *p)
    assert (w >= 0).all() and w.sum() == pytest.approx(1, abs=1e-3)
    past = x[::-1]
    assert mid[-1] == pytest.approx(w @ past, rel=1e-3)
    assert own[-1] == pytest.approx(w @ (past - mid[-1]) ** 2, rel=2e-2)


def test_finite_own_variance() -> None:
    x, v = sample()
    for kind, *p in [c for c in CASES if c[0] in B.FINITE]:
        mid, own = B.line(kind, x, v, *p)
        n = int(p[0])
        w = v[::-1][:n] / v[-n:].sum() if kind == "VWMA" else B.weights(kind, n, *p)
        assert own[-1] == pytest.approx(w @ (x[::-1][:n] - mid[-1]) ** 2, rel=1e-8), kind


def test_identities() -> None:
    x, v = sample()
    same = np.testing.assert_allclose
    same(B.line("PWMA", x, v, 30, 0)[0], B.line("SMA", x, v, 30)[0], rtol=1e-10)
    same(B.line("PWMA", x, v, 30, 1)[0], B.line("WMA", x, v, 30)[0], rtol=1e-12)
    same(B.line("VWMA", x, np.ones(len(x)), 30)[0], B.line("SMA", x, v, 30)[0], rtol=1e-12)
    mid, own = B.line("SMA", x, v, 30)
    # Согласованный вес у SMA — это обычные полосы Боллинджера.
    same(B.width("B", x, mid, own, 0), B.width("A", x, mid, own, 30), rtol=1e-7)
    # У EMA остаток от своей линии — это остаток от прошлой, умноженный на (1 − a).
    mid, own = B.line("EMA", x, v, 0.2)
    same(B.width("C", x, mid, own, 40)[90:], 0.8 * B.width("D", x, mid, own, 40)[90:], rtol=1e-9)


@pytest.mark.parametrize("case", CASES)
def test_causal_and_scale_free(case: tuple) -> None:
    x, v = sample()
    kind, *p = case
    other, volume = x.copy(), v.copy()
    other[600:] *= 3
    volume[600:] = 1
    for way in B.WIDTHS:
        if way == "B" and kind in B.SIGNED:
            continue

        def z(y: np.ndarray, size: np.ndarray, way: str = way) -> np.ndarray:
            mid, own = B.line(kind, y, size, *p)
            return B.score(y, mid, B.width(way, y, mid, own, 25))

        base = z(x, v)
        assert np.isfinite(base[400:]).all()
        np.testing.assert_array_equal(base[:600], z(other, volume)[:600])
        np.testing.assert_allclose(base[200:], z(7 * x + 50, v)[200:], rtol=1e-6, atol=1e-6)


def test_reach_of_price_is_bounded() -> None:
    """Когда линия и ширина считаются по одним весам, цена не уходит дальше √((1 − w₀) / w₀)."""
    x, v = sample(3000)
    x[2500:] *= 1.5
    for kind, *p in [("SMA", 10), ("EMA", 0.2), ("PWMA", 40, 6)]:
        mid, own = B.line(kind, x, v, *p)
        z = B.score(x, mid, B.width("B", x, mid, own, 0))
        w0 = B.weights(kind, 1000, *p)[0]
        limit = np.sqrt((1 - w0) / w0)
        assert np.nanmax(np.abs(z)) <= limit * (1 + 1e-9)
        assert np.nanmax(np.abs(z)) > 0.9 * limit
