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


def test_trades_match_a_plain_loop() -> None:
    """Входы, выходы, издержки и переход контракта против пошагового счёта."""
    pytest.importorskip("talib")
    import bb_trade as T
    from psar_research import Asset

    x, volume = sample()
    n = len(x)
    index = pd.date_range("2020-01-01", periods=n, freq="4h", tz="Europe/Moscow")
    b = pd.DataFrame({"open": np.append(x[0], x[:-1]), "close": x, "volume": volume}, index=index)
    b["high"], b["low"] = b[["open", "close"]].max(axis=1) + 0.1, b[["open", "close"]].min(axis=1)
    b["roll"] = np.arange(n) % 200 == 199
    b["old_open"] = np.where(b.roll, b.open + 1.5, b.open)
    b["secid"] = b.roll.cumsum().astype(str)
    factor = (b.old_open / b.open).where(b.roll, 1.0).cumprod()
    for c in ("open", "high", "low", "close"):
        b["s_" + c] = b[c] * factor
    a, hold, step = Asset(b, 0.5), 10, 0.5
    signal = np.random.default_rng(3).choice([0, 0, 0, 1, -1], n)
    at = T.entries(signal, hold)
    assert (np.diff(at) >= hold).all()
    gross, paid, daily = T.fills(a, at, signal[at], hold)
    opens, old = b.open.to_numpy(), b.old_open.to_numpy()
    for t, g, p in zip(at, gross, paid, strict=True):
        total, cost, price = 0.0, 2, opens[t + 1]
        for i in range(t + 2, t + 2 + hold):
            last = i == t + 1 + hold
            if b.roll.iloc[i]:
                total += old[i] - price
                price = opens[i]
                cost += 0 if last else 2
            else:
                total += opens[i] - price
                price = opens[i]
            if last:
                break
        assert g == pytest.approx(signal[t] * total / step)
        assert p == cost
    assert (daily * a.scale).sum() == pytest.approx((gross - paid).sum())


def test_third_close_uses_only_the_past() -> None:
    pytest.importorskip("talib")
    import bb_trade as T

    z = np.array([0, 2.1, 2.2, 2.3, 2.4, 0, -2, -2.5, -3, -3, 1])
    assert T.third(z).tolist() == [0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0]
    for stop in range(3, len(z)):
        assert (T.third(z[:stop]) == T.third(z)[:stop]).all()


def test_stop_matches_a_plain_loop() -> None:
    """Стоп внутри бара, разрыв через стоп, новый вход и издержки против пошагового счёта."""
    pytest.importorskip("talib")
    from bb_grid import trade

    rng = np.random.default_rng(4)
    n, hold, step = 3000, 7, 0.5
    o = 100 + rng.normal(0, 1, n).cumsum() * 0.3
    c = o + rng.normal(0, 0.4, n)
    h, low = np.maximum(o, c) + 0.1, np.minimum(o, c) - 0.1
    atr, unit, roll = np.full(n, 0.6), np.full(n, step), np.arange(n) % 150 == 149
    move = np.append(np.diff(o), 0) / step
    signal, code = rng.choice([0, 0, 1, -1], n), np.arange(n) // 14
    for stop, cost in [(1.0, 1.0), (2.0, 2.0)]:
        pnl, got = trade(
            signal, hold, stop, atr, unit, o, h, low, move, roll, code, code[-1] + 1, cost
        )
        want, free, gaps = [], 0, 0
        for t in range(n - hold - 2):
            if t < free or not signal[t]:
                continue
            side, price = signal[t], o[t + 1]
            level, total, length = price - side * stop * 0.6, -2 * cost, hold
            leave = o[t + 1 + hold]
            for i in range(t + 1, t + 1 + hold):
                total -= 2 * cost if i > t + 1 and roll[i] else 0
                if side * (o[i] - level) <= 0:
                    leave, length, gaps = o[i], i - t, gaps + 1
                    break
                if low[i] <= level <= h[i]:
                    leave, length = level, i - t
                    break
            want.append((t, total + side * (leave - price) / step, length))
            free = t + length
        assert gaps > 5
        assert np.allclose(np.array(got)[:, :3], want)
        assert pnl.sum() == pytest.approx(sum(w[1] for w in want))


def test_neighbours_are_averaged_inside_the_grid() -> None:
    pytest.importorskip("talib")
    import bb_grid as G

    v = np.arange(len(G.GRID), dtype=float)
    cube, near = v.reshape(G.SHAPE), G.around(v).reshape(G.SHAPE)
    assert near[5, 5, 2] == pytest.approx(cube[4:7, 4:7, 1:4].mean())
    assert near[0, 0, 0] == pytest.approx(cube[:2, :2, :2].mean())


def test_weekend_result_moves_to_monday() -> None:
    pytest.importorskip("talib")
    from bb_oos import weekdays

    x = pd.Series(np.arange(1.0, 11), index=pd.date_range("2025-03-05", periods=10))
    got = weekdays(x)
    assert got.index.dayofweek.max() == 4
    assert got["2025-03-10"] == 4 + 5 + 6
    assert got.sum() == x.sum()
