"""Размер позиции по Винсу: примеры из книги и счёт, проверенный прямым проходом."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "PSAR"), str(ROOT / "BB Cloud"), str(ROOT / "MA")]
pytest.importorskip("numba")

import vince as V  # noqa: E402


@pytest.fixture(autouse=True)
def every_day(monkeypatch: pytest.MonkeyPatch) -> None:
    """test_g6 переключает общий модуль на квартал, здесь проверяется ежедневный пересчёт."""
    monkeypatch.setattr(V, "REINVEST", "день")


def test_best_f_matches_book_and_grid() -> None:
    assert V.best_f(np.array([2.0, -1.0])) == pytest.approx(0.25, abs=1e-6)
    x = np.array([9.0, 18, 7, 1, 10, -5, -3, -17, -7])
    grid = np.linspace(0.001, 0.999, 999)
    twr = [np.prod(1 + f * x / 17) for f in grid]
    assert V.best_f(x) == pytest.approx(grid[int(np.argmax(twr))], abs=0.001)
    assert V.best_f(x) == pytest.approx(0.24, abs=0.005)
    assert V.best_f(np.array([1.0, -2.0])) == 0


def test_share_of_best_trades() -> None:
    assert V.gone(np.array([10.0, 1, 1, -2, -3])) == pytest.approx(20)
    assert np.isnan(V.gone(np.array([1.0, -2])))


def direct(pnl, unit, margin, cash, q, reserve):  # type: ignore[no-untyped-def]
    """Сделка k открыта в дни k и k+1: прибыль первого и второго дня."""
    n: dict[int, float] = {}
    days, wealth, equity = len(unit) + 1, [], cash
    for d in range(days):
        held = sum(n[k] * margin[k] for k in (d - 1,) if k in n)
        if d < len(unit):
            room = max(equity * (1 - reserve) - held, 0) // margin[d]
            n[d] = min(equity * q // unit[d], room)
        equity += sum(n[k] * pnl[k, d - k] for k in (d - 1, d) if k in n)
        wealth.append(equity)
    return wealth, [n[k] for k in range(len(unit))]


def test_account_matches_direct_pass() -> None:
    rng = np.random.default_rng(3)
    size = 60
    pnl, unit = rng.normal(5, 300, (size, 2)), rng.uniform(500, 4000, size)
    margin = rng.uniform(3000, 40000, size)
    rows = sorted((k + j, k, j) for k in range(size) for j in (0, 1))
    day, trade = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    gain = np.array([pnl[k, j] for _, k, j in rows])
    first, last = np.array([r[2] == 0 for r in rows]), np.array([r[2] == 1 for r in rows])
    out = V._account(
        day, trade, gain, first, last, unit, margin, size + 1, 1e5, np.full(size, 0.1), 0.2, False, True, False,
        np.arange(size + 1),
    )  # fmt: skip
    wealth, n = direct(pnl, unit, margin, 1e5, 0.1, 0.2)
    np.testing.assert_allclose(out[0], wealth)
    np.testing.assert_allclose(out[2], n)
    assert out[3] > 0


def test_paths_with_known_answer() -> None:
    deep, wealth = V.paths(np.full(100, 0.001), 1, 1, 50, 12)
    assert deep.max() == 0
    np.testing.assert_allclose(wealth[:, -1], 1.001**252)
