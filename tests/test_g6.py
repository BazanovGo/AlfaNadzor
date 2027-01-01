"""G6: лимит портфеля, выход из Short, деление результата по дням и числа Винса."""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "Ленты Боллинджера"), str(ROOT / "PSAR")]
pytest.importorskip("numba")
pytest.importorskip("scipy")

import g6  # noqa: E402
import g6_vince as W  # noqa: E402
import vince as V  # noqa: E402


def part(
    start: int, finish: int, first: int, leg: int = 0, asset: str = "Si", half: Any = None
) -> dict[str, Any]:
    t = pd.Timestamp("2020-01-06")
    at = pd.NaT if half is None else t + pd.Timedelta(hours=half)
    return {
        "asset": asset, "first": first, "leg": leg, "level": leg + 1, "partial": at,
        "start": t + pd.Timedelta(hours=start), "finish": t + pd.Timedelta(hours=finish),
    }  # fmt: skip


def test_limit_frees_only_strictly_later() -> None:
    rows = [part(0, 5, 0), part(5, 9, 1, asset="BR"), part(6, 9, 2, asset="NG")]
    assert g6.admit(pd.DataFrame(rows), 1, False).tolist() == [True, False, True]


def test_additions_need_first_entry_and_halves_free_room() -> None:
    rows = [part(0, 9, 0, half=3), part(1, 9, 1, asset="BR"), part(4, 9, 1, leg=1, asset="BR")]
    assert g6.admit(pd.DataFrame(rows), 1, True).tolist() == [True, False, False]
    rows = [part(0, 9, 0, half=3), part(1, 9, 1, half=3, asset="BR"), part(4, 9, 2, asset="NG")]
    assert g6.admit(pd.DataFrame(rows), 2, True).tolist() == [True, True, True]
    assert g6.admit(pd.DataFrame(rows), 2, False).tolist() == [True, True, False]


def short(close: list[float]) -> Any:
    c = np.array(close, float)
    n = len(c)
    return SimpleNamespace(
        low=np.full(n, 90.0), up=np.full(n, 110.0), cx=c, c=c, o=c, h=c + 1, l=c - 1,
        atr=np.full(n, 2.0), width=np.arange(n, 0, -1.0),
    )  # fmt: skip


def test_short_exit_extension_and_weak_check() -> None:
    k = short([100, 88, 85, 82, 80, 95, 95, 95, 95, 95, 95, 95, 95, 95])
    assert g6.leave_short(k, 0, 13, np.array([0]))[:2] == (5, False)
    # Повторный сигнал на баре 3 держит позицию, пока не уйдёт из окна в шесть баров
    assert g6.leave_short(k, 0, 13, np.array([0, 3]))[:2] == (10, True)
    weak = short([100, 88, 88, 89, 88, 88, 95, 95])
    assert g6.leave_short(weak, 0, 7, np.array([0]))[0] == 3


def test_days_add_up_with_half_and_roll() -> None:
    days = pd.DatetimeIndex(np.repeat(pd.date_range("2020-01-06", periods=3), 3))
    price = np.array([100, 101, 102, 104, 106, 108, 107, 105, 103], float)
    k: Any = SimpleNamespace(
        day=days, c=price, step=1.0, asset="Si", raw_open=price,
        b=pd.DataFrame({"roll": [False] * 5 + [True] + [False] * 3}),
    )  # fmt: skip
    t = pd.DataFrame([{
        "bar": 1, "end_bar": 8, "d": 1, "closing": False, "half_bar": 4, "entry": 100.5,
        "exit": 102.5, "partial_price": 105.0,
    }])  # fmt: skip
    x = W.by_days(t, k)
    assert x.gross.sum() == pytest.approx(0.5 * 4.5 + 0.5 * 2.0)
    assert x.legs.sum() == pytest.approx(
        1 + 0.5 + 0.5 + 1
    )  # вход, половина, остаток, переход половины
    assert x.gross.iloc[0] == pytest.approx(1.5)


def test_vince_numbers_on_coin() -> None:
    got = W.family(np.array([2.0, -1.0] * 50), "монета")
    assert got["f"] == pytest.approx(0.25, abs=1e-6)
    assert got["GHPR"] == pytest.approx((1.5 * 0.75) ** 0.5)
    assert got["AHPR"] == pytest.approx(1.125)
    assert got["EGM"] == pytest.approx((1.125**2 - 0.375**2) ** 0.5)


def test_reinvest_once_a_quarter() -> None:
    days = 4
    one = np.ones(days)
    got = {
        name: V._account(
            np.arange(days), np.arange(days), one, one > 0, one > 0, one, one * 1e-9, days, 100.0,
            one * 0.5, 0.0, False, False, False, np.array(period),
        )[0]
        for name, period in (("день", [0, 1, 2, 3]), ("квартал", [0, 0, 1, 1]))
    }  # fmt: skip
    assert got["день"] == pytest.approx(100 * 1.5 ** np.arange(1, 5))
    assert got["квартал"] == pytest.approx([150, 200, 300, 400])


def test_future_paths_reinvest_like_the_account(monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.full(300, 0.01)
    monkeypatch.setattr(V, "REINVEST", "день")
    assert V.paths(x, 0.5, 1, 2)[1][0, -1] == pytest.approx(1.01**126)
    monkeypatch.setattr(V, "REINVEST", "квартал")
    assert V.paths(x, 0.5, 1, 2)[1][0, -1] == pytest.approx(1.63**2)
