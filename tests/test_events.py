"""Price targets, breakouts and participants' data. Arithmetic plus the AlgoPack IS cache."""

import json
from pathlib import Path

import numpy as np
import pytest

from fw.regimes import participants, stage2
from fw.regimes.events import Event, earlier, events, settings, touches

INDEX = Path("data/forts-index.json")
CONFIG, _, BASE = settings(Path("configs/regimes_events.yaml"))


@pytest.fixture(scope="module")
def series() -> stage2.Series:
    rows = json.loads(INDEX.read_text("utf-8")) if INDEX.exists() else []
    row = next((r for r in rows if r.get("tf") == "H1"), None)
    if row is None:
        pytest.skip("Нужен ряд H1 профиля configs/regimes.yaml")
    return stage2.load(row)


def test_touches_start_from_the_next_open() -> None:
    o = np.array([100.0, 101.0, 102.0, 100.0, 100.0, 100.0])
    h, lo = o + np.array([0, 0.5, 0.2, 3.5, 0, 0]), o - np.array([0, 0.2, 2.5, 0, 0, 0])
    unit, seg = np.ones(6), np.zeros(6, dtype=np.int64)
    up, down, best, worst = touches(o, h, lo, unit, seg, np.array([1.0, 2.0]), 3)
    # From the open 101 of bar 1: +1.2 and -1.5 in bar 2, +2.5 in bar 3.
    assert up[:, 0].tolist() == [2, 3] and down[:, 0].tolist() == [2, 0]
    assert best[0] == pytest.approx(2.5) and worst[0] == pytest.approx(1.5)
    assert np.isnan(best[3:]).all()
    assert earlier(up[0], down[0])[0] == -1 and earlier(up[1], down[1])[0] == 1


def test_events_match_a_direct_scan(series: stage2.Series) -> None:
    found: dict[str, Event] = events(series, CONFIG, BASE, 50)
    b, rng = series.bars, np.random.default_rng(1)
    e = found["first_2"].y
    for i in rng.choice(np.flatnonzero(e >= 0), 200, replace=False):
        a, u = b.open[i + 1], b.unit[i]
        up = np.flatnonzero(b.high[i + 1 : i + 51] >= a + 2 * u - 1e-9 * a)
        down = np.flatnonzero(b.low[i + 1 : i + 51] <= a - 2 * u + 1e-9 * a)
        first = [x[0] if len(x) else 99 for x in (up, down)]
        assert bool(e[i]) == (first[0] < first[1])
    lasts, turns = found["trend_lasts"].y, found["trend_reverses"].y
    assert not ((lasts == 1) & (turns == 1)).any()
    assert not ((lasts >= 0) & (found["flat_breaks"].y >= 0)).any()


def test_participants_are_used_after_the_delay() -> None:
    found = {"x": (np.array([10, 15, 20]) + 5, np.array([1.0, 2.0, 3.0]))}
    out = participants.align(found, np.array([14, 15, 19, 20, 26, 9000]))["x"]
    assert np.isnan(out[0]) and out[1:5].tolist() == [1, 1, 2, 3] and np.isnan(out[5])


def test_participants_do_not_read_the_future(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = json.loads(INDEX.read_text("utf-8")) if INDEX.exists() else []
    ready = [
        r
        for r in rows
        if r.get("tf") == "H1" and participants.table(r["asset"], "futoi") is not None
    ]
    if not ready:
        pytest.skip("Нужны данные участников: python -m fw.sources.participants")
    from fw.sources.participants import schedule

    asset, days = ready[0]["asset"], schedule(ready[0])
    contracts = days["first"].to_numpy()
    original = participants.table
    full = participants.features(asset, days.tradedate.to_numpy(), contracts)
    cut = int(np.median(full["people_net"][0]))
    monkeypatch.setattr(
        participants, "table",
        lambda a, n: None if (x := original(a, n)) is None else x[x.stamp < cut].reset_index(drop=True),
    )  # fmt: skip
    part = participants.features(asset, days.tradedate.to_numpy(), contracts)
    assert part.keys() == full.keys()
    for name, (t, x) in part.items():
        assert np.array_equal(t, full[name][0][: len(t)])
        assert np.allclose(x, full[name][1][: len(t)], rtol=1e-6, atol=1e-7, equal_nan=True), name
