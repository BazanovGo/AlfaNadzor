"""Regime model and report helpers on small hand-made arrays, no market data and no results."""

import numpy as np

from fw.regimes import regime_model, report


def test_verdict_says_unknown_when_probabilities_are_close() -> None:
    p = np.array([[0.1, 0.2, 0.7], [0.45, 0.4, 0.15], [0.2, 0.6, 0.2]])
    assert regime_model.verdict(p, 0.1).tolist() == [2, 3, 1]


def test_delay_counts_from_the_start_of_a_regime() -> None:
    y = np.array([1, 1, 2, 2, 2, 1, 0, 0, 1])
    call = np.array([1, 1, 1, 2, 2, 1, 1, 1, 1])
    late, missed = regime_model.delays(call, y, 5)
    assert late == [0, 1, 0, 0, 0, 0]
    assert missed == 1


def test_survival_drops_the_cut_runs() -> None:
    state = np.array([1, 1, 1, 2, 2, 1, 0, 1, 1])
    out = regime_model.survival(state, 3)
    assert out["trend"] == [1.0, 0.5, 0.0, 0.0]  # runs of 2 and 1
    assert out["flat"] == [1.0, 0.0, 0.0, 0.0]


def test_schedule_uses_only_closed_bars() -> None:
    day = 1440
    stamp = np.concatenate([np.arange(600, 660, 10) + day * d for d in range(6)]).astype(np.int64)
    size = np.random.default_rng(1).random(len(stamp))
    whole = regime_model._schedule(stamp, size)
    for n in (7, 13, 20):
        part = regime_model._schedule(stamp[:n], size[:n])
        assert all(np.array_equal(a[:n], b) for a, b in zip(whole, part, strict=True))
    assert whole[0][11] == day - 50  # the night break seen after this minute the day before


def test_overfitting_separates_skill_from_noise() -> None:
    rng = np.random.default_rng(3)
    noise = rng.normal(size=(20, 1000))
    skill = noise.copy()
    skill[7] += 0.5
    assert report.overfitting(skill, 8) == 0
    assert 0.2 < report.overfitting(noise, 8) < 0.9
