"""Stage 4 mechanics: online state estimates must not depend on later bars."""

from pathlib import Path

import numpy as np

from fw.regimes.models import bayesian, filtered, run_length, settings, shrink
from fw.regimes.stage3 import loss

CONFIG = settings(Path("configs/regimes_models.yaml"))


def test_online_states_do_not_read_the_future() -> None:
    rng = np.random.default_rng(1)
    x = np.r_[rng.normal(0, 1, 300), rng.normal(1.5, 1, 300)]
    length, level = run_length(x, 0.01, 300)
    part = run_length(x[:400], 0.01, 300)
    assert np.array_equal(length[:400], part[0]) and np.array_equal(level[:400], part[1])
    assert length[299] > 100 > 40 > length[320] and level[-1] > 0.7
    like, move = rng.normal(size=(500, 3)), np.full((3, 3), 0.05) + np.eye(3) * 0.85
    start = np.full(3, 1 / 3)
    whole = filtered(like, start, move)
    assert np.array_equal(whole[:200], filtered(like[:200], start, move))
    assert np.allclose(whole.sum(axis=1), 1)


def test_prior_keeps_the_base_on_noise_and_finds_signal() -> None:
    rng = np.random.default_rng(2)
    x, base = rng.normal(size=(6000, 20)), np.zeros(6000)
    chance = 1 / (1 + np.exp(-0.5 * x[:, 3]))
    for y, helps in (((rng.random(6000) < 0.5), False), ((rng.random(6000) < chance), True)):
        t = y.astype(float)
        out = bayesian(x[:4000], t[:4000], base[:4000], 2900, 3000, x[4000:], base[4000:], CONFIG)
        gain = (loss(t[4000:], base[4000:]) - loss(t[4000:], out)).mean()
        assert (gain > 0.01) == helps and gain > -0.01
    assert shrink(t, base, np.zeros(6000)) == 0
