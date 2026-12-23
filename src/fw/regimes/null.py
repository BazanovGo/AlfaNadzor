"""Null control: real IS returns of the same series in shuffled blocks. No price generator."""

from __future__ import annotations

import numpy as np


def shuffled(r: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    """Permute blocks of the valid returns and remove the common drift.

    Short blocks keep the distribution, short autocorrelation and part of the volatility
    clustering, but destroy trends longer than the block.
    """
    valid = r[~np.isnan(r)]
    if block < 1 or len(valid) < 4 * block:
        raise ValueError("Недостаточно доходностей для нулевой модели")
    valid = valid - valid.mean()
    starts = np.arange(0, len(valid), block)
    return np.concatenate([valid[a : a + block] for a in rng.permutation(starts)])


def signed(r: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    """Random sign for every block, in place: volatility keeps its order, trends do not."""
    valid = r[~np.isnan(r)]
    valid = valid - valid.mean()
    signs = rng.choice(np.array([-1.0, 1.0]), len(valid) // block + 1)
    return valid * np.repeat(signs, block)[: len(valid)]


def path(r: np.ndarray) -> np.ndarray:
    """Close index of a return sequence, one bar longer than the returns."""
    return np.exp(np.r_[0.0, np.cumsum(r)])
