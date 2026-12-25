"""Stage 6 safeguards: a frozen rule, one lock and an unchanged history."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from test_economy import walk

from fw.regimes import economy, exit_grid, oos

CONFIG = oos.Settings.model_validate(
    yaml.safe_load(Path("configs/regimes_oos.yaml").read_text("utf-8"))
)
BASE = economy.settings(CONFIG.economy)


def test_frozen_rule_is_the_grid_variant() -> None:
    grid = exit_grid.Settings.model_validate(
        yaml.safe_load(Path("configs/regimes_exit_grid.yaml").read_text("utf-8"))
    )
    s = walk()
    found = oos.targets(s, BASE, CONFIG.hold_bars)
    same = exit_grid.positions(s, grid)[0][grid.variants.index((20, 14, 3))]
    assert np.array_equal(found[oos.RULE], same)
    cross = np.array([0, 1, 0, 0, 0, 0, -1, 0, 1.0])
    seg = np.zeros(9, int)
    assert oos._timed(cross, seg, 3).tolist() == [0, 1, 1, 1, 0, 0, -1, -1, 1]


def test_lock_accepts_only_the_same_rule_and_data(tmp_path: Path) -> None:
    first = oos.lock(CONFIG, BASE, ["a"], tmp_path)
    assert oos.lock(CONFIG, BASE, ["a"], tmp_path) == first
    for cfg, keys in ((CONFIG, ["b"]), (CONFIG.model_copy(update={"hold_bars": 15}), ["a"])):
        with pytest.raises(ValueError, match="OOS"):
            oos.lock(cfg, BASE, keys, tmp_path)


def test_changed_history_is_refused() -> None:
    whole, known = walk(), walk(stop=2100)
    first = int(known.day.max()) + 1
    oos.same_history(whole, known, first)
    whole.bars.close[100] *= 1.001
    with pytest.raises(ValueError, match="close"):
        oos.same_history(whole, known, first)
