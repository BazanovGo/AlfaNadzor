"""Safeguards of the confirmation on new data. No results are computed here."""

from datetime import date
from pathlib import Path

import numpy as np
import pytest
import yaml

from fw.regimes import confirm, sizing

CONFIG = confirm.Settings.model_validate(
    yaml.safe_load(Path("configs/regimes_confirm.yaml").read_text("utf-8"))
)


def test_period_must_be_over_and_complete() -> None:
    row = [dict(query=dict(end="2028-12-15"))]
    confirm.ready(CONFIG, date(2028, 12, 16), row)
    with pytest.raises(ValueError, match="Рано"):
        confirm.ready(CONFIG, date(2028, 12, 15), row)
    with pytest.raises(ValueError, match="заканчиваться"):
        confirm.ready(CONFIG, date(2029, 1, 9), [dict(query=dict(end="2028-06-15"))])


def test_new_period_starts_after_the_used_holdout() -> None:
    used = yaml.safe_load(Path("configs/regimes_oos_data.yaml").read_text("utf-8"))["end"]
    assert CONFIG.first > used


def test_lock_allows_one_run(tmp_path: Path) -> None:
    confirm.lock(dict(rule="a"), tmp_path)
    with pytest.raises(ValueError, match="уже запускалась"):
        confirm.lock(dict(rule="a"), tmp_path)


def test_nothing_is_confirmed_after_a_failure() -> None:
    assert confirm.decide([True, False, True]) == ["подтверждено", "не подтверждено", "справочно"]


def test_shift_keeps_the_plain_mean_first() -> None:
    x = np.array([[[1.0, np.nan], [3.0, 5.0], [np.nan, 7.0]]])
    out = confirm.shift(x, np.array([1, 1, 4]), 50, 1)
    assert out.shape == (1, 51) and out[0, 0] == 4.0
    assert set(np.round(out[0], 6)) <= {3.0, 4.0, 7.0}


def test_second_rule_is_the_checked_one() -> None:
    size = sizing.Settings.model_validate(yaml.safe_load(CONFIG.sizing.read_text("utf-8")))
    assert size.windows == (10, 15, 20, 30, 40, 55) and size.cap == 4
