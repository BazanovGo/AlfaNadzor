"""Parabolic SAR on the cached AlgoPack demo week. No generated prices."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fw.agent import PointStudy
from fw.core import strategies
from fw.data import read
from fw.data.series import views
from fw.features import psar
from fw.strategies import Views, checked

STUDY = PointStudy.model_validate(yaml.safe_load(Path("configs/demo.yaml").read_text("utf-8")))
CLASSIC = {"start": 0.02, "step": 0.02, "maximum": 0.2}
cached = pytest.mark.skipif(
    not (Path("data") / STUDY.data.key / "manifest.json").exists(), reason="Нужен кэш demo.yaml"
)


@pytest.fixture(scope="module")
def data() -> Views:
    return views(STUDY.data, read(STUDY.data, before=STUDY.oos_from), ())


@pytest.mark.parametrize(
    "bad", [{"start": 0.0}, {"step": 0.0}, {"start": 0.3}, {"maximum": float("nan")}]
)
def test_parameters(bad: dict[str, float]) -> None:
    empty = pd.Series(dtype=float)
    with pytest.raises(ValueError, match="maximum"):
        psar(empty, empty, **{**CLASSIC, **bad})


@cached
@pytest.mark.parametrize(
    ("start", "step", "maximum"),
    [(0.02, 0.02, 0.2), (0.001, 0.001, 0.01), (0.05, 0.01, 0.1), (0.01, 0.1, 1.0), (0.1, 0.1, 0.1)],
)
def test_matches_talib(data: Views, start: float, step: float, maximum: float) -> None:
    talib = pytest.importorskip("talib")
    bars = data["BR"]
    ours = psar(bars.high, bars.low, start, step, maximum)
    side = [start, step, maximum]
    signed = talib.SAREXT(bars.high, bars.low, 0, 0, *side, *side)
    np.testing.assert_allclose(ours.sar * ours.side, signed, rtol=0, atol=1e-9)
    if start == step:
        plain = talib.SAR(bars.high, bars.low, step, maximum)
        np.testing.assert_allclose(ours.sar, plain, rtol=0, atol=1e-9)


@cached
def test_phase_rules(data: Views) -> None:
    bars = data["BR"]
    x = psar(bars.high, bars.low, **CLASSIC).iloc[1:]
    bars = bars.iloc[1:]
    flip = x.side.ne(x.side.shift()).iloc[1:]
    touched = np.where(
        x.side.shift() > 0, bars.low <= x.ahead.shift(), bars.high >= x.ahead.shift()
    )
    assert flip.any() and np.array_equal(flip, touched[1:])
    assert x.af.iloc[1:][flip].eq(CLASSIC["start"]).all() and x.af.max() <= CLASSIC["maximum"]
    assert (x.sar.where(x.side > 0, -np.inf) <= bars.low).all()
    assert (x.sar.where(x.side < 0, np.inf) >= bars.high).all()


@cached
def test_no_future(data: Views) -> None:
    short = {k: v.iloc[:400] for k, v in data.items()}
    target = checked(strategies.get("psar"), short, CLASSIC)["BR"]
    assert set(target) == {-1.0, 0.0, 1.0} and target.iloc[0] == 0
