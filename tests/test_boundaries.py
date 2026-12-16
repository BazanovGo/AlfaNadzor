import json
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fw.cli import main
from fw.core.security import inspect_notebook
from fw.core.statistics import adjusted, significant
from fw.data.forts import Profile


def test_empty_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["controls", "--quick"]) != 0
    assert "AlgoPack" in capsys.readouterr().err


def test_no_defaults(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["fetch", "--source", "algopack"]) != 0
    assert "--tickers" in capsys.readouterr().err


def test_no_secret_in_report() -> None:
    for key in ["metadata", "outputs", "source"]:
        doc = {"cells": [{key: ["/".join(("", "home", "somebody", "project"))]}]}
        with pytest.raises(ValueError):
            inspect_notebook(json.loads(json.dumps(doc)))


def test_profile() -> None:
    p = Profile.load(Path("configs/forts.yaml"))
    assert p.start < p.oos_from < p.end and min(p.timeframes.values()) == p.base_minutes
    assert all(v % p.base_minutes == 0 for v in p.timeframes.values())


@given(st.integers(max_value=0))
def test_no_zero_trial_count(n: int) -> None:
    import numpy as np

    with pytest.raises(ValueError):
        adjusted(np.empty(0), n, 0.0, 99, 0)


def test_adjusted_p_is_mandatory() -> None:
    with pytest.raises(KeyError):
        significant({"dsr": 1.0}, 0.05, 0.95)
