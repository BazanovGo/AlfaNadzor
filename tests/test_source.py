from pathlib import Path

import pytest

from fw.sources.moex import authorization


def test_missing_key_is_explicit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MOEX_ALGOPACK_KEY", raising=False)
    with pytest.raises(ValueError, match="MOEX_ALGOPACK_KEY"):
        authorization()
