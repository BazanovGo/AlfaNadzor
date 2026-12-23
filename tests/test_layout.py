import json
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

from fw.reporting import rule_text
from fw.reporting.catalog import rebuild
from fw.reporting.layout import locate, next_stem, strategy_folder


def test_strategy_folders() -> None:
    assert strategy_folder("ma_cross") == "SMA" and strategy_folder("rsi") == "RSI"
    assert strategy_folder("../rsi.v2") == "RSI_V2"
    with pytest.raises(ValueError):
        strategy_folder("..")
    for name in ("ma_cross", "donchian", "reversion", "momentum"):
        rule, plain = rule_text(name)
        assert "docstring" not in rule and "Простыми" not in rule and len(plain) > 80


def test_locate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for p in ("SMA/01_a", "RSI/01_a", "RSI/02_b", "03_early"):
        (Path("notebooks") / p).mkdir(parents=True)
    assert locate("SMA/01_a") == Path("notebooks/SMA/01_a")
    assert locate("02_b") == Path("notebooks/RSI/02_b")
    assert locate("03_early") == Path("notebooks/03_early")
    for bad in ("01_a", "missing", "../data", "SMA/..", "SMA/01_a/x", ""):
        with pytest.raises(ValueError):
            locate(bad)
    assert next_stem(Path("notebooks/RSI"), "c") == "03_c"
    assert next_stem(Path("notebooks/SMA"), "c") == "02_c"


def test_pages_keep_research_notes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Page text only. No market results are simulated, both periods stay empty."""
    monkeypatch.chdir(tmp_path)

    def add(folder: str, stem: str, **extra: Any) -> None:
        card: dict[str, Any] = dict(
            name=stem, folder=folder, rule="Правило.", tickers=["BR"], tf="H1", first="a", last="b"
        )
        card |= dict(trials=1, unit="RUB", params={}, metrics={}, label="IS_ONLY", reason="x | y")
        path = Path("notebooks") / folder / f"{stem}.ipynb"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"metadata": {"alfanadzor": card | extra}}), encoding="utf-8")

    add("RSI", "01_one")
    rebuild()
    page = Path("notebooks/RSI/README.md")
    page.write_text(page.read_text(encoding="utf-8") + "\nМой вывод\n", encoding="utf-8")
    add("RSI", "02_two")
    add("SMA", "01_one")
    rebuild()
    text = page.read_text(encoding="utf-8")
    assert "Мой вывод" in text and "02_two.ipynb" in text and text.count("# RSI\n") == 1
    assert "data/explore/RSI/02_two.ipynb" in text
    index = Path("notebooks/README.md").read_text(encoding="utf-8")
    assert "RSI/README.md" in index and "SMA/README.md" in index
    before = text
    rebuild()
    assert page.read_text(encoding="utf-8") == before


def test_trade_pages_may_be_published(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend("tools")
    allowed_in_notebooks = import_module("run_checks").allowed_in_notebooks

    for name in ("01_x_p01.md", "01_x_p01.png", "01_x.csv"):
        assert allowed_in_notebooks(Path("notebooks/SMA/trades") / name)
    for bad in ("trades/01_x.parquet", "01_x/trades.csv", "bars.csv", "trades/raw/01.csv"):
        assert not allowed_in_notebooks(Path("notebooks/SMA") / bad)
