import json
from pathlib import Path

import pytest

from fw.agent import DEMO, invoke
from fw.mcp_server import config
from fw.releases import FILES, ROOT, download


def test_local_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MOEX_ALGOPACK_KEY", raising=False)
    result = invoke(["setup", "--quotes", "none"])
    assert result["ok"] and not result["result"]["key_present"]
    file = config("demo")
    assert file.read_text(encoding="utf8") == DEMO
    file.write_text(DEMO + "# preserve\n", encoding="utf8")
    assert invoke(["setup", "--quotes", "none"])["ok"] and "preserve" in file.read_text(
        encoding="utf8"
    )
    with pytest.raises(ValueError):
        config("../demo")
    with pytest.raises(ValueError):
        config("demo.yaml")
    assert invoke(["points", "--config", str(file)])["exit_code"] == 2


def test_corrupt_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    ROOT.mkdir(parents=True)
    bad = ROOT / "BR_demo.zip"
    bad.write_bytes(bytes(FILES["BR_demo"][0]))
    with pytest.raises(ValueError, match="SHA-256"):
        download("BR_demo")
    assert bad.exists()


def test_offline_demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    source = next(
        (
            p.resolve()
            for p in (ROOT / "BR_demo.zip", Path("data/quote_export/BR_demo.zip"))
            if p.exists()
        ),
        None,
    )
    if source is None:
        pytest.skip("Run alfanadzor setup --quotes demo")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MOEX_ALGOPACK_KEY", raising=False)
    ROOT.mkdir(parents=True)
    shutil.copyfile(source, ROOT / source.name)
    for _ in range(2):
        assert invoke(["setup", "--quotes", "demo"])["ok"]
    result = invoke(["points", "--config", "configs/demo.yaml"])["result"]
    assert result["bars"] == 2078 and result["gross_points"] == pytest.approx(-2.85)
    folder = Path("notebooks/CONTROL")
    stem = Path(result["public_notebook"]).stem
    page = (folder / "README.md").read_text(encoding="utf8")
    for link in (f"{stem}.ipynb", f"figures/{stem}.png", f"figures/{stem}_trades.png"):
        assert link in page and (folder / link).is_file()
    assert "CONTROL/README.md" in Path("notebooks/README.md").read_text(encoding="utf8")
    explorer = Path(result["notebook"])
    assert explorer == Path("data/explore/CONTROL") / f"{stem}.ipynb" and explorer.is_file()
    public = json.loads((folder / f"{stem}.ipynb").read_text(encoding="utf8"))
    outputs = json.dumps([c.get("outputs") for c in public["cells"]])
    assert "image/png" in outputs and "entry_price" in outputs
    from fw.reporting.explore import load_explorer

    assert result["stage"] == "research" and result["questions"]
    assert "Вердикт" not in page and (folder / f"figures/{stem}_patterns.png").is_file()
    # Every trade is listed once, on a page with its chart.
    import pandas as pd

    ledger = pd.read_parquet(folder / stem / "trades.parquet")
    listed = (folder / f"trades/{stem}_p01.md").read_text(encoding="utf8")
    assert (folder / f"trades/{stem}_p01.png").is_file() and f"trades/{stem}_p01.md" in page
    assert listed.count("| BRJ3 |") == len(ledger)
    assert f"| {ledger.entry_price.iloc[0]:g} |" in listed
    assert len(pd.read_csv(folder / f"trades/{stem}.csv")) == len(ledger)
    assert "## Простыми словами" in page and "Главное за минуту" in page
    detail = load_explorer(f"CONTROL/{stem}").window(0)
    assert not detail["raw"].empty and detail["trade"].secid == "BRJ3"
