from pathlib import Path

import pytest

from fw.agent import DEMO, invoke
from fw.mcp_server import config


def test_local_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MOEX_ALGOPACK_KEY", raising=False)
    result = invoke(["setup"])
    assert result["ok"] and not result["result"]["key_present"]
    file = config("demo")
    assert file.read_text(encoding="utf8") == DEMO
    file.write_text(DEMO + "# preserve\n", encoding="utf8")
    assert invoke(["setup"])["ok"] and "preserve" in file.read_text(encoding="utf8")
    with pytest.raises(ValueError):
        config("../demo")
    with pytest.raises(ValueError):
        config("demo.yaml")
    assert invoke(["points", "--config", str(file)])["exit_code"] == 2
