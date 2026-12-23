"""Local stdio only. No shell, arbitrary filenames, uploads or credentials in tool inputs."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml

from fw.agent import PointStudy, doctor
from fw.core.config import Study, digest
from fw.core.security import inspect_text


def config(name: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", name):
        raise ValueError("Use a config stem")
    p = Path("configs") / (name + ".yaml")
    if p.resolve() != Path.cwd() / p or not p.is_file():
        raise ValueError("Unknown configuration")
    obj = yaml.safe_load(p.read_text(encoding="utf-8-sig"))
    study = Study.model_validate(obj) if "cash" in obj else PointStudy.model_validate(obj)
    if getattr(study, "plugins", ()) or study.data.source != "algopack":
        raise ValueError("AlgoPack only, plugins disabled")
    return p


def call(action: str, name: str) -> dict[str, Any]:
    path = config(name)
    # Children must not inherit the protocol stdin, on Windows they block on its pending read.
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "fw.cli", action, "--config", str(path), "--json"],
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=7200,
    )
    if not proc.stdout:
        return dict(ok=False, exit_code=proc.returncode)
    return dict(json.loads(proc.stdout))


def serve() -> None:
    # Initialize native BLAS before stdio worker threads on Windows.
    if sys.platform == "win32":
        from importlib import import_module

        import_module("scipy.linalg")
    from mcp.server.fastmcp import FastMCP

    from fw import strategies as builtins
    from fw.core import strategies

    assert builtins
    app = FastMCP("AlfaNadzor")

    @app.tool()
    def get_status() -> dict[str, Any]:
        """Check dependencies, credentials presence and available local YAML names."""
        return dict(**doctor(), configs=sorted(p.stem for p in Path("configs").glob("*.yaml")))

    @app.tool()
    def list_strategies() -> list[str]:
        """Registered strategy names and point accounting control."""
        return ["control", *strategies.names()]

    @app.tool()
    def list_instruments(name: str = "demo") -> list[str]:
        """Instruments of a saved config, e.g. demo."""
        return list(yaml.safe_load(config(name).read_text(encoding="utf-8-sig"))["data"]["tickers"])

    @app.tool()
    def check_data_quality(name: str = "demo") -> dict[str, Any]:
        """Verify AlgoPack partition checksums and return quality counts."""
        from fw.core import Query
        from fw.data import quality, read

        obj = yaml.safe_load(config(name).read_text(encoding="utf-8-sig"))
        q = Query.model_validate(obj["data"])
        return dict(quality(q, read(q, before=date.fromisoformat(str(obj["oos_from"])))))

    @app.tool()
    def analyze_portfolio(names: list[str]) -> dict[str, Any]:
        """Cross-study IS portfolio for locked, optimized studies."""
        if not 2 <= len(names) <= 10:
            raise ValueError("2–10 names")
        args = [x for n in names for x in ("--config", str(config(n)))]
        p = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "fw.cli", "deep", *args, "--json"],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=7200,
        )
        return dict(json.loads(p.stdout))

    @app.tool()
    def download_data(name: str = "demo") -> dict[str, Any]:
        """Fetch configured AlgoPack bars using local credentials. Writes the local cache."""
        return call("fetch", name)

    @app.tool()
    def run_backtest(
        name: str = "demo", unit: Literal["points", "RUB"] = "points"
    ) -> dict[str, Any]:
        """Run IS gross point study or strict RUB backtest. Writes local reports."""
        return call("points" if unit == "points" else "backtest", name)

    @app.tool()
    def optimize_strategy(name: str) -> dict[str, Any]:
        """Only with explicit authorization: locks selection and opens final OOS."""
        return call("optimize", name)

    @app.tool()
    def research(
        name: str,
        action: Literal[
            "controls", "analyze", "patterns", "deep", "falsify", "notebook", "verdict"
        ],
    ) -> dict[str, Any]:
        """Analyze includes Walk Forward, Monte Carlo and PBO. Falsify uses OOS. Verdict only when the user asks. Writes local reports."""
        return call(action, name)

    @app.tool()
    def get_report(
        name: str = "demo", kind: Literal["summary", "analyze", "falsify", "patterns"] = "summary"
    ) -> dict[str, Any]:
        """Read data and open questions of a study. Ask the user these questions, never reject early."""
        obj = yaml.safe_load(config(name).read_text(encoding="utf-8-sig"))
        if "cash" in obj:
            key = digest(Study.model_validate(obj).model_dump(mode="json"))
            path = Path("data/runs") / (
                key + (".json" if kind == "summary" else "." + kind + ".json")
            )
        else:
            if kind != "summary":
                raise ValueError("Point study supports summary")
            from fw.data import manifest

            q = PointStudy.model_validate(obj)
            key = digest(
                dict(config=q.model_dump(mode="json"), checksum=manifest(q.data)["checksum"])
            )
            from fw.reporting.layout import locate

            path = locate("points_" + key[:20]) / "summary.json"
        body = path.read_text(encoding="utf8")
        inspect_text(body)
        data = json.loads(body)
        if kind == "summary" and "metrics" in data:
            brief = path.with_suffix(".research.json")
            if not brief.exists():
                raise ValueError("Run research notebook first")
            body = brief.read_text(encoding="utf8")
            inspect_text(body)
            return dict(json.loads(body))
        return dict(data)

    @app.tool()
    def compare_experiments(names: list[str]) -> dict[str, Any]:
        """Compare up to ten saved summaries without recalculating parameters."""
        if not 2 <= len(names) <= 10:
            raise ValueError("2–10 names")
        return {name: get_report(name) for name in names}

    @app.tool()
    def inspect_trade(
        report: str, number: int, around: Literal["entry", "exit"] = "entry", context: int = 10
    ) -> dict[str, Any]:
        """Private local trade and candles. Report id like SMA/01_name. Only request when user permits disclosing to their agent."""
        from fw.reporting.explore import load_explorer

        if (
            not re.fullmatch(r"(?:[\w-]+/)?(?:points_[0-9a-f]{20}|[0-9]+_[\w.-]+)", report)
            or not 1 <= context <= 50
        ):
            raise ValueError("Invalid report or window")
        window = load_explorer(report).window(number, around, context)
        return {
            k: json.loads(
                v.to_json(date_format="iso", orient="index" if k == "trade" else "records")
            )
            for k, v in window.items()
        }

    app.run(transport="stdio")
