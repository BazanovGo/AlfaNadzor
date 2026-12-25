"""Only empirical data. Holdout in the integration test is internal to the historical IS."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from fw.cli import dispatch, parser
from fw.controls.points import ROOT
from fw.data.forts import Profile
from fw.research.patterns import positions, scan, vince_z
from fw.research.runner import cap


@pytest.mark.skipif(
    not (ROOT / "point_controls/deep.json").is_file(), reason="Нужен fw deep --points"
)
def test_real_point_diagnostics() -> None:
    report = json.loads((ROOT / "point_controls/deep.json").read_text(encoding="utf-8"))
    p = Profile.load(Path("configs/forts.yaml"))
    assert report["sample"] == "IS" and not report["validated_for_strategy"]
    assert len(report["runs"]) == len(p.research_assets) * len(p.timeframes)
    for row in report["runs"].values():
        assert row["last"] < row["cutoff"]
        assert len(row["nested_pnl_ridge"]) == 3
        assert sum(row["market"]["hmm"]["counts"]) == row["days"] - 1
        assert np.sum(row["trades"]["sequence"]["markov_counts"]) == row["trades"]["n"] - 1
        assert row["capacity"]["minimum_contracts"] >= 0
    for panel in report["panels"].values():
        for item in panel["family"].values():
            assert 0 <= item["dsr"] <= item["psr"] <= 1
            assert item["p_raw"] <= item["by_across_streams"] <= 1
        for name, group in panel["cohorts"].items():
            assert sum(group["risk_parity"]) == pytest.approx(1)
            assert np.ptp(group["risk_shares"]) < 1e-4
            if name.startswith("20"):
                assert group["crisis_descriptive"][name]["days"] > 0


def test_controls_not_promoted() -> None:
    for label in ["BLOCKED", "WEAK", "REJECT", "IS_ONLY"]:
        assert cap({"label": label}, {"grade": "HARDENED", "complete": True})["label"] == label
    assert (
        cap({"label": "STRONG"}, {"grade": "FRAGILE", "complete": True, "skipped": []})["label"]
        == "WEAK"
    )


@pytest.mark.skipif(not (ROOT / "point_controls/BR_H4.csv").exists(), reason="Нужен кэш AlgoPack")
def test_vince_and_roll_units() -> None:
    legs = pd.read_csv(ROOT / "point_controls/BR_H4.csv").query("side=='Long'")
    assert len(positions(legs)) == 1
    assert scan(legs, seed=1, draws=99)["tested"] == 0
    single = legs.assign(roll_in=False, roll_out=False)
    report = scan(single, seed=5, draws=199)
    assert report == scan(single, seed=5, draws=199)
    assert report["tested"] == 9
    row = report["instruments"][0]
    x = single.gross_points.to_numpy()
    assert vince_z(x[:29]) is None
    assert row["tests"]["vince_pearson_lag1"]["value"] == pytest.approx(
        np.corrcoef(x[:-1], x[1:])[0, 1]
    )
    assert row["vince_z"] == pytest.approx(-2.101522427625433)
    assert all(v["p"] <= v["p_holm"] <= 1 for v in row["tests"].values())


@pytest.mark.skipif(not (ROOT.parent / "BR/BRJ3").is_dir(), reason="Нужны контракты AlgoPack")
def test_post_optimization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("exchange")
    from fw import optimize
    from fw.core import Study, strategies
    from fw.core.config import digest
    from fw.data import save
    from fw.optimize.worker import select
    from fw.research.falsification import engine

    # Fixed control directions only. Use three actual overlapping minutes
    # per day to keep the exhaustive prefix checks short.
    names = ["BRJ3", "BRK3"]
    parts = []
    for symbol in names:
        folder = ROOT.parent / "BR" / symbol
        f = pd.concat(pd.read_parquet(p) for p in folder.glob("part*.parquet"))
        for k in ("begin", "end"):
            f[k] = pd.to_datetime(f[k]).dt.tz_localize("Europe/Moscow")
        parts.append(f.assign(ticker="BR", secid=symbol).set_index("begin"))
    both = parts[0].index.intersection(parts[1].index).sort_values()
    times = both.to_series().groupby(both.date).head(3).index
    dates = sorted(set(times.date))
    assert str(dates[-1]) < "2024-01-01"
    raw = pd.concat([x.loc[times].reset_index() for x in parts], ignore_index=True)
    split = dates[-32]
    study = Study.model_validate(
        dict(
            name="control",
            seed=20261216,
            cash=10000,
            strategy="control",
            params={},
            grid={"side": [-1, 1]},
            permutations=199,
            oos_from=split,
            thresholds=dict(alpha=0.05, min_dsr=0.95, min_trades=1, min_sharpe=0),
            instruments={
                "BR": dict(
                    tick_size=0.01, point_value=1, contract_size=1, commission=0, slippage_ticks=1
                )
            },
            data=dict(
                source="algopack",
                tickers=["BR"],
                tf="1min",
                tz="Europe/Moscow",
                futures=True,
                start=dates[0],
                end=dates[-1],
                chains={"BR": {dates[0]: names[0], dates[-15]: names[1]}},
            ),
        )
    )

    def exposure(data: dict[str, pd.DataFrame], params: dict[str, Any]) -> dict[str, pd.Series]:
        ticker = next(iter(data))
        exposure = pd.Series(params["side"], index=data[ticker].index)
        exposure.iloc[2::3] = 0  # Exercise closed round trips without using price to decide.
        return {ticker: exposure}

    monkeypatch.setitem(strategies._items, "control", exposure)
    ng_dir = (ROOT.parent / "NG" / "NGJ3").resolve()
    monkeypatch.chdir(tmp_path)
    # In-process registration of the accounting fixture. Keep actual grid selection.
    monkeypatch.setattr(optimize, "select_is", select)
    save(study.data, raw)
    result = optimize.investigate(study, optimize=True)
    from fw.reporting import tables
    from fw.reporting.explore import Explorer

    explorer = Explorer(tables(result)[2], result.info)
    for period in ("IS", "OOS"):
        number = explorer.trades.loc[explorer.trades.period == period].index[0]
        detail = explorer.window(number)
        assert not detail["raw"].empty
        assert detail["raw"].secid.eq(detail["trade"].secid).all()
        assert (detail["raw"].begin.dt.date.lt(split) == (period == "IS")).all()
    assert result.info["controls"]["passed"]
    path = Path("data/runs") / (digest(result.info["config"]) + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.info), encoding="utf-8")
    config = Path("config.json")
    config.write_text(study.model_dump_json(), encoding="utf-8")
    run_hash = digest(result.info)

    def call(*args: str) -> int:
        return dispatch(parser().parse_args([*args, "--config", str(config)]))

    assert call("analyze", "--patterns") == 0
    audit = json.loads(path.with_suffix(".analyze.json").read_text(encoding="utf-8"))
    assert audit["last"] < split.isoformat()
    assert audit["patterns"]["tested"] == 9
    assert len(audit["cpcv"]["splits"]) == 15 and len(audit["cpcv"]["path_sharpes"]) == 5
    assert all(s["train_end"] < s["test_start"] for s in audit["walk_forward"]["splits"])
    assert audit["pbo"]["splits"] == 70 and audit["parameter_stability"]["neighbours"]
    assert audit["monte_carlo"]["draws"] == 199 and audit["regimes"]["BR"]["buckets"]
    assert 0 <= audit["confidence"]["dsr"] <= audit["confidence"]["psr"] <= 1
    extra = []
    if ng_dir.is_dir():
        ng = pd.concat(pd.read_parquet(p) for p in ng_dir.glob("part*.parquet"))
        for col in ("begin", "end"):
            ng[col] = pd.to_datetime(ng[col]).dt.tz_localize("Europe/Moscow")
        ng = ng.loc[ng.begin.dt.date.between(dates[0], dates[-1])].sort_values("begin")
        ng = ng.groupby(ng.begin.dt.date).head(3).assign(ticker="NG", secid="NGJ3")
        cfg = study.model_dump()
        cfg["data"].update(tickers=["NG"], chains={"NG": {dates[0]: "NGJ3"}})
        cfg["instruments"] = {"NG": cfg["instruments"]["BR"]}
        external = Study.model_validate(cfg)
        save(external.data, ng.reset_index(drop=True))
        Path("external.json").write_text(external.model_dump_json(), encoding="utf-8")
        extra = ["--external", "external.json"]
    assert call("deep", *extra) == 0
    deep = json.loads(next(path.parent.glob("*.deep.json")).read_text(encoding="utf-8"))
    nested = next(iter(deep["results"].values()))["nested_strategy"]
    if extra:
        assert next(iter(deep["results"].values()))["external"]["legs"] > 0
    assert len(nested) == 3 and all(
        s["train_end"] < s["start"] <= s["end"] < split.isoformat() for s in nested
    )
    assert call("patterns") == 0
    assert call("falsify") in (0, 1)
    report = json.loads(path.with_suffix(".falsify.json").read_text(encoding="utf-8"))
    assert [r["attack"] for r in report["attacks"]] == list(engine.ATTACK_NAMES)
    assert report["n_evaluated"] == 11, report["attacks"]
    assert digest(json.loads(path.read_text(encoding="utf-8"))) == run_hash
    assert call("verdict") == 0
    result.info["selection"]["best"] = 1 - result.info["selection"]["best"]
    path.write_text(json.dumps(result.info), encoding="utf-8")
    with pytest.raises(ValueError, match="выбор"):
        call("patterns")
