"""Command-line entry points for optional, post-selection research."""

from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import fields
from pathlib import Path
from typing import Any

import pandas as pd

from fw.core.config import Study, digest, load
from fw.core.security import inspect_text
from fw.research.patterns import scan
from fw.research.runner import analyze_study, attack_study, patterns_study, store_report


def _standalone(args: Namespace) -> int:
    if args.oos_from:
        raise ValueError("--oos-from применяется к конфигу исследования")
    if args.action == "patterns":
        if args.seed is None or args.draws is None:
            raise ValueError("Для журнала укажите --seed и --draws")
        ledger = pd.read_csv(args.ledger)
        if args.side:
            ledger = ledger.loc[ledger.side == args.side]
        if args.by_contract:
            ledger = ledger.assign(roll_in=False, roll_out=False)
        if ledger.empty:
            raise ValueError("Пустая выборка сделок")
        report = dict(
            sample="user_supplied",
            by_contract=args.by_contract,
            side=args.side,
            **scan(ledger, seed=args.seed, draws=args.draws, lags=args.lags),
        )
    else:
        from fw.research.falsification import engine, recorded

        if args.list:
            print("\n".join(engine.ATTACK_NAMES))
            return 0
        if not args.registry:
            raise ValueError("Укажите --registry с каталогом экспериментов Exchange")
        report = recorded(args.exchange_id, args.registry, args.contracts)
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    inspect_text(text)
    print(text)
    return int(bool(report.get("n_failed")) or report.get("n_evaluated") != report.get("n_attacks"))


def dispatch_research(args: Namespace) -> int:
    if not args.config:
        return _standalone(args)
    if args.action == "patterns" and (
        args.by_contract or args.seed is not None or args.draws is not None or args.side
    ):
        raise ValueError("С --config используются журнал IS, seed и permutations исследования")
    if args.action == "falsify" and (args.registry or args.contracts):
        raise ValueError("--registry и --contracts предназначены для --exchange-id")
    study = load(args.config)
    if args.oos_from:
        if study.oos_from and args.oos_from != study.oos_from:
            raise ValueError("Граница OOS не совпадает с конфигом")
        study = Study.model_validate(study.model_dump() | {"oos_from": args.oos_from})
    path = Path("data/runs") / (digest(study.model_dump(mode="json")) + ".json")
    if not path.exists():
        raise ValueError("Для этого конфига нет сохранённой оптимизации")
    state = json.loads(path.read_text(encoding="utf-8"))
    report: dict[str, Any]
    if args.action == "analyze":
        from fw.research.validation import Options

        opts = Options(
            **{
                f.name: getattr(args, f.name)
                for f in fields(Options)
                if getattr(args, f.name) is not None
            }
        )
        report = analyze_study(study, state, opts)
        if args.patterns:
            report["patterns"] = patterns_study(study, state, args.lags)
    elif args.action == "patterns":
        report = patterns_study(study, state, args.lags)
    else:
        report = attack_study(study, state)
    report["run_hash"] = digest(state)
    out = path.with_suffix(f".{args.action}.json")
    store_report(out, report)
    print(out)
    if args.action == "falsify":
        for item in report["attacks"]:
            print(item["attack"], {True: "PASS", False: "FAIL", None: "N/A"}[item["survived"]])
        print(report["grade"], report["effective_verdict"])
        return int(not report["complete"] or bool(report["n_failed"]))
    if args.action == "analyze":
        print(
            "PBO",
            report["pbo"]["probability"],
            "CPCV",
            len(report["cpcv"]["splits"]),
            "WF",
            len(report["walk_forward"]["splits"]),
        )
    if args.action == "patterns" or args.patterns:
        patterns = report.get("patterns", report)
        print(
            "Позиций",
            patterns["positions"],
            "тестов",
            patterns["tested"],
            "после Holm",
            patterns["discoveries"],
        )
    return 0
