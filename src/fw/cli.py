from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import yaml
from pydantic import ValidationError

from fw.core import Query, Study, load
from fw.core.security import inspect_text
from fw.data import read
from fw.data.forts import Profile


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="fw", description="Проверка торговых гипотез на VectorBT")
    commands = root.add_subparsers(dest="action", required=True)
    from fw.agent import register

    register(commands)
    explore = commands.add_parser(
        "explore", help="Локальный разбор контрольных сделок AlgoPack в Jupyter"
    )
    explore.add_argument("--points", nargs=2, required=True, metavar=("TICKER", "TF"))
    deep = commands.add_parser("deep", help="Расширенная диагностика IS и портфелей")
    source = deep.add_mutually_exclusive_group(required=True)
    source.add_argument("--points", action="store_true")
    source.add_argument("--config", type=Path, action="append")
    deep.add_argument(
        "--external", type=Path, help="Конфиг независимого рынка для переноса параметров"
    )
    fetch = commands.add_parser("fetch", help="Загрузка в неизменяемый кэш")
    fetch.add_argument("--config", type=Path)
    fetch.add_argument("--profile", type=Path)
    fetch.add_argument("--source")
    fetch.add_argument("--tickers", nargs="+")
    fetch.add_argument("--tf")
    fetch.add_argument("--start", type=date.fromisoformat)
    fetch.add_argument("--end", type=date.fromisoformat)
    fetch.add_argument("--tz")
    fetch.add_argument("--path", type=Path)
    fetch.add_argument("--no-futures", action="store_true")
    audit = commands.add_parser(
        "analyze", help="Walk-Forward, CPCV, PBO, Monte Carlo и режимы внутри IS"
    )
    audit.add_argument("--config", type=Path, required=True)
    audit.add_argument(
        "--patterns", action="store_true", help="Дополнительно выполнить тесты Винса"
    )
    for arg in (
        "train",
        "test",
        "groups",
        "test-groups",
        "partitions",
        "horizon",
        "embargo",
        "lookback",
        "block",
    ):
        audit.add_argument("--" + arg, type=int)
    patterns = commands.add_parser("patterns", help="Поиск зависимостей между сделками")
    source = patterns.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--ledger", type=Path, help="Локальный журнал IS AlgoPack")
    patterns.add_argument("--side", choices=["Long", "Short"])
    patterns.add_argument(
        "--by-contract", action="store_true", help="Анализ участков отдельных контрактов"
    )
    patterns.add_argument("--seed", type=int)
    patterns.add_argument("--draws", type=int)
    falsify = commands.add_parser(
        "falsify", help="Вызвать Falsification Engine из Exchange Research OS"
    )
    target = falsify.add_mutually_exclusive_group(required=True)
    target.add_argument("--config", type=Path)
    target.add_argument("--exchange-id")
    target.add_argument("--list", action="store_true")
    falsify.add_argument("--registry", type=Path)
    falsify.add_argument("--contracts", type=Path)
    for task in (audit, patterns, falsify):
        task.add_argument("--oos-from", type=date.fromisoformat)
    for task in (audit, patterns):
        task.add_argument("--lags", type=int, default=5)
    for action in ("backtest", "optimize", "verdict", "notebook", "controls"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--config", type=Path, required=action != "controls")
        if action == "controls":
            cmd.add_argument("--quick", action="store_true")
            cmd.add_argument(
                "--points",
                action="store_true",
                help="Проверить ряды первой группы в пунктах котировки",
            )
        if action in ("backtest", "optimize", "notebook", "verdict"):
            cmd.add_argument("--oos-from", type=date.fromisoformat)
        if action in ("backtest", "optimize"):
            cmd.add_argument("--override-controls", action="store_true")
        if action == "notebook":
            cmd.add_argument(
                "--final", action="store_true", help="Показать формальный вердикт на странице"
            )
    return root


def fetch_data(args: argparse.Namespace) -> int:
    from fw.sources import fetch

    if args.profile:
        from fw.sources.forts import prepare

        if any(
            (
                args.config,
                args.source,
                args.tickers,
                args.path,
                args.tf,
                args.start,
                args.end,
                args.tz,
                args.no_futures,
            )
        ):
            raise ValueError("Не смешивайте --profile с параметрами другого запроса")
        result = prepare(Profile.load(args.profile))
        print(json.dumps(result, ensure_ascii=False, default=str))
        return int(not result or any("blocked" in entry for entry in result))
    if args.config:
        if any(
            (args.source, args.tickers, args.tf, args.start, args.end, args.tz, args.no_futures)
        ):
            raise ValueError("Параметры запроса уже заданы в --config")
        body = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
        q = Query.model_validate(body.get("data", body))
    else:
        missing = [
            s for s in ("source", "tickers", "tf", "start", "end", "tz") if not getattr(args, s)
        ]
        if missing:
            raise ValueError(
                "Укажите обязательные параметры " + " ".join("--" + s for s in missing)
            )
        if not args.no_futures:
            raise ValueError(
                "Для контрактов нужен --config или --profile. Иначе укажите --no-futures"
            )
        q = Query(
            source=args.source,
            tickers=tuple(t for s in args.tickers for t in s.split(",")),
            tf=args.tf,
            start=args.start,
            end=args.end,
            tz=args.tz,
            futures=False,
        )
    if q.automatic:
        raise ValueError("Для автоматических серий используйте --profile")
    if (q.source == "files") != bool(args.path):
        raise ValueError("Для источника files обязателен --path. У других источников путь запрещён")
    print(fetch(q, **({"path": args.path} if args.path else {})))
    return 0


def run_controls(quick: bool, config: Path | None) -> int:
    from fw.controls import controls

    if config:
        study = load(config)
        if not study.oos_from:
            raise ValueError("Укажите границу OOS для controls")
        items = [(study.data, study.oos_from, study.seed)]
    else:
        catalog = Path("data/forts-index.json")
        if not catalog.exists():
            if Path("data/group1/session_diagnostic").is_dir():
                raise ValueError(
                    "Нет data/forts-index.json. Ряды data/group1/session_diagnostic "
                    "не подтверждают границы сессий, одновременность роллов и исторические "
                    "MINSTEP, STEPPRICE, LOTVOLUME. Полные controls не выполнены."
                )
            raise ValueError(
                "Нет кэша AlgoPack. Выполните fw fetch --profile configs/forts.yaml или укажите --config"
            )
        rows = json.loads(catalog.read_text(encoding="utf-8"))
        if not rows or any("blocked" in row for row in rows):
            raise ValueError("Неполный кэш профиля. Проверьте data/forts-index.json")
        items = [
            (Query.model_validate(r["query"]), date.fromisoformat(r["oos_from"]), r["seed"])
            for r in rows
        ]
    passed = True
    for q, boundary, seed in items:
        status = controls(q, read(q, before=boundary), seed, quick, len(items))
        print(json.dumps(status, ensure_ascii=False))
        passed &= status["passed"]
    return int(not passed)


def dispatch(args: argparse.Namespace) -> int:
    if args.action in ("doctor", "setup", "points", "mcp"):
        from fw.agent import dispatch as local

        return local(args)
    if args.action == "explore":
        from fw.reporting.explore import companion

        print(companion(pair=args.points))
        return 0
    if args.action == "deep":
        from fw.research.battery import run as deep_run

        return deep_run(args)
    if args.action in ("analyze", "patterns", "falsify"):
        from fw.research.commands import dispatch_research

        try:
            return dispatch_research(args)
        except ModuleNotFoundError as e:
            if e.name and e.name.split(".")[0] == "exchange":
                raise ValueError(
                    "Установите Exchange Research OS через fw setup --research"
                ) from None
            raise
    if args.action == "fetch":
        return fetch_data(args)
    if args.action == "controls":
        if args.points:
            if args.config or args.quick:
                raise ValueError(
                    "Для полной проверки первой группы используйте fw controls --points"
                )
            from fw.controls.points import run

            return run()
        return run_controls(args.quick, args.config)
    from fw.core.config import digest
    from fw.optimize import investigate
    from fw.reporting import export, replay
    from fw.reporting.layout import EXPLORE
    from fw.research.runner import store_report

    study = load(args.config)
    if getattr(args, "oos_from", None):
        if study.oos_from and args.oos_from != study.oos_from:
            raise ValueError("Граница OOS не совпадает с конфигом")
        study = Study.model_validate(study.model_dump() | {"oos_from": args.oos_from})
    cfg = study.model_dump(mode="json")
    inspect_text(json.dumps(cfg))
    state = Path("data") / "runs" / (digest(cfg) + ".json")
    if args.action in ("notebook", "verdict"):
        if not state.exists():
            raise ValueError(
                "Нет результата с этим конфигом. Сначала выполните backtest или optimize"
            )
        info = json.loads(state.read_text(encoding="utf-8"))
        result = replay(info)
        from fw.research.runner import apply_report

        result.info["verdict"] = apply_report(state, info, result.info["verdict"])
    else:
        result = investigate(
            study, optimize=args.action == "optimize", override=args.override_controls
        )
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(
            json.dumps(result.info, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
    passed = result.info["controls"]["passed"] or result.info["override"]
    if args.action == "verdict":
        print(json.dumps(result.info["verdict"], ensure_ascii=False))
        return int(not passed)
    # A study returns data and questions. The verdict needs its own command.
    target, page = export(result, final=getattr(args, "final", False))
    brief = dict(
        stage="final" if getattr(args, "final", False) else "research",
        notebook=target.as_posix(),
        explorer=(EXPLORE / target.parent.name / target.name).as_posix(),
        page=(target.parent / "README.md").as_posix(),
        controls_passed=result.info["controls"]["passed"],
        metrics=result.info["metrics"],
        questions=page.anatomy["questions"],
    )
    store_report(state.with_suffix(".research.json"), brief)
    print(json.dumps(brief, ensure_ascii=False))
    return int(not passed)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--json" not in args:
        return run_cli(args)
    from fw.agent import invoke

    args.remove("--json")
    response: dict[str, object] = (
        invoke(args)
        if args[:1] != ["mcp"]
        else dict(exit_code=2, ok=False, result="Use fw mcp without --json")
    )
    print(json.dumps(response, ensure_ascii=False, default=str))
    return int(str(response["exit_code"]))


def run_cli(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return dispatch(args)
    except ValidationError as e:
        fields = [
            str(x["loc"][0]) if x["loc"] and x["type"] != "extra_forbidden" else "структура"
            for x in e.errors(include_input=False)
        ]
        print("Проверьте параметры YAML — " + ", ".join(fields), file=sys.stderr)
    except ValueError as e:
        try:
            inspect_text(str(e))
        except ValueError:
            print("Ошибка проверки конфиденциальности", file=sys.stderr)
        else:
            print(str(e), file=sys.stderr)
    except Exception as exc:
        print(f"Ошибка {type(exc).__name__}. Проверьте конфиг, кэш и зависимости", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
