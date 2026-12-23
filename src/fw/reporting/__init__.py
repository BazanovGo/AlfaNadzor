from __future__ import annotations

import base64
import html
import inspect
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

import nbformat as nb
import pandas as pd

from fw import __version__
from fw.core import Study, strategies
from fw.core.config import digest
from fw.core.security import inspect_notebook, inspect_text
from fw.data import read
from fw.data.series import continuous
from fw.optimize import Research, investigate
from fw.reporting.catalog import cards, rebuild
from fw.reporting.explore import CHDIR, companion
from fw.reporting.figures import (
    VERDICTS,
    View,
    calendar,
    dashboard,
    pattern_chart,
    trade_chart,
)
from fw.reporting.journal import FOLDER, write_pages
from fw.reporting.layout import EXPLORE, ROOT, locate, next_stem, strategy_folder
from fw.research.anatomy import study_trades

__all__ = [
    "calendar",
    "chart",
    "dashboard",
    "export",
    "factors",
    "export_points",
    "pattern_chart",
    "point_view",
    "replay",
    "tables",
    "trade_chart",
    "view",
]

DISCLAIMER = "Исторический бэктест. Не является торговой рекомендацией."


def tables(r: Research) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = pd.DataFrame(
        {
            f"{period} / {mode}": row
            for period, values in r.info["metrics"].items()
            for mode, row in values.items()
        }
    )
    results = pd.json_normalize(r.info["selection"]["records"])
    trades = pd.concat(
        [
            run.trades.assign(period=p, mode=m)
            # Numbers of the main cost mode start from zero and run through IS and OOS.
            for m in ("net", "gross")
            for p, values in r.runs.items()
            if m in values
            for run in [values[m]]
        ],
        ignore_index=True,
    )
    return summary, results, trades


PLAIN = "Простыми словами:"


def rule_text(strategy: str) -> tuple[str, str]:
    """The registered strategy documents its own rule and explains it without jargon."""
    rule, _, plain = _document(strategy).partition(PLAIN)
    plain = " ".join(plain.split())
    return rule.strip(), plain[:1].upper() + plain[1:]


def _document(strategy: str) -> str:
    if strategy == "control":
        return (
            "Контрольная позиция. Один контракт Long удерживается весь период. "
            "Это проверка расчётов, а не торговая стратегия.\n\n"
            f"{PLAIN} представьте, что вы купили вещь в начале недели и продали в конце. "
            "Так проверяют, что программа правильно считает деньги."
        )
    item = strategies.get(strategy)
    # inspect.getdoc would return the inherited text for undocumented classes.
    doc = inspect.cleandoc(item.__doc__ or "")
    return doc or f"Стратегия {strategy}. Добавьте описание правила в docstring функции."


def commit() -> str:
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        stdin=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    return rev.stdout.strip() if rev.returncode == 0 else "нет коммита"


def make_card(config: dict[str, Any], **values: Any) -> dict[str, Any]:
    """Public summary of a study."""
    data = config["data"]
    rule, plain = rule_text(config["strategy"])
    return dict(
        run=digest([config, values["checksum"]]),
        name=config["name"],
        strategy=config["strategy"],
        folder=strategy_folder(config["strategy"]),
        rule=rule,
        plain=plain,
        grid=config.get("grid", {}),
        tickers=list(data["tickers"]),
        tf=data["tf"],
        oos_from=config["oos_from"],
        seed=config["seed"],
        **values,
    )


def factors(v: View) -> pd.DataFrame:
    """Condition groups of the anatomy as one table."""
    names = dict(n="Позиций", pnl="P&L", mean="Средний", win_rate="Доля прибыльных")
    names |= dict(profit_factor="Profit factor", rest="P&L остальных")
    rows = [
        {"Условие": f["title"], "Группа": g["group"]}
        | {title: g[k] for k, title in names.items()}
        | {"p Холм": f["p_holm"]}
        for f in v.anatomy["factors"]
        for g in f["groups"]
    ]
    return pd.DataFrame(rows, columns=["Условие", "Группа", *names.values(), "p Холм"])


def ask(questions: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"{i}. **{q['topic']}.** {q['data']}\n\n   {q['question']} {'; '.join(q['options'])}."
        for i, q in enumerate(questions, 1)
    )


def stage(info: dict[str, Any], final: bool) -> dict[str, str]:
    """A verdict appears only when the researcher asks for it."""
    if final:
        return dict(label=info["verdict"]["label"], reason=info["verdict"]["reason"])
    reason = "Данные собраны для изучения сделок. Формальная оценка проводится по запросу."
    if not info["controls"]["passed"]:
        reason += " Контроль расчётов не пройден, проверьте данные до выводов."
    return dict(label="RESEARCH", reason=reason)


def view(r: Research, final: bool = False) -> View:
    """Same shape for the page, the notebook and the HTML report."""
    info = r.info
    study = Study.model_validate(info["config"])
    trades = tables(r)[2]
    # OOS bars are read only for a study that has already opened OOS.
    raw = read(study.data) if "OOS" in r.runs else read(study.data, before=study.oos_from)
    bars = {t: continuous(study.data, raw, t) for t in study.data.tickers}
    first = min(run.equity.index[0] for run in r.runs["OOS"].values()) if "OOS" in r.runs else None
    anatomy = study_trades(
        trades.loc[(trades.period == "IS") & (trades["mode"] == "net")],
        {t: b if first is None else b.loc[b.index < first] for t, b in bars.items()},
        seed=study.seed,
        draws=study.permutations,
        unit="RUB",
        gross=r.runs["IS"]["gross"].pnl,
        net=r.runs["IS"]["net"].pnl,
        oos_opened="OOS" in r.runs,
    )
    records = info["selection"]["records"]
    clock = [run.equity.index for modes in r.runs.values() for run in modes.values()]
    card = make_card(
        info["config"],
        checksum=info["checksum"],
        params=records[info["selection"]["best"]]["params"],
        first=str(min(x[0] for x in clock).date()),
        last=str(max(x[-1] for x in clock).date()),
        trials=info["trials"],
        unit="RUB",
        metrics=info["metrics"],
        questions=anatomy["questions"],
        periods=info["selection"].get("periods", []),
        **stage(info, final),
    )
    curves = {
        (period, mode): run.equity - info["config"]["cash"]
        for period, modes in r.runs.items()
        for mode, run in modes.items()
    }
    return View(card, curves, trades, records if info["config"]["grid"] else [], anatomy, bars)


def chart(r: Research) -> bytes:
    return dashboard(view(r))


def replay(info: dict[str, Any]) -> Research:
    return investigate(
        Study.model_validate(info["config"]),
        optimize=info["optimized"],
        override=info["override"],
        replay=info,
    )


def pretty(obj: Any) -> str:
    return "\n\n```json\n" + json.dumps(obj, ensure_ascii=False, indent=2) + "\n```"


def place(v: View) -> tuple[Path, str]:
    """Folder and stem. A repeated report of the same run replaces its own page."""
    folder = ROOT / v.card["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    for old in cards(folder):
        if old["run"] == v.card["run"]:
            return folder, old["stem"]
    return folder, next_stem(folder, v.card["name"])


def publish(v: View, stem: str, sections: list[Any], load: str) -> Path:
    """Figures, executed notebook, local trade explorer and description pages."""
    folder = ROOT / v.card["folder"]
    figures = folder / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    images = {stem: dashboard(v), stem + "_trades": trade_chart(v)}
    images[stem + "_patterns"] = pattern_chart(v)
    v.card["journal"] = write_pages(v, folder, stem)
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    now = datetime.now(ZoneInfo("Europe/Moscow")).isoformat(timespec="seconds")
    c = v.card
    local = "../../" + quote((EXPLORE / c["folder"] / stem).as_posix()) + ".ipynb"
    cells = [
        md(
            f"# {c['folder']} · {stem}\n\n{now} · AlfaNadzor {__version__} · {commit()} · seed {c['seed']}\n\n"
            f"**{VERDICTS[c['label']][0]}** · {c['strategy']} · {', '.join(c['tickers'])} · {c['tf']}\n\n"
            "[Описание стратегии](README.md) · [Все исследования](../README.md) · "
            "[Результаты](#Results) · [Разбор сделок](#Trades) · [Закономерности](#Patterns) · "
            "[Вопросы](#Next) · "
            f"[Сделки на свечах, локально]({local})"
        ),
        md(f"## Простыми словами\n\n{c['plain'] or c['rule']}"),
        md(f"## Правило\n\n{c['rule']}\n\nПараметры выбранного варианта" + pretty(c["params"])),
        code(
            "import os\nfrom pathlib import Path\nfrom IPython.display import display, Image\n"
            "from fw.reporting import calendar, dashboard, factors, pattern_chart, trade_chart\n"
            f"{CHDIR}\n{load}"
        ),
        # JupyterLab follows links to ASCII headings only.
        md("## Results\n\n**Результаты.** Карта перебора, капитал и просадка."),
        code("Image(data=dashboard(study))"),
        *sections,
        md(
            "## Trades\n\n**Последовательность сделок.** Номер строки — ID сделки. Все сделки с ценами перечислены ниже. "
            "Свечи и роллы доступны в "
            f"[локальном ноутбуке]({local}) после генерации отчёта. "
            "Введите там тот же ID, чтобы открыть сделку на графике."
        ),
        code("Image(data=trade_chart(study))"),
        code(
            "trades = study.journal()\n"
            "display(trades.groupby(['period', 'ticker', 'secid', 'side']).pnl.agg(['count', 'sum', 'mean']))\n"
            "display(calendar(trades)[1])"
        ),
        md("### Самые прибыльные и самые убыточные сделки"),
        code(
            "columns = ['period', 'secid', 'side', 'entry', 'entry_price', 'exit', 'exit_price', 'closed', 'bars', 'mae', 'mfe', 'cost', 'pnl']\n"
            "ranked = trades[columns].sort_values('pnl', ascending=False)\n"
            "display(ranked.loc[ranked.pnl > 0].head(10))\n"
            "display(ranked.loc[ranked.pnl < 0].tail(10).iloc[::-1])"
        ),
        md(
            "### Все сделки списком и на графике\n\n"
            + "\n".join(
                f"- [{p['period']} · {p['ticker']} · № {p['first_id']}–{p['last_id']}]"
                f"({FOLDER}/{quote(p['file'])}), {p['start']} — {p['end']}"
                for p in c["journal"]["pages"]
            )
        ),
        md(
            "## Patterns\n\n**Закономерности прибыльных и убыточных сделок.** Только IS. Условия "
            "известны до входа, поэтому пригодны для фильтра. Столбец «P&L остальных» — арифметика "
            "без этой группы, а не результат фильтра. Его нужно проверить отдельным расчётом."
        ),
        code("Image(data=pattern_chart(study))"),
        code("factors(study)"),
        md(
            "### Серии убытков\n\nНомера first_id и last_id открываются в локальном ноутбуке "
            "вызовом `study.show(ID)`."
        ),
        code("import pandas as pd\npd.DataFrame(study.anatomy['streaks'])"),
        md(
            "### Прибыльные и убыточные позиции\n\nЭти величины известны только после входа. "
            "Они помогают менять выход и не годятся для фильтра входа."
        ),
        code("pd.DataFrame(study.anatomy['contrast'])"),
        md(f"## Next\n\n**Вопросы исследователю**\n\n{ask(c['questions'])}"),
        md(f"## Этап\n\n**{VERDICTS[c['label']][0]}.** {c['reason']}\n\n{DISCLAIMER}"),
    ]
    book = nb.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
            "alfanadzor": c,
        },
    )
    inspect_notebook(book)
    from nbconvert.preprocessors import ExecutePreprocessor

    ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(
        book, {"metadata": {"path": str(folder.resolve())}}
    )
    inspect_notebook(book)
    nb.validate(book)
    for name, data in images.items():
        (figures / (name + ".png")).write_bytes(data)
    target = folder / (stem + ".ipynb")
    nb.write(book, target)
    rebuild()
    return target


def export(r: Research, final: bool = False) -> tuple[Path, View]:
    info = r.info
    cfg = info["config"]
    inspect_text(json.dumps(info, ensure_ascii=False))
    v = view(r, final)
    folder, stem = place(v)
    side = folder / stem
    side.mkdir(exist_ok=True)
    summary, grid, orders = tables(r)
    for name, table in (("metrics", summary), ("grid", grid), ("trades", orders)):
        table.to_parquet(side / (name + ".parquet"))
        table.to_csv(side / (name + ".csv"), encoding="utf-8-sig")
    encoded = base64.b64encode(dashboard(v)).decode()
    page = (
        "<!doctype html><meta charset=utf-8><title>" + html.escape(stem) + "</title>"
        "<style>body{font:15px system-ui;margin:3rem}table{border-collapse:collapse}"
        "td,th{padding:.35rem;border:1px solid #ccc}img{max-width:100%}</style>"
        f"<h1>{html.escape(stem)}</h1><p>{html.escape(v.card['reason'])}</p>"
        f"<p>Обход controls: {info['override']}</p><img src='data:image/png;base64,{encoded}'>"
        + summary.to_html()
        + grid.to_html()
        + f"<p>{DISCLAIMER}</p>"
    )
    (side / "report.html").write_text(page, encoding="utf-8")
    (side / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    (side / "anatomy.json").write_text(
        json.dumps(v.anatomy, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Public notebook carries the verdict only after an explicit request.
    shown = info if final else {k: x for k, x in info.items() if k != "verdict"}
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    sections = [
        code("summary, grid, _ = tables(result)\ndisplay(summary)\ndisplay(grid.head(10))"),
        md("## Конфигурация" + pretty(cfg)),
        md(
            "## Данные и качество"
            + pretty({k: info[k] for k in ("checksum", "quality", "warnings")})
        ),
        md(f"## Контрольные испытания · обход {info['override']}" + pretty(info["controls"])),
        md(
            f"## Проверено вариантов IS — {info['trials']}\n\nDSR и блочная рандомизация с поправкой Бонферрони."
            + (pretty(info["verdict"]) if final else "")
        ),
    ]
    load = (
        "import json\nfrom fw.reporting import replay, tables, view\n"
        f"info = json.loads({json.dumps(shown, ensure_ascii=False)!r})\n"
        # The verdict may be capped by a falsification report, replay restores only the run.
        "result = replay(info)\n"
        + ("result.info['verdict'] = info['verdict']\n" if final else "")
        + f"study = view(result, final={final})"
    )
    target = publish(v, stem, sections, load)
    companion(f"{v.card['folder']}/{stem}")
    return target, v


def point_view(report: str) -> View:
    """Saved gross point study. No replay of the strategy."""
    side = locate(report)
    info = json.loads((side / "run.json").read_text(encoding="utf-8"))
    summary = json.loads((side / "summary.json").read_text(encoding="utf-8"))
    anatomy = json.loads((side / "anatomy.json").read_text(encoding="utf-8"))
    trades = pd.read_parquet(side / "trades.parquet")
    curve = pd.read_parquet(side / "curve.parquet").gross_points
    from fw.agent import PointStudy

    q = PointStudy.model_validate(info["config"])
    ticker = q.data.tickers[0]
    bars = {ticker: continuous(q.data, read(q.data, before=q.oos_from), ticker)}
    closed = trades.loc[trades.closed.eq(True)]
    loss = -closed.pnl[closed.pnl < 0].sum()
    metrics = dict(
        net_profit=summary["gross_points"],
        sharpe=summary["bar_sharpe"],
        max_drawdown=summary["max_drawdown"],
        trades=len(closed),
        win_rate=float((closed.pnl > 0).mean()) if len(closed) else None,
        profit_factor=float(closed.pnl[closed.pnl > 0].sum() / loss) if loss else None,
    )
    card = make_card(
        info["config"],
        checksum=info["checksum"],
        params=info["config"]["params"],
        first=str(curve.index[0].date()),
        last=str(curve.index[-1].date()),
        trials=1,
        unit="пункты",
        metrics={"IS": {"gross": metrics}},
        questions=anatomy["questions"],
        label="RESEARCH",
        reason="Данные собраны для изучения сделок. Расчёт в пунктах до издержек на IS. "
        f"Проскальзывание {summary['slippage_ticks']} тиков не вычтено.",
    )
    return View(card, {("IS", "gross"): curve}, trades, [], anatomy, bars)


def export_points(report: str) -> Path:
    v = point_view(report)
    info = json.loads((locate(report) / "run.json").read_text(encoding="utf-8"))
    sections = [nb.v4.new_markdown_cell("## Конфигурация" + pretty(info))]
    load = f"from fw.reporting import point_view\nstudy = point_view({report!r})"
    return publish(v, report.split("/")[1], sections, load)
