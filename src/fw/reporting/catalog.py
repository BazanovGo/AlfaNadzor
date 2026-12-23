"""Index of strategies and one description page per strategy, rebuilt from saved notebooks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fw.reporting.figures import VERDICTS, num
from fw.reporting.layout import EXPLORE, ROOT

BEGIN, END = "<!-- alfanadzor:begin -->", "<!-- alfanadzor:end -->"
NOTES = (
    "\n## Выводы исследователя\n\n"
    "Этот раздел заполняется вручную и сохраняется при обновлении страницы.\n"
)


def cards(folder: Path) -> list[dict[str, Any]]:
    """Cards live in notebook metadata, so a fresh clone can rebuild every page."""
    found = []
    for path in sorted(folder.glob("*.ipynb")):
        card = json.loads(path.read_text(encoding="utf-8"))["metadata"].get("alfanadzor")
        if card:
            found.append(card | {"stem": path.stem})
    return found


def cell(text: Any) -> str:
    return " ".join(str(text).split()).replace(" | ", "; ").replace("|", "\\|")


def row(values: list[Any]) -> str:
    return "| " + " | ".join(map(str, values)) + " |"


def table(header: list[str], rows: list[list[Any]]) -> list[str]:
    return [row(header), row(["---"] * len(header)), *(row(r) for r in rows), ""]


def outcome(card: dict[str, Any], period: str) -> str:
    modes = card["metrics"].get(period)
    if not modes:
        return "закрыт"
    mode = "net" if "net" in modes else "gross"
    return f"{num(modes[mode]['net_profit'])} {card['unit']}" + (
        " до издержек" if mode == "gross" else ""
    )


def verdict(card: dict[str, Any]) -> str:
    return VERDICTS.get(card["label"], VERDICTS["RESEARCH"])[0]


def write(path: Path, body: list[str], notes: str = "") -> None:
    """Replace only the generated block. Text around the markers belongs to the researcher."""
    block = BEGIN + "\n" + "\n".join(body).rstrip() + "\n" + END
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    if old.count(BEGIN) == 1 and old.count(END) == 1 and old.index(BEGIN) < old.index(END):
        text = old[: old.index(BEGIN)] + block + old[old.index(END) + len(END) :]
    elif old and notes:
        text = block + "\n\n" + old  # Handwritten page without markers.
    else:
        text = block + "\n" + notes
    path.write_text(text, encoding="utf-8")


def strategy_page(folder: Path) -> list[dict[str, Any]]:
    studies = cards(folder)
    if not studies:
        return []
    body = [f"# {folder.name}", "", "[← Все исследования](../README.md)", "", "## Правило", ""]
    for rule in dict.fromkeys(c["rule"] for c in studies):
        body += [rule, ""]
    body += ["## Исследования", ""]
    body += table(
        [
            "Исследование",
            "Инструменты",
            "Интервал",
            "Период",
            "Вариантов",
            "P&L IS",
            "P&L OOS",
            "Этап",
        ],
        [
            [
                f"[{cell(c['name'])}](#{c['stem'].lower().replace('.', '')})",
                cell(", ".join(c["tickers"])),
                cell(c["tf"]),
                f"{c['first']} — {c['last']}",
                c["trials"],
                outcome(c, "IS"),
                outcome(c, "OOS"),
                verdict(c),
            ]
            for c in studies
        ],
    )
    up = "../" * 2
    for c in studies:
        stem = c["stem"]
        book = quote(stem) + ".ipynb"
        body += [
            f"### {stem}",
            "",
            f"**{cell(c['name'])}. {verdict(c)}.** {cell(c['reason'])}",
            "",
            f"- [Ноутбук исследования]({book}) — конфигурация, метрики, контрольные испытания",
            f"- [Последовательность сделок]({book}#Trades) — раздел Trades в ноутбуке",
            f"- [Закономерности прибылей и убытков]({book}#Patterns) — раздел Patterns, только IS",
            f"- [Сделки на свечах]({up}{quote((EXPLORE / folder.name / stem).as_posix())}.ipynb) — "
            "локальный ноутбук, открывается в JupyterLab на компьютере с данными",
            "",
        ]
        for suffix, title in (
            ("", "Результаты"),
            ("_trades", "Сделки"),
            ("_patterns", "Закономерности"),
        ):
            image = "figures/" + quote(stem + suffix) + ".png"
            body += [f"[![{title} {stem}]({image})]({book})", ""]
        body += table(
            [
                "Период",
                "Издержки",
                "P&L",
                "Sharpe на бар",
                "Просадка",
                "Сделок",
                "Прибыльных",
                "Profit factor",
                "DSR",
            ],
            [
                [
                    period,
                    "учтены" if mode == "net" else "не учтены",
                    num(m["net_profit"]),
                    num(m["sharpe"], 4),
                    num(m["max_drawdown"]),
                    m["trades"],
                    "—" if m["win_rate"] is None else f"{m['win_rate']:.0%}",
                    num(m["profit_factor"]),
                    num(m.get("dsr"), 3),
                ]
                for period, modes in c["metrics"].items()
                for mode, m in modes.items()
            ],
        )
        body += [
            f"P&L и просадка, {c['unit']}. Параметры — `{json.dumps(c['params'], ensure_ascii=False)}`.",
            "",
        ]
        body += ["**Вопросы: что делать с этими данными дальше**", ""]
        body += [
            f"{i}. **{q['topic']}.** {q['data']} {q['question']} _{'; '.join(q['options'])}._"
            for i, q in enumerate(c.get("questions", []), 1)
        ]
        body += [""]
    body += ["Исторический бэктест. Не является торговой рекомендацией."]
    write(folder / "README.md", body, NOTES)
    return studies


def rebuild() -> None:
    body = [
        "# Исследования AlfaNadzor",
        "",
        "[Как открыть результаты и исследовать сделки в Jupyter](../README.md#публикации-и-разбор-сделок-в-jupyter)",
        "",
        "У каждой стратегии своя папка с описанием, графиками и ноутбуками.",
        "",
    ]
    rows = []
    for folder in sorted(p for p in ROOT.glob("*") if p.is_dir()):
        studies = strategy_page(folder)
        if not studies:
            continue
        labels = [verdict(c) for c in studies]
        rows.append(
            [
                f"[**{folder.name}**]({quote(folder.name)}/README.md)",
                cell(studies[-1]["rule"].split("\n\n")[0].rstrip(".")),
                cell(", ".join(sorted({t for c in studies for t in c["tickers"]}))),
                len(studies),
                "<br>".join(f"{k}: {labels.count(k)}" for k in dict.fromkeys(labels)),
            ]
        )
    if rows:
        body += table(["Стратегия", "Правило", "Инструменты", "Исследований", "Этап"], rows)
    else:
        body += ["Здесь появятся папки стратегий по мере публикации исследований.", ""]
    early = sorted(ROOT.glob("[0-9]*_*.ipynb"), reverse=True)
    if early:
        body += ["## Ранние отчёты", "", *(f"- [{p.stem}]({quote(p.name)})" for p in early)]
    write(ROOT / "README.md", body)
