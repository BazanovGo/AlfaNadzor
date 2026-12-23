"""Index of strategies and one description page per strategy, rebuilt from saved notebooks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fw.reporting.figures import VERDICTS, num
from fw.reporting.layout import EXPLORE, ROOT

BEGIN, END = "<!-- alfanadzor:begin -->", "<!-- alfanadzor:end -->"
EMPTY = "Этот раздел заполняется вручную и сохраняется при обновлении страницы."
NOTES = f"\n## Выводы исследователя\n\n{EMPTY}\n"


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


GLOSSARY = [
    "## Словарик",
    "",
    "- **Long и Short.** Long зарабатывает на росте цены, Short — на падении.",
    "- **IS, обучающий период.** История, на которой выбирают правила. Хороший результат здесь "
    "ещё ничего не гарантирует: правила подогнаны под эти данные.",
    "- **OOS, отложенный период.** История, которую спрятали до конца, как контрольную с "
    "незнакомыми задачами.",
    "- **P&L.** Сколько заработано или потеряно.",
    "- **Издержки.** Комиссия и проскальзывание, плата за каждую сделку.",
    "- **Просадка.** Насколько счёт опускался от своей лучшей отметки.",
    "- **Sharpe.** Прибыль в сравнении с тем, как сильно её трясёт. Чем больше, тем ровнее.",
    "- **Profit factor.** Сколько заработано на каждую потерянную единицу. Меньше 1 — убыток.",
    "- **p с поправкой Холма.** Насколько легко такую закономерность получить случайно. "
    "Близко к 1 — легко, меньше 0,05 — трудно.",
    "",
]


def anchor(stem: str) -> str:
    return stem.lower().replace(".", "")


def main_metrics(c: dict[str, Any], period: str) -> tuple[str, dict[str, Any]] | None:
    modes = c["metrics"].get(period)
    if not modes:
        return None
    mode = "net" if "net" in modes else "gross"
    return mode, modes[mode]


def summary(c: dict[str, Any]) -> list[str]:
    """Facts for a reader without experience, then short answers. No verdict here."""
    found = main_metrics(c, "IS")
    if not found:
        return []
    mode, m = found
    unit, j = c["unit"], c.get("journal", {})
    cost = "после издержек" if mode == "net" else "до издержек"
    text = [
        f"- Система торговала {', '.join(c['tickers'])} с {c['first']} по {c['last']} на интервале "
        f"{c['tf']}. На обучающем периоде закрыто сделок: {m['trades']}.",
    ]
    if m["win_rate"] is not None:
        text += [f"- Из каждых 10 сделок прибыльны примерно {m['win_rate'] * 10:.0f}."]
    if j.get("mean_win") is not None and j.get("mean_loss") is not None:
        text += [
            f"- Средняя прибыльная сделка приносит {num(j['mean_win'])} {unit}, средняя убыточная "
            f"забирает {num(-j['mean_loss'])} {unit}."
        ]
    text += [
        f"- Итог обучающего периода {cost}: **{num(m['net_profit'])} {unit}**. По пути счёт "
        f"опускался на {num(m['max_drawdown'])} {unit}."
    ]
    if m["trades"] < 100:
        text += ["- Сделок меньше ста, поэтому случай сильно влияет на все числа."]
    rows = [
        [
            "Заработала ли на обучающем периоде?",
            "да" if m["net_profit"] > 0 else "нет",
            f"{num(m['net_profit'])} {unit} {cost}",
        ]
    ]
    gross = c["metrics"]["IS"].get("gross")
    if mode == "gross":
        rows += [["Хватает ли прибыли на издержки?", "не проверено", "расчёт без издержек"]]
    elif gross:
        rows += [
            [
                "Сколько забрали издержки?",
                f"{num(gross['net_profit'] - m['net_profit'])} {unit}",
                f"до издержек {num(gross['net_profit'])}, после {num(m['net_profit'])}",
            ]
        ]
    other = main_metrics(c, "OOS")
    rows += [
        [
            "Что было на отложенном периоде?",
            "закрыт" if not other else "прибыль" if other[1]["net_profit"] > 0 else "убыток",
            f"{num(other[1]['net_profit'])} {unit}, сделок {other[1]['trades']}"
            if other
            else "оставлен для честной проверки",
        ]
    ]
    p = j.get("p_holm")
    rows += [
        [
            "Есть ли закономерность для фильтра?",
            "мало данных" if p is None else "есть кандидат" if p < 0.05 else "надёжной пока нет",
            "—" if p is None else f"лучшее p с поправкой {p:.3f}, порог 0,05",
        ]
    ]
    return [
        "#### Главное за минуту",
        "",
        *text,
        "",
        *table(["Вопрос", "Ответ", "Результат"], rows),
    ]


def trade_links(c: dict[str, Any]) -> list[str]:
    j = c.get("journal")
    if not j:
        return []

    def pick(row: dict[str, Any]) -> str:
        link = f"[№ {row['id']}](trades/{quote(row['file'])})"
        return f"{link} {row['side']} {row['start']}, {num(row['pnl'])}"

    body = [
        "#### Все сделки",
        "",
        f"Записей в списке: {j['legs']}. На каждой странице график с номерами сделок и таблица "
        "с ценами входа и выхода. При смене контракта позиция делится на части. "
        f"[Все сделки в CSV для Excel](trades/{quote(j['csv'])}).",
        "",
    ]
    if j["best"]:
        body += ["- **Самые прибыльные:** " + "; ".join(map(pick, j["best"])) + "."]
    if j["worst"]:
        body += ["- **Самые убыточные:** " + "; ".join(map(pick, j["worst"])) + "."]
    for s in j["streak"]:
        body += [
            f"- **Самая дорогая серия убытков:** [№ {s['first_id']}–{s['last_id']}]"
            f"(trades/{quote(s['file'])}), подряд {s['n']}, {num(s['pnl'])} {c['unit']}."
        ]
    rows = [
        [
            f"[№ {p['first_id']}–{p['last_id']}](trades/{quote(p['file'])})",
            p["period"],
            cell(p["ticker"]),
            f"{p['start']} — {p['end']}",
            p["n"],
            p["wins"],
            num(p["pnl"]),
        ]
        for p in j["pages"]
    ]
    header = ["Сделки", "Период", "Инструмент", "Даты", "Число", "Прибыльных", "P&L"]
    return [*body, "", *table(header, rows)]


def study_section(c: dict[str, Any], strategy: str) -> list[str]:
    """One order for every publication: idea, result, trades, reasons, limits, next step."""
    stem = c["stem"]
    book = quote(stem) + ".ipynb"

    def image(suffix: str, title: str, reading: str) -> list[str]:
        file = "figures/" + quote(stem + suffix) + ".png"
        return [f"[![{title} {stem}]({file})]({book})", "", f"**Как читать.** {reading}", ""]

    body = [
        f"### {stem}",
        "",
        f"**{cell(c['name'])}. {verdict(c)}.** {cell(c['reason'])}",
        "",
        *summary(c),
        "#### Результаты",
        "",
        *image(
            "",
            "Результаты",
            (
                "На картах каждая клетка — один вариант настроек: синий заработал, красный потерял. "
                "Большое синее пятно надёжнее одинокой синей клетки. "
                if c.get("grid")
                else ""
            )
            + "Линия P&L показывает счёт: вверх — заработок, вниз — потери. "
            "График просадки показывает, как глубоко счёт падал от лучшей отметки.",
        ),
    ]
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
        *trade_links(c),
        *image(
            "_trades",
            "Сделки",
            "Столбик — одна сделка. Ниже видно, из чего сложился итог: из многих небольших сделок "
            "или из нескольких крупных. Если всё держится на двух-трёх сделках, итог хрупкий.",
        ),
        "#### Почему сделки прибыльны или убыточны",
        "",
        *image(
            "_patterns",
            "Закономерности",
            "Сделки разложены по условиям, известным до входа. Столбик вниз — такие сделки в среднем "
            "теряли. Число p подсказывает, легко ли увидеть такую разницу случайно. "
            "Используется только обучающий период.",
        ),
        "#### Что эти данные показывают и чего не показывают",
        "",
        "- **Показывают,** где система входила и выходила, сколько держала сделку, на чём "
        "зарабатывала и где теряла.",
        "- **Не показывают,** что будет дальше. Прошлое не обязано повториться.",
        f"- **Проверено вариантов:** {c['trials']}. Чем их больше, тем легче найти удачный случайно.",
    ]
    if "net" not in c["metrics"].get("IS", {"net": None}):
        body += ["- **Издержки не вычтены.** После комиссии и проскальзывания итог будет хуже."]
    if "OOS" in c["metrics"]:
        body += ["- **OOS уже открыт.** Новому фильтру нужен новый нетронутый период."]
    body += [
        "",
        "#### Изучить самому",
        "",
        f"- [Ноутбук исследования]({book}) — настройки, метрики, контрольные испытания",
        f"- [Последовательность сделок]({book}#Trades) и [закономерности]({book}#Patterns) в ноутбуке",
        f"- [Сделки на свечах](../../{quote((EXPLORE / strategy / stem).as_posix())}.ipynb) — "
        "интерактивно, только в JupyterLab на компьютере с данными",
        "",
        "#### Вопросы: что делать с этими данными дальше",
        "",
    ]
    body += [
        f"{i}. **{q['topic']}.** {q['data']} {q['question']} _{'; '.join(q['options'])}._"
        for i, q in enumerate(c.get("questions", []), 1)
    ]
    return [*body, ""]


def strategy_page(folder: Path) -> list[dict[str, Any]]:
    studies = cards(folder)
    if not studies:
        return []
    body = [f"# {folder.name}", "", "[← Все исследования](../README.md)", ""]
    if plain := studies[-1].get("plain"):
        body += ["## Простыми словами", "", plain, ""]
    body += ["## Правило", ""]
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
                f"[{cell(c['name'])}](#{anchor(c['stem'])})",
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
    for c in studies:
        body += study_section(c, folder.name)
    body += GLOSSARY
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
