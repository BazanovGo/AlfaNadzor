"""Is a strategy page complete enough to publish? Usage: check_publication.py SMA [RSI ...]"""

import re
import sys
from pathlib import Path
from urllib.parse import unquote

from fw.reporting.catalog import BEGIN, EMPTY, cards
from fw.reporting.layout import ROOT

LINK = re.compile(r"\]\(([^)#]+)(?:#[^)]*)?\)")


def broken(page: Path) -> list[str]:
    links = [unquote(x) for x in LINK.findall(page.read_text(encoding="utf-8"))]
    return [
        f"{page.name}: нет файла {x}"
        for x in links
        # The candle explorer is local by design.
        if "://" not in x and "data/explore" not in x and not (page.parent / x).exists()
    ]


def problems(folder: Path) -> list[str]:
    page = folder / "README.md"
    if not page.is_file():
        return ["нет README.md, сначала выполните расчёт"]
    text = page.read_text(encoding="utf-8")
    found = broken(page)
    if "Главный вывод." not in text.split(BEGIN)[0]:
        found.append("над меткой alfanadzor:begin нет строки «Главный вывод.»")
    if EMPTY in text or "## Выводы исследователя" not in text:
        found.append("не заполнен раздел «Выводы исследователя»")
    for card in cards(folder):
        stem = card["stem"]
        if not card.get("plain"):
            found.append(f"{stem}: в docstring стратегии нет абзаца «Простыми словами:»")
        journal = card.get("journal")
        if not journal:
            found.append(f"{stem}: старый отчёт без списка сделок, повторите notebook или points")
            continue
        listed = 0
        for item in journal["pages"]:
            part = folder / "trades" / item["file"]
            if part.is_file():
                found += broken(part)
                listed += len(re.findall(r"^\| \d+ \|", part.read_text(encoding="utf-8"), re.M))
        if listed != journal["legs"]:
            found.append(f"{stem}: в списках {listed} сделок из {journal['legs']}")
        for suffix in ("", "_trades", "_patterns"):
            if not (folder / "figures" / f"{stem}{suffix}.png").is_file():
                found.append(f"{stem}: нет графика {stem}{suffix}.png")
    return found


def main() -> int:
    if len(sys.argv) < 2:
        print("Укажите папку стратегии, например SMA")
        return 2
    failed = False
    for name in sys.argv[1:]:
        found = problems(ROOT / name)
        failed |= bool(found)
        print(f"{name}: " + ("страница полная" if not found else "не готова"))
        for line in found:
            print("- " + line)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
