from __future__ import annotations

import base64
import html
import io
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import nbformat as nb
import numpy as np
import pandas as pd

from fw import __version__
from fw.core import Study
from fw.core.security import inspect_notebook, inspect_text
from fw.optimize import Research, investigate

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
            for p, values in r.runs.items()
            for m, run in values.items()
        ],
        ignore_index=True,
    )
    return summary, results, trades


def chart(r: Research) -> bytes:
    from matplotlib.figure import Figure

    _, grid, _ = tables(r)
    fig = Figure(figsize=(11, 9), layout="constrained")
    pnl, dd, heat = fig.subplots(3, 1)
    for p, runs in r.runs.items():
        for label, run in runs.items():
            series = run.equity
            cash = r.info["config"]["cash"]
            pnl.plot(series.index, series - cash, label=f"{p} · {label}", linewidth=1.2)
            dd.plot(series.index, series - series.cummax().clip(lower=cash), linewidth=1.1)
    pnl.set_title("Накопленная прибыль · RUB")
    pnl.legend(ncol=2)
    dd.set_title("Просадка · RUB")
    keys = ["params." + k for k in r.info["config"]["grid"]]
    if len(keys) >= 2:
        pivot = grid.pivot_table(
            index=keys[0], columns=keys[1], values="net.sharpe", aggfunc="mean"
        )
    else:
        pivot = grid.set_index(keys[0] if keys else grid.index)[["net.sharpe"]]
    image = heat.imshow(pivot.to_numpy(), aspect="auto", cmap="RdYlGn")
    heat.set_xticks(np.arange(len(pivot.columns)), pivot.columns, rotation=35)
    heat.set_yticks(np.arange(len(pivot.index)), pivot.index)
    heat.set_xlabel(keys[1] if len(keys) > 1 else "")
    heat.set_ylabel(keys[0] if keys else "Вариант")
    heat.set_title("IS · средний Sharpe после издержек по сочетаниям параметров")
    fig.colorbar(image, ax=heat)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115)
    return buf.getvalue()


def replay(info: dict[str, Any]) -> Research:
    return investigate(
        Study.model_validate(info["config"]),
        optimize=info["optimized"],
        override=info["override"],
        replay=info,
    )


def export(r: Research) -> Path:
    info = r.info
    cfg = info["config"]
    inspect_text(json.dumps(info, ensure_ascii=False))
    folder = Path("notebooks")
    folder.mkdir(exist_ok=True)
    n = (
        max(
            [
                int(p.name.split("_")[0])
                for p in folder.glob("[0-9]*_*.ipynb")
                if p.name.split("_")[0].isdigit()
            ],
            default=0,
        )
        + 1
    )
    stem = f"{n:02d}_{cfg['name']}"
    target = folder / (stem + ".ipynb")
    side = folder / stem
    side.mkdir(exist_ok=True)
    summary, grid, orders = tables(r)
    image = chart(r)
    for name, table in (("metrics", summary), ("grid", grid), ("trades", orders)):
        table.to_parquet(side / (name + ".parquet"))
        table.to_csv(side / (name + ".csv"), encoding="utf-8-sig")
    encoded = base64.b64encode(image).decode()
    page = (
        "<!doctype html><meta charset=utf-8><title>" + html.escape(stem) + "</title>"
        "<style>body{font:15px system-ui;margin:3rem}table{border-collapse:collapse}"
        "td,th{padding:.35rem;border:1px solid #ccc}img{max-width:100%}</style>"
        f"<h1>{html.escape(stem)}</h1><p>{html.escape(str(info['verdict']))}</p>"
        f"<p>Обход controls: {info['override']}</p><img src='data:image/png;base64,{encoded}'>"
        + summary.to_html()
        + grid.to_html()
        + f"<p>{DISCLAIMER}</p>"
    )
    (side / "report.html").write_text(page, encoding="utf-8")
    (side / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    commit = rev.stdout.strip() if rev.returncode == 0 else "нет коммита"
    now = datetime.now(ZoneInfo("Europe/Moscow")).isoformat(timespec="seconds")
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell

    def pretty(obj: Any) -> str:
        return "\n\n```json\n" + json.dumps(obj, ensure_ascii=False, indent=2) + "\n```"

    cells = [
        md(f"# {stem}\n\n{now} · AlfaNadzor {__version__} · {commit} · seed {cfg['seed']}"),
        md(
            f"**{info['verdict']['label']}** · {cfg['strategy']} · {', '.join(cfg['data']['tickers'])} · {cfg['data']['tf']}\n\n"
            "[Все исследования](README.md) · [Результаты](#результаты-до-и-после-издержек) · [Разбор сделок](#разбор-сделок)\n\n"
            "Параметры выбранного варианта"
            + pretty(info["selection"]["records"][info["selection"]["best"]]["params"])
        ),
        md("## Конфигурация" + pretty(cfg)),
        md(
            "## Данные и качество"
            + pretty({k: info[k] for k in ("checksum", "quality", "warnings")})
        ),
        md(f"## Контрольные испытания · обход {info['override']}" + pretty(info["controls"])),
        md(
            f"## Проверено вариантов IS — {info['trials']}\n\nDSR и блочная рандомизация с поправкой Бонферрони."
        ),
        code(
            "import json, os\nfrom pathlib import Path\nfrom IPython.display import display, Image\n"
            "from fw.reporting import replay, tables, chart\n"
            "if Path.cwd().name == 'notebooks':\n    os.chdir('..')\n"
            f"info = json.loads({json.dumps(info, ensure_ascii=False)!r})\n"
            "result = replay(info)\nsummary, grid, trades = tables(result)"
        ),
        md("## Результаты до и после издержек"),
        code("display(summary)\ndisplay(grid.head(10))\ndisplay(Image(data=chart(result)))"),
        md(
            "## Разбор сделок\n\nНомер строки соответствует ID в локальном журнале. Для свечей и роллов откройте "
            f"`data/explore/{stem}.ipynb` в Jupyter после генерации отчёта. На GitHub доступны сохранённые результаты."
        ),
        code(
            "display(trades.groupby(['period','mode','ticker','side']).pnl.agg(['count','sum','mean']))"
        ),
        code(
            "display(trades.loc[trades.closed.eq(True)].drop(columns=['entry_price','exit_price']).head(12))"
        ),
        md("## Вердикт" + pretty(info["verdict"])),
        md(DISCLAIMER),
    ]
    book = nb.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}
        },
    )
    inspect_notebook(book)
    from nbconvert.preprocessors import ExecutePreprocessor

    ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(
        book, {"metadata": {"path": str(folder.resolve())}}
    )
    inspect_notebook(book)
    nb.validate(book)
    nb.write(book, target)
    from fw.reporting.explore import companion

    print(companion(stem))
    index = folder / "README.md"
    index.write_text(
        "# Исследования AlfaNadzor\n\n[Как открыть результаты и исследовать сделки в Jupyter](../README.md#публикации-и-разбор-сделок-в-jupyter)\n\n"
        + "\n".join(
            f"- [{p.stem}]({p.name})" for p in sorted(folder.glob("[0-9]*_*.ipynb"), reverse=True)
        )
        + "\n",
        encoding="utf-8",
    )
    return target
