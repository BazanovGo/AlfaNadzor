"""Generate local, editable lesson notebooks. Never run a strategy automatically."""

from pathlib import Path

import nbformat as nb

lessons = [
    ("Введение", "fw doctor --json"),
    ("Данные AlgoPack · один раз на пустом кэше", "fw setup --quotes demo"),
    ("Смена контрактов · нужен полный контрольный кэш первой группы", "fw explore --points BR H4"),
    ("Скользящие средние", "ma_cross"),
    ("Канал Дончиана", "donchian"),
    ("Возврат к среднему", "reversion"),
    ("Импульс", "momentum"),
    ("Переобучение · после утверждённой оптимизации", "fw analyze --config configs/study.yaml"),
    ("Monte Carlo и устойчивость", "fw deep --config configs/study.yaml"),
    ("Опровержение · использует зафиксированный OOS", "fw falsify --config configs/study.yaml"),
    ("Скрытые закономерности", "fw patterns --config configs/study.yaml"),
    ("Портфель", "fw deep --config configs/study.yaml --config configs/second.yaml"),
    ("Разбор сделки · контроль в пунктах", "fw points --config configs/demo.yaml --json"),
]
folder = Path("data/lessons")
folder.mkdir(parents=True, exist_ok=True)
for i, (title, command) in enumerate(lessons):
    path = folder / f"{i:02}.ipynb"
    if path.exists():
        continue
    code = """import os, json, yaml
from pathlib import Path
from fw.agent import invoke
if Path.cwd().name == 'lessons':
    os.chdir('../..')
"""
    if 3 <= i <= 6:
        code += f"""cfg = yaml.safe_load(Path('configs/demo.yaml').read_text(encoding='utf8'))
cfg.update(name='{command}', strategy='{command}', params={dict(fast=10, slow=30) if i == 3 else dict(window=20)!r})
path = Path('configs/example_{command}.yaml')
if not path.exists():
    path.write_text(yaml.safe_dump(cfg), encoding='utf8')
result = invoke(['points','--config',str(path)])
"""
    else:
        code += f"result = invoke({command.replace(' --json', '').split()!r})\n"
    cells = [
        nb.v4.new_markdown_cell(
            f"# {i:02} · {title}\n\nЛокальный пример. Проверьте конфиг до запуска. Параметры учебные. Границы выборки и ограничения описаны в docs/agents.md."
        ),
        nb.v4.new_code_cell(code + "display(result)"),
    ]
    if i == 12:
        cells.append(
            nb.v4.new_code_cell(
                "from fw.reporting.explore import load_explorer\nassert result['ok']\nstudy = load_explorer(Path(result['result']['report']).parent.name)\ndisplay(study.overview())\nstudy.show()"
            )
        )
    nb.write(nb.v4.new_notebook(cells=cells), path)
