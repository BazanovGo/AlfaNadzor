"""Run from the repository root before any commit. Never echo file contents."""

import json
import subprocess
import sys
from pathlib import Path

from fw.core.security import inspect_notebook, inspect_text


def scan() -> None:
    files = (
        subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
        )
        .decode()
        .split("\0")
    )
    for item in filter(None, files):
        path = Path(item)
        if path.parts[0] == "data" or (
            path.name.startswith(".env") and path.name != ".env.example"
        ):
            raise ValueError("Локальные данные или секретный файл попали в список Git")
        if path.suffix in {".csv", ".parquet", ".zip", ".pkl", ".feather"}:
            raise ValueError("Архивы и данные запрещены в Git")
        staged = subprocess.run(["git", "show", ":" + item], capture_output=True, check=False)
        versions = [staged.stdout] if staged.returncode == 0 else []
        if path.is_file():
            versions.append(path.read_bytes())
        for data in versions:
            text = data.decode("utf-8-sig")
            inspect_text(text)
            if path.suffix == ".ipynb":
                book = json.loads(text)
                inspect_notebook(book)
                if not any(cell.get("outputs") for cell in book["cells"]):
                    raise ValueError("В ноутбуке отсутствуют выводы")


def main() -> int:
    try:
        scan()
    except Exception:
        print("FAIL · проверка файлов Git. Проверьте секреты, артефакты и выводы ноутбуков")
        return 1
    print("OK · проверка файлов Git", flush=True)
    failed = []
    for args in (
        ["ruff", "check", "."],
        ["mypy", "src", "tests", "tools"],
        ["pytest", "-q"],
        ["fw.cli", "controls"],
    ):
        result = subprocess.run([sys.executable, "-m", *args], check=False)
        if result.returncode:
            failed.append(args[0])
    if failed:
        print("Не пройдены проверки — " + ", ".join(failed))
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
