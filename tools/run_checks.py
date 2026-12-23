"""Run from the repository root before any commit. Never echo file contents."""

import io
import json
import subprocess
import sys
from pathlib import Path

from fw.core.security import inspect_notebook, inspect_text


def allowed_in_notebooks(path: Path) -> bool:
    """Pages, notebooks, P&L figures and trade pages. Local results sit one level deeper."""
    parts = path.parts[1:]
    if len(parts) == 3 and parts[1] == "trades":
        return path.suffix in (".md", ".png", ".csv")
    if path.suffix == ".png":
        return len(parts) == 3 and parts[1] == "figures"
    return len(parts) <= 2 and (path.name in ("README.md", ".gitkeep") or path.suffix == ".ipynb")


def inspect_image(data: bytes) -> None:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG":
            raise ValueError("Ожидается PNG")
        image.load()
        inspect_text(json.dumps(image.info, default=str, ensure_ascii=False))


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
        journal = path.parts[0] == "notebooks" and allowed_in_notebooks(path)
        if not journal and path.suffix in {".csv", ".parquet", ".zip", ".pkl", ".feather"}:
            raise ValueError("Архивы и данные запрещены в Git")
        if path.parts[0] == "notebooks" and not allowed_in_notebooks(path):
            raise ValueError("Локальные результаты исследования попали в список Git")
        staged = subprocess.run(["git", "show", ":" + item], capture_output=True, check=False)
        versions = [staged.stdout] if staged.returncode == 0 else []
        if path.is_file():
            versions.append(path.read_bytes())
        for data in versions:
            if path.suffix == ".png":
                inspect_image(data)
                continue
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
