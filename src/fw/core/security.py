import json
import os
import re
from typing import Any

SENSITIVE = re.compile(
    r"(?i)(?:eyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]+|gh[pousr]_[\w]{20,}|github_pat_[\w]{20,}|bearer\s+[a-z0-9._-]{12,}|https?://[^/\s]+:[^/\s]+@|(?:[a-z]:[\\/]+users|/home|/users)[\\/]+[^\\/\s]+|(?:MOEX_ALGOPACK_KEY|api_key|access_token|password|secret|token)[\"']?\s*[:=]\s*[\"']?[\w.-]{8,})"
)


def inspect_text(text: str) -> None:
    key = os.getenv("MOEX_ALGOPACK_KEY")
    if (key and key in text) or SENSITIVE.search(text):
        raise ValueError(
            "Обнаружен секрет или путь с именем пользователя. Публикация заблокирована"
        )


def inspect_notebook(doc: Any) -> None:
    inspect_text(json.dumps(doc, ensure_ascii=False))
    for cell in doc["cells"]:
        if any(o.get("output_type") == "error" for o in cell.get("outputs", [])):
            raise ValueError("Ноутбук содержит ошибку")
