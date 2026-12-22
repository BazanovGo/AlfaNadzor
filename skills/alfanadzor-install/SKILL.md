---
name: alfanadzor-install
description: Установить AlfaNadzor и проверить окружение. Использовать при соответствующем запросе в репозитории BazanovGo/AlfaNadzor.
---

# Установить AlfaNadzor и проверить окружение

Из корня проекта прочитай AGENTS.md и docs/agents.md. Создай отдельное окружение Python 3.13. Из корня выполни python -m pip install -e ".[agent,jupyter]", alfanadzor setup, alfanadzor doctor --json и python -m pip check. Для Exchange выполни alfanadzor setup --research. Отдельно укажи статус ключа и реального подключения.

Верни команды, статус и пути к локальным отчётам без секретов или исходных котировок.
