---
name: alfanadzor-data
description: Получить котировки AlgoPack для AlfaNadzor. Использовать при соответствующем запросе в репозитории BazanovGo/AlfaNadzor.
---

# Получить котировки AlgoPack для AlfaNadzor

Из корня проекта прочитай AGENTS.md и docs/agents.md. Проверь инструмент, secid, RFUD, часовой пояс, период и интервал в конфиге. Для демо выполни alfanadzor setup --quotes demo, для восьми инструментов alfanadzor setup. Архив GitHub Releases не требует ключа. Используй fetch только для прямого доступа к API по запросу. Для существующего кэша вызови check_data_quality в MCP. Перерывы входят в счётчик пропусков. Не удаляй кэш.

Верни команды, статус и пути к локальным отчётам без секретов или исходных котировок.
