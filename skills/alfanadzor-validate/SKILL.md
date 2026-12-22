---
name: alfanadzor-validate
description: Проверить статистическую устойчивость в AlfaNadzor. Использовать при соответствующем запросе в репозитории BazanovGo/AlfaNadzor.
---

# Проверить статистическую устойчивость в AlfaNadzor

Из корня проекта прочитай AGENTS.md и docs/agents.md. После фиксации выбора запусти alfanadzor analyze --config FILE. Задай --horizon и --embargo в днях. Приведи PBO, CPCV, Walk-Forward, PSR, DSR, Monte Carlo и размер выборки. Эти окна находятся внутри IS.

Верни команды, статус и пути к локальным отчётам без секретов или исходных котировок.
