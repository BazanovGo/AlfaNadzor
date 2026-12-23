---
name: alfanadzor-report
description: Подготовить отчёт AlfaNadzor в Jupyter. Использовать при соответствующем запросе в репозитории BazanovGo/AlfaNadzor.
---

# Подготовить отчёт AlfaNadzor в Jupyter

Из корня проекта прочитай AGENTS.md и docs/agents.md. Для сохранённого запуска используй alfanadzor notebook --config FILE. Публичный отчёт ищи в notebooks/<СТРАТЕГИЯ>, начни с README.md папки. Локальный разбор на свечах лежит в data/explore/<СТРАТЕГИЯ>. Для points используй пути page, public_notebook и notebook из JSON. Вердикт показывай только по просьбе пользователя через notebook --final. Заверши отчёт вопросами из поля questions. Выводы пиши в раздел «Выводы исследователя» страницы стратегии, вне меток alfanadzor. Все сделки с ценами лежат в notebooks/<СТРАТЕГИЯ>/trades, их можно публиковать. Чтобы выложить результаты на GitHub, следуй skills/alfanadzor-publish/SKILL.md.

Верни команды, статус и пути к локальным отчётам без секретов или исходных котировок.
