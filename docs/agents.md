# AlfaNadzor для локальных AI-агентов

Код распространяется по [Apache 2.0](../LICENSE). Права на данные и условия сторонних библиотек определяются отдельно. Агенту нужен доступ к Python, рабочему каталогу и к GitHub Releases. Ключ нужен только для прямого доступа к API MOEX. Ключ задаёт владелец в MOEX_ALGOPACK_KEY через окружение своего процесса. Не вставляйте секреты в чат или JSON. Для Windows доступен tools/set_key.ps1.

## Чистая установка из GitHub

```sh
git clone https://github.com/BazanovGo/AlfaNadzor.git
cd AlfaNadzor
python -m venv .venv
```

В PowerShell активируйте `.\.venv\Scripts\Activate.ps1`, в Linux — `source .venv/bin/activate`. Рекомендуется Python 3.13.

```sh
python -m pip install -e ".[agent,jupyter]"
alfanadzor setup
alfanadzor doctor --json
python -m pip check
python tools/check_mcp.py
```

Для расширенной статистики и атак отдельно выполните `alfanadzor setup --research`. Нужны Git и доступ к закреплённому коммиту Exchange. В PowerShell используйте alfanadzor или fw.exe, поскольку fw вызывает Format-Wide. Без клонирования пакет создаст demo.yaml через setup, но для групповых проверок и уроков нужен репозиторий.

## Первый контроль

```sh
alfanadzor points --config configs/demo.yaml --json
python tools/check_mcp.py --cached
python tools/examples.py
python -m jupyterlab
```

Первый setup загружает архивы BR, NG, GOLD, MXI, Si, UCNY, TTF и COFFEE и контрольную выборку BRJ3 в data/releases/quotes-2026-12-15 без ключа. Повторный запуск проверяет локальные ZIP по размеру и SHA-256. Повреждённый архив нужно перенести отдельно и повторить setup. Для выбора используйте --quotes demo, --quotes BR или --quotes none. Пример другого исследования — скопируйте configs/demo.yaml, замените tf на H4 и запустите alfanadzor points --config с путём копии. Для нового контракта измените также тикер, routes, chains, даты и границу IS. Доступны M1, M5, M15, H1 и H4. Укажите точный идентификатор папки контракта из ZIP, включая суффикс года при наличии. Подготовленные серии не подтверждают исторические спецификации для RUB. В демо используются минутные свечи BRJ3 за 13–17 февраля 2023 года. Контроль удерживает один контракт до последнего открытия. Это проверка учёта. В JSON поля ok, exit_code и result. Последнее содержит структуру или текст вывода старых команд. Код 2 означает ошибку, код 1 требует разбора статуса. Для points журнал и сводка находятся в локальном подкаталоге notebooks, интерактивный файл в data/explore.

В data/lessons появятся 13 редактируемых ноутбуков. Урок 02 требует предварительного alfanadzor controls --points. Уроки 03–06 используют демонстрационный кэш. Выберите пример до запуска. В собственной копии demo.yaml задайте ma_cross с fast и slow donchian, reversion или momentum с window либо psar со start, step и maximum. Пункты доступны для одного фьючерса на IS, включая цепочку с явно заданными датами переходов. Закрытие принудительное на последнем открытии, комиссии нулевые, проскальзывание отражено отдельно в тиках. Числа не подтверждают результат после издержек. Уроки 07–11 требуют собственных завершённых оптимизаций в RUB, configs/study.yaml и для портфеля configs/second.yaml. См. [методологию](../README.md). Диагностические данные не разрешают открытие OOS.

## Локальный MCP

Настройте клиент с поддержкой stdio. Замените пути на абсолютные. В Windows используйте .venv/Scripts/python.exe. Если клиент не поддерживает cwd, запускайте его из корня проекта.
```json
{"mcpServers":{"alfanadzor":{"command":"/path/AlfaNadzor/.venv/bin/python","args":["-m","fw.cli","mcp"],"cwd":"/path/AlfaNadzor"}}}
```
Передавайте переменную ключа только через защищённые настройки клиентского приложения при необходимости загрузки. Сервер не слушает сетевой порт. Агент может отправлять полученные ответы провайдеру модели. Используйте inspect_trade только в доверенном окружении с правом обработки этих данных.

* get_status, list_strategies, list_instruments — возможности и окружение.
* download_data, check_data_quality, run_backtest — загрузка, проверка и расчёт. Для name укажите имя YAML из configs без расширения, например demo. По умолчанию unit равен points.
* optimize_strategy фиксирует параметры и открывает OOS. Вызывайте только после согласования.
* research принимает controls, analyze, patterns, deep, falsify, notebook или verdict. В analyze объединены Walk-Forward, CPCV, PBO и Monte Carlo.
* Ответы на расчёт содержат stage, metrics и questions. Пока идёт исследование, вердикта в них нет. Агент задаёт вопросы пользователю. Вердикт запрашивается действием verdict.
* get_report, compare_experiments, analyze_portfolio — отчёты и сопоставление исследований.
* inspect_trade принимает имя каталога отчёта, номер строки и окно до 50 баров с каждой стороны. Плагины стратегий отключены для входных конфигов MCP. Работайте в доверенной локальной копии.

Указания для агентов — [AGENTS.md](../AGENTS.md). В [skills](../skills) выберите нужные каталоги и подключите их по инструкции своего клиента. Для агентов без поддержки Skills достаточно CLI. Пример запроса — «Прочитай AGENTS.md. Проверь окружение, загрузи демо при отсутствии кэша и покажи результат в пунктах без открытия OOS».

## Docker и ручной релиз

```sh
docker build -t alfanadzor .
docker run --rm alfanadzor
docker run --rm -i alfanadzor mcp
```

Образ содержит базовый пакет, демо и MCP. Для сохранения данных между запусками используйте тома /app/data и /app/notebooks с правом записи для analyst. Для загрузки передайте -e MOEX_ALGOPACK_KEY из окружения.

Владелец настраивает на PyPI Trusted Publisher для BazanovGo/AlfaNadzor, файла publish.yml и среды pypi. Проверьте доступность имени и ограничьте среду утверждением владельца. После успешной проверки установки выберите в Actions Manual PyPI release, ветку main и введите версию из pyproject.toml. Обычный push публикацию не запускает.
