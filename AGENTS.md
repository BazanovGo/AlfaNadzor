# AlfaNadzor agent guide

Use the repository root as the working directory. Respond in the user's language. Read docs/agents.md for installation, MCP and reporting. Skills in skills/ are optional task guides. Do not install them globally without a request.

1. Work in a dedicated Python 3.13 environment. Run alfanadzor doctor --json. A configured key is not proof of data access. Use only MOEX AlgoPack observations for experiments and tests. Never ask for a secret in chat. Read MOEX_ALGOPACK_KEY from the environment, never log it or commit local data.
2. For a first check run alfanadzor setup, fetch configs/demo.yaml once, then alfanadzor points --config configs/demo.yaml --json. Control exposure is not a strategy. Report gross points, costs excluded, and the number of ticks separately.
3. Establish the strategy, parameters, instrument, trading clock, costs, and IS boundary before running it. Ask for missing choices. Backtest before asking for the optimization grid. No grid selection on OOS. Only run optimize when the user explicitly authorizes locking the selection and opening OOS. Never delete locks or bypass controls to obtain a verdict.
4. Distinguish diagnostic series from verified execution. Do not replace missing historical tick values, schedules or contract terms with current values. Mark unavailable tests explicitly. Preserve failed controls. A pattern observed on OOS requires a new untouched sample.
5. Keep journals, quotes, private notebooks and credentials local. Only publish reviewed public summaries when requested and after the repository checks pass. Never place orders. Before commits run python tools/run_checks.py and disclose skipped tests and failures. Do not commit research outputs if checks fail.
