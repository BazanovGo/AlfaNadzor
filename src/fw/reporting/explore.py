"""Local-only notebook companion. No order prices or bars in the public report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

import nbformat as nb
import pandas as pd

from fw.core import Study
from fw.data import manifest, read
from fw.data.series import continuous
from fw.reporting.layout import EXPLORE, locate

# Notebooks sit at different depths. Work from the project root in all of them.
CHDIR = (
    "os.chdir(next(p for p in (Path.cwd(), *Path.cwd().parents) "
    "if (p / 'notebooks').is_dir() and (p / 'data').is_dir()))"
)


class Explorer:
    current: dict[str, Any]

    def __init__(
        self,
        ledger: pd.DataFrame,
        info: dict[str, Any] | None = None,
        bars: pd.DataFrame | None = None,
    ):
        self.trades = ledger.reset_index(drop=True).copy()
        self.trades.index.name = "id"
        self.info = info
        self.points = bars
        self.raw: pd.DataFrame | None = None
        self.period = ""
        self.selected: dict[str, pd.DataFrame] = {}

    def window(self, number: int, around: str = "entry", context: int = 30) -> dict[str, Any]:
        if around not in ("entry", "exit") or not 1 <= context <= 500:
            raise ValueError("Выберите entry или exit и от 1 до 500 баров")
        t = self.trades.loc[number]
        if self.points is not None:
            series = self.points
        else:
            assert self.info is not None
            from fw.agent import PointStudy

            study = (
                Study.model_validate(self.info["config"])
                if "cash" in self.info["config"]
                else PointStudy.model_validate(self.info["config"])
            )
            if self.raw is None or t.period != self.period:
                if manifest(study.data)["checksum"] != self.info["checksum"]:
                    raise ValueError("Кэш отличается от исследования")
                self.raw = (
                    read(study.data, before=study.oos_from)
                    if t.period == "IS"
                    else read(study.data)
                )
                self.period = t.period
                self.selected.clear()
            if t.ticker not in self.selected:
                frame = continuous(study.data, self.raw, t.ticker)
                if t.period == "OOS":
                    assert study.oos_from
                    frame = frame.loc[
                        (frame.tradedate if study.data.automatic else frame.begin.dt.date)
                        >= study.oos_from
                    ]
                self.selected[t.ticker] = frame
            series = self.selected[t.ticker]
        i = int(series.index.searchsorted(t[around]))
        bars = series.iloc[max(0, i - context) : i + context + 1]
        start, end = bars.begin.min(), bars.index.max()
        if self.points is not None:
            from fw.controls.points import ROOT

            files = sorted((ROOT.parent / t.ticker / t.secid).glob("part*.parquet"))
            if not files:
                raise ValueError("Нет исходных минут AlgoPack")
            raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
            for col in ("begin", "end"):
                raw[col] = pd.to_datetime(raw[col]).dt.tz_localize("Europe/Moscow")
            raw = raw.assign(secid=t.secid)
        else:
            assert self.raw is not None
            raw = self.raw.loc[(self.raw.ticker == t.ticker) & (self.raw.secid == t.secid)]
        raw = raw.loc[(raw.begin >= start) & (raw.end <= end)].sort_values("begin")
        rolls = bars.loc[bars.roll, ["secid", "begin", "old_open", "open"]].copy()
        rolls["previous"] = series.secid.shift().reindex(rolls.index)
        return dict(trade=t, bars=bars, raw=raw, rolls=rolls)

    def overview(self, mode: str | None = None) -> Any:
        """Interactive sequence. Hover shows the trade number for show(number)."""
        from plotly.subplots import make_subplots

        modes = list(self.trades["mode"].unique())
        mode = mode or ("net" if "net" in modes else modes[0] if modes else "")
        t = self.trades.loc[self.trades["mode"] == mode].sort_values(
            ["period", "entry"], kind="stable"
        )
        order = list(range(1, len(t) + 1))
        text = [
            f"ID {i} · {r.period} · {r.secid} {r.side}<br>{r.entry} → {r.exit}"
            f"<br>{r.entry_price:g} → {r.exit_price:g}<br>P&L {r.pnl:.4f}"
            for i, r in zip(t.index, t.itertuples(), strict=True)
        ]
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            subplot_titles=("P&L сделки", "Накопленный P&L, отдельно IS и OOS"),
        )
        fig.add_bar(
            x=order,
            y=t.pnl,
            marker_color=["#3987e5" if p >= 0 else "#d03b3b" for p in t.pnl],
            hovertext=text,
            hoverinfo="text",
            showlegend=False,
        )
        for period, group in t.groupby("period", sort=False):
            here = [i for i, p in enumerate(t.period) if p == period]
            fig.add_scatter(
                x=[order[i] for i in here],
                y=group.pnl.cumsum(),
                hovertext=[text[i] for i in here],
                hoverinfo="text+y",
                line_shape="vh",
                line_color="#d95926" if period == "OOS" else "#3987e5",
                name=str(period),
                row=2,
                col=1,
            )
        fig.update_xaxes(title_text="Порядковый номер", row=2, col=1)
        fig.update_layout(height=520, title=f"Последовательность сделок · {mode}")
        return fig

    def show(self, number: int | None = None) -> Any:
        import ipywidgets as w
        import plotly.graph_objects as go
        from IPython.display import clear_output, display

        if self.trades.empty:
            return w.Label("Сделок нет")
        if number is not None and number not in self.trades.index:
            raise ValueError("Нет сделки с таким ID")
        filters = {
            k: w.Dropdown(description=k, options=["*"] + list(self.trades[k].unique()))
            for k in ("period", "mode", "ticker", "side", "secid")
        }
        if number is None and "net" in filters["mode"].options:
            filters["mode"].value = "net"
        order = w.Dropdown(description="Порядок", options=["По времени", "Убытки", "Прибыль"])
        trade = w.Dropdown(description="Сделка", layout=w.Layout(width="95%"))
        back = w.Button(description="← Предыдущая")
        forward = w.Button(description="Следующая →")
        anchor = w.ToggleButtons(options=[("Вход", "entry"), ("Выход", "exit")])
        context = w.IntSlider(
            value=30, min=5, max=200, continuous_update=False, description="± баров"
        )
        output = w.Output()

        def render(*_: Any) -> None:
            with output:
                clear_output(wait=True)
                if trade.value is None:
                    if hasattr(self, "current"):
                        del self.current
                    print("Нет сделок для выбранных фильтров")
                    return
                self.current = self.window(trade.value, anchor.value, context.value)
                t = self.current["trade"]
                b = self.current["bars"]
                display(t.to_frame().T)
                fig = go.Figure()
                for name, g in b.groupby("secid", sort=False):
                    fig.add_candlestick(
                        x=g.begin, open=g.open, high=g.high, low=g.low, close=g.close, name=name
                    )
                for key, label in [("entry", "Вход"), ("exit", "Выход" if t.closed else "Оценка")]:
                    if b.begin.min() <= t[key] <= b.index.max():
                        fig.add_scatter(
                            x=[t[key]],
                            y=[t[key + "_price"]],
                            mode="markers",
                            marker_size=13,
                            name=label,
                        )
                fig.update_layout(
                    height=440, xaxis_rangeslider_visible=False, title="Контрактные цены · Москва"
                )
                display(fig)
                for key, title in [
                    ("rolls", "Переходы между контрактами"),
                    ("bars", "Бары расчёта"),
                    ("raw", "Исходные свечи контракта"),
                ]:
                    frame = self.current[key]
                    print(title, len(frame))
                    if len(frame):
                        display(frame)

        def update(*_: Any) -> None:
            data = self.trades
            for k, box in filters.items():
                if box.value != "*":
                    data = data.loc[data[k] == box.value]
            data = data.sort_values(
                "entry" if order.index == 0 else "pnl", ascending=order.index != 2
            )
            trade.options = [
                (f"#{i} · {r.period} {r.mode} · {r.secid} {r.side} · {r.entry} · {r.pnl:.4f}", i)
                for i, r in zip(data.index, data.itertuples(), strict=True)
            ]
            if trade.options and trade.value is None:
                trade.index = 0
            render()

        for box in [*filters.values(), order]:
            box.observe(update, names="value")
        update()
        if number is not None:
            trade.value = number
            render()

        def step(shift: int) -> None:
            if trade.index is not None:
                trade.index = min(max(trade.index + shift, 0), len(trade.options) - 1)

        back.on_click(lambda _: step(-1))
        forward.on_click(lambda _: step(1))
        for widget in (trade, anchor, context):
            widget.observe(render, names="value")
        return w.VBox(
            [*filters.values(), order, trade, w.HBox([back, forward]), anchor, context, output]
        )


def load_explorer(stem: str) -> Explorer:
    folder = locate(stem)
    info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    trades = pd.read_parquet(folder / "trades.parquet")
    return Explorer(trades, info)


def points(ticker: str, tf: str) -> Explorer:
    from fw.controls.points import ROOT, Profile, boundary, load_bars

    profile = Profile.load(Path("configs/forts.yaml"))
    if ticker not in profile.assets or tf not in profile.timeframes:
        raise ValueError("Неизвестный ряд")
    days = sorted(
        pd.read_parquet(ROOT / ticker / "M5.parquet", columns=["tradedate"]).tradedate.unique()
    )
    bars = load_bars(ROOT / ticker, tf, boundary(days, profile))
    trades = pd.read_csv(
        ROOT / "point_controls" / f"{ticker}_{tf}.csv", parse_dates=["entry", "exit"]
    )
    return Explorer(
        trades.rename(columns={"gross_points": "pnl"}).assign(period="IS", mode="gross"), bars=bars
    )


def companion(stem: str = "", pair: list[str] | None = None) -> Path:
    if pair:
        ticker, tf = pair
        from fw.controls.points import Profile

        profile = Profile.load(Path("configs/forts.yaml"))
        if ticker not in profile.assets or tf not in profile.timeframes:
            raise ValueError("Неизвестный ряд")
        stem = f"points_{ticker}_{tf}"
        expr = f"points({ticker!r}, {tf!r})"
    else:
        locate(stem)
        expr = f"load_explorer({stem!r})"
    dest = EXPLORE / (stem + ".ipynb")
    if dest.exists():
        return dest
    dest.parent.mkdir(exist_ok=True, parents=True)
    links = ""
    if not pair and "/" in stem:
        strategy, name = stem.split("/")
        base = "../../../notebooks/" + quote(strategy)
        links = (
            f"[Описание стратегии]({base}/README.md) · "
            f"[Ноутбук исследования]({base}/{quote(name)}.ipynb)\n\n"
        )
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    book = nb.v4.new_notebook(
        cells=[
            md(
                f"# {stem} · разбор сделок\n\n{links}"
                "Локальные биржевые данные. Не публикуйте этот файл. Выполните все ячейки. "
                "Каждая часть позиции между роллами имеет собственный ID."
            ),
            code(
                f"import os\nfrom pathlib import Path\n{CHDIR}\n"
                "from fw.reporting.explore import load_explorer, points\n"
                f"study = {expr}\nstudy.overview()"
            ),
            md(
                "## Полный журнал\n\nНаведите курсор на график выше, чтобы узнать ID сделки. "
                "Здесь все сделки с ценами. Индекс таблицы — тот же ID."
            ),
            code("study.trades"),
            md(
                "## Сделка на свечах\n\nВыберите фильтры и сделку или листайте кнопками. "
                "Для перехода по ID замените вызов на `study.show(17)`."
            ),
            code("study.show()"),
            md(
                "## Исследование выбранной сделки\n\nПовторите ячейку после смены выбора. "
                "Доступны полные таблицы trades, bars, raw и rolls."
            ),
            code(
                "trades = study.trades\nbars, raw, rolls = [study.current[k] for k in ('bars','raw','rolls')] "
                "if hasattr(study,'current') else (None, None, None)\nraw"
            ),
            md("Для прямого доступа по номеру используйте `study.window(0, 'exit', 50)`."),
        ]
    )
    nb.write(book, dest)
    return dest
