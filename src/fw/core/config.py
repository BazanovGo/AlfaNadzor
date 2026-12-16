from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Name = Annotated[str, Field(pattern=r"^[\w.-]+$", min_length=1, max_length=128)]
Scalar = str | int | float | bool


def digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


class Model(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, hide_input_in_errors=True
    )


class Route(Model):
    engine: Name
    market: Name
    board: Name


class Query(Model):
    source: Name
    tickers: tuple[Name, ...] = Field(min_length=1)
    tf: str = Field(min_length=1)
    start: date
    end: date
    tz: str
    routes: dict[Name, Route] = {}
    futures: bool = Field(strict=True)
    chains: dict[Name, dict[date, Name]] = {}
    automatic: bool = False
    universe_id: str | None = None

    @model_validator(mode="after")
    def check(self) -> Self:
        try:
            ZoneInfo(self.tz)
        except ZoneInfoNotFoundError:
            raise ValueError("Неизвестный часовой пояс") from None
        if self.end < self.start or len(set(self.tickers)) != len(self.tickers):
            raise ValueError("Проверьте даты и уникальность инструментов")
        if self.automatic and (self.source != "algopack" or self.chains or not self.universe_id):
            raise ValueError("Автоматический ролл требует профиль AlgoPack")
        if self.futures != bool(self.chains or self.automatic):
            raise ValueError("Для фьючерсов укажите даты перехода и secid в chains")
        if self.chains and (
            set(self.chains) != set(self.tickers)
            or any(not c or min(c) > self.start for c in self.chains.values())
        ):
            raise ValueError("Для каждого ряда нужен активный контракт на начало периода")
        if self.source == "algopack" and self.routes and set(self.routes) != set(self.tickers):
            raise ValueError("Укажите режимы торгов для всех инструментов")
        return self

    @property
    def key(self) -> str:
        return digest(self.model_dump(mode="json"))


class Instrument(Model):
    tick_size: float | None = Field(default=None, gt=0)
    point_value: float | None = Field(default=None, gt=0)
    contract_size: float | None = Field(default=None, gt=0)
    commission: float = Field(ge=0)
    slippage_ticks: int = Field(ge=0)


class Thresholds(Model):
    alpha: float = Field(gt=0, lt=1)
    min_dsr: float = Field(gt=0, le=1)
    min_trades: int = Field(ge=1)
    min_sharpe: float = Field(ge=0)


class Study(Model):
    name: Name
    data: Query
    instruments: dict[Name, Instrument]
    strategy: Name
    params: dict[Name, Scalar]
    grid: dict[Name, tuple[Scalar, ...]]
    seed: int = Field(ge=0, lt=2**32)
    cash: float = Field(gt=0)
    thresholds: Thresholds
    permutations: int = Field(ge=99)
    oos_from: date | None = None
    higher_tf: tuple[str, ...] = ()
    plugins: tuple[Name, ...] = ()
    metrics: tuple[Name, ...] = ()
    rules: tuple[Name, ...] = ()

    @model_validator(mode="after")
    def check(self) -> Self:
        for spec in self.instruments.values():
            if self.data.automatic and any(
                x is not None for x in (spec.tick_size, spec.point_value, spec.contract_size)
            ):
                raise ValueError(
                    "Для автоматического профиля нужны исторические спецификации из ISS"
                )
            if not self.data.automatic and None in (
                spec.tick_size,
                spec.point_value,
                spec.contract_size,
            ):
                raise ValueError("Задайте tick_size, point_value, contract_size")
        if set(self.instruments) != set(self.data.tickers):
            raise ValueError("Параметры нужны для каждого инструмента")
        if any(not v or len(set(v)) != len(v) for v in self.grid.values()):
            raise ValueError("Сетка содержит пустое измерение или повторы")
        if self.oos_from and not self.data.start < self.oos_from <= self.data.end:
            raise ValueError("Граница OOS вне периода")
        for name in (*self.params, *self.grid):
            if re.search("password|token|key|secret|authorization", name, re.I):
                raise ValueError("Секреты в параметрах запрещены")
        return self


def load(path: str | Path) -> Study:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, yaml.YAMLError):
        raise ValueError("Не удалось прочитать YAML") from None
    return Study.model_validate(raw)
