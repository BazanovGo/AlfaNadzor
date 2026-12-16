"""Adapters return bar opening and closing times and the unadjusted OHLCV."""

from pathlib import Path
from typing import Any

import pandas as pd

from fw.core import Query, sources
from fw.core.source import DataSource

from .moex import AlgoPack


@sources.register("frame")
class Frame(DataSource):
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame

    def fetch(self, query: Query) -> pd.DataFrame:
        return self.frame.copy(deep=True)


@sources.register("files")
class Files(DataSource):
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def fetch(self, query: Query) -> pd.DataFrame:
        match self.path.suffix.lower():
            case ".csv":
                return pd.read_csv(self.path)
            case ".parquet":
                return pd.read_parquet(self.path)
            case _:
                raise ValueError("Нужен файл CSV или Parquet")


def fetch(query: Query, **options: Any) -> Path:
    from fw.data import save

    return save(query, sources.get(query.source)(**options).fetch(query))


__all__ = ["AlgoPack", "DataSource", "Files", "Frame", "fetch"]
