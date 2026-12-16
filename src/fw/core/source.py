from abc import ABC, abstractmethod

import pandas as pd

from .config import Query


class DataSource(ABC):
    @abstractmethod
    def fetch(self, query: Query) -> pd.DataFrame: ...
