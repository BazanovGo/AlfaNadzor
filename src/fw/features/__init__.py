from typing import Any

import pandas as pd

from fw.core import features


@features.register("vbt_ma")
def vbt_ma(close: pd.Series, window: int, **kwargs: Any) -> pd.Series:
    import vectorbt as vbt

    return vbt.MA.run(close, window=window, **kwargs).ma


@features.register("talib")
def talib_indicator(data: pd.DataFrame, name: str, **kwargs: Any) -> Any:
    try:
        from talib import abstract
    except ImportError:
        raise ValueError("Установите alfanadzor[talib]") from None
    factory: Any = vars(abstract)["Function"]
    return factory(name)(data, **kwargs)
