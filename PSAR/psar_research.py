"""Полный пересчёт исследования PSAR из архивов минутных котировок.

python PSAR/psar_research.py [data/releases/quotes-2026-12-15] [data/psar_study]

Архивы скачивает команда alfanadzor setup, alias_fragments.zip из того же релиза — отдельно. Сигнал — по закрытию бара, сделка — по следующему открытию,
разрыв между контрактами в прибыль не входит. Единица расчёта — минимальный шаг цены.
"""

import io
import itertools
import json
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import talib
from numba import njit
from psar_trend import target_position

from fw.features import _psar

HERE = Path(__file__).parent
CONFIG = json.loads((HERE / "chains.json").read_text(encoding="utf-8"))
STEP: dict[str, float] = CONFIG["steps"]
CORE = ["BR", "NG", "GOLD", "Si", "MXI", "UCNY"]
FRAMES = {"M5": "5min", "M30": "30min", "H1": "1h", "H4": "4h", "D1": "1D"}
RULE = ("atr", 0.01, 0.1, 200, 3.0)
GRID = list(
    itertools.product(
        (0.005, 0.0075, 0.01, 0.015, 0.02, 0.03),
        (0.05, 0.1, 0.2),
        (50, 100, 150, 200, 250, 300),
        (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0),
    )
)
PUBLISHED = [
    ("H1", ("atr", 0.02, 0.2, 100, 6.0)),
    ("D1", ("dmi18", 0.02, 0.2, 0, 0)),
    ("D1", ("flip", 0.03, 0.3, 0, 0)),
    ("D1", ("flip", 0.02, 0.2, 0, 0)),
    ("D1", ("heikin", 0.02, 0.2, 0, 0)),
    ("D1", ("combo", 0.02, 0.2, 25, 0)),
    ("M30", ("alligator", 0.02, 0.2, 1.5, 0)),
    ("H1", ("combo", 0.02, 0.2, 25, 0)),
    ("H1", ("macd", 0.02, 0.2, 1.0, 0)),
    ("H1", ("flip", 0.02, 0.2, 0, 0)),
    ("D1", ("counter_long", 0.02, 0.2, 0, 0)),
    ("M30", ("flip", 0.02, 0.2, 0, 0)),
]
COMMON = [("flip", 0.02, 0.2, 0, 0), RULE, ("sma", 0, 0, 200, 0)]
EXTRA = {
    "M5": [("daily", 0.005, 0.1, 50, 0)],
    "H1": [("daily", 0.005, 0.2, 50, 0)],
    "H4": [
        ("flip", 0.01, 0.1, 0, 0),
        ("flip_sma", 0.01, 0.1, 200, 0),
        ("flip_atr", 0.01, 0.1, 0, 3.0),
    ],
}


@njit(cache=False)
def gate(side: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Вход в сторону SAR, когда фильтр согласен. Выход при смене фазы SAR."""
    out = np.zeros(len(side))
    position = 0.0
    for t in range(1, len(side)):
        if side[t] != side[t - 1]:
            position = 0.0
        if position == 0.0 and ok[t]:
            position = side[t]
        out[t] = position
    return out


@njit(cache=False)
def bracket(sig, high, low, close, level, reward):  # type: ignore[no-untyped-def]
    """Одна сделка за раз. Стоп — SAR в баре сигнала, цель — кратна риску."""
    out = np.zeros(len(close))
    position = stop = goal = 0.0
    for t in range(1, len(close)):
        if (position > 0 and (low[t] <= stop or high[t] >= goal)) or (
            position < 0 and (high[t] >= stop or low[t] <= goal)
        ):
            position = 0.0
        if position == 0 and sig[t] != 0 and (close[t] - level[t]) * sig[t] > 0:
            position = sig[t]
            stop = level[t]
            goal = close[t] + reward * (close[t] - level[t])
        out[t] = position
    return out


@njit(cache=False)
def trail(sig, high, low, atr, multiple):  # type: ignore[no-untyped-def]
    """Вход по sig, выход по скользящему стопу multiple * ATR."""
    out = np.zeros(len(high))
    position = extreme = stop = 0.0
    for t in range(1, len(high)):
        if position != 0:
            if (position > 0 and low[t] <= stop) or (position < 0 and high[t] >= stop):
                position = 0.0
            elif position > 0:
                extreme = max(extreme, high[t])
                stop = max(stop, extreme - multiple * atr[t])
            else:
                extreme = min(extreme, low[t])
                stop = min(stop, extreme + multiple * atr[t])
        if sig[t] != 0 and sig[t] != position and np.isfinite(atr[t]):
            position = sig[t]
            extreme = high[t] if position > 0 else low[t]
            stop = extreme - position * multiple * atr[t]
        out[t] = position
    return out


@njit(cache=False)
def heikin(op, high, low, close):  # type: ignore[no-untyped-def]
    body = (op + high + low + close) / 4
    start = np.empty_like(op)
    start[0] = (op[0] + close[0]) / 2
    for t in range(1, len(op)):
        start[t] = (start[t - 1] + body[t - 1]) / 2
    return np.maximum(high, np.maximum(start, body)), np.minimum(low, np.minimum(start, body))


def minutes(folder: Path, asset: str) -> pd.DataFrame:
    """Минутные свечи нужных контрактов из архивов релиза."""
    needed = set(CONFIG["chains"][asset].values())
    alias = CONFIG["alias"].get(asset, {})
    parts: list[pd.DataFrame] = []
    archives = [folder / f"{asset}.zip", folder / "alias_fragments.zip"]
    for path in [*archives, *sorted(folder.glob("quotes_update_*.zip"))]:
        if not path.exists():
            continue
        archive = zipfile.ZipFile(path)
        for name in archive.namelist():
            hit = re.fullmatch(r"group1/([^/]+)/([^/]+)/(part\w*|\d{4}-\d\d)\.parquet", name)
            if not hit or hit[1] not in (asset, "alias_fragments"):
                continue
            secid = alias.get(hit[2], hit[2])
            if secid in needed:
                bars = pd.read_parquet(io.BytesIO(archive.read(name)))
                parts.append(bars.assign(secid=secid))
    x = pd.concat(parts, ignore_index=True)
    if missing := needed - set(x.secid):
        print(f"{asset}: нет контрактов {sorted(missing)}, вместо них взят следующий", flush=True)
    for column in ("begin", "end"):
        x[column] = pd.to_datetime(x[column]).dt.tz_localize("Europe/Moscow")
    # Части архива идут не по порядку, а открытие и закрытие бара зависят от порядка минут.
    x = x.drop_duplicates(["secid", "begin"]).sort_values(["secid", "begin"])
    bad = x.high.lt(x[["open", "close", "low"]].max(axis=1))
    bad |= x.low.gt(x[["open", "close", "high"]].min(axis=1))
    broken = x.loc[bad & x.begin.dt.strftime("%Y-%m-%d").isin(CONFIG["excluded_days"])]
    return x[~x.begin.dt.date.isin(set(broken.begin.dt.date))]


def link(raw: pd.DataFrame, asset: str, frame: str) -> pd.DataFrame:
    """Бары одного таймфрейма и склейка отношением цен. Цены сделок остаются фактическими."""
    x = raw.assign(begin=raw.begin.dt.floor(frame))
    x = x.groupby(["secid", "begin"], as_index=False).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    by_contract = {secid: g.set_index("begin") for secid, g in x.groupby("secid")}
    chain = []
    start = None
    for day, secid in sorted(CONFIG["chains"][asset].items()):
        start = start or pd.Timestamp(day).date()
        if secid in by_contract:
            chain.append((start, secid))
            start = None
    cuts = []
    for (_, old), (day, new) in itertools.pairwise(chain):
        both = by_contract[old].index.intersection(by_contract[new].index)
        cuts.append(both[both.date >= day][0])
    first = pd.Timestamp(chain[0][0], tz="Europe/Moscow")
    last = pd.Timestamp(CONFIG["end"], tz="Europe/Moscow") + pd.Timedelta(days=1)
    edges = [first, *cuts, last]
    out = []
    for i, (_, secid) in enumerate(chain):
        g = by_contract[secid]
        g = g[(g.index >= edges[i]) & (g.index < edges[i + 1])].copy()
        g["roll"] = False
        g["old_open"] = g.open
        if i:
            g.loc[g.index[0], "roll"] = True
            g.loc[g.index[0], "old_open"] = by_contract[chain[i - 1][1]].open[g.index[0]]
        out.append(g)
    b = pd.concat(out)
    factor = (b.old_open / b.open).where(b.roll, 1.0).cumprod()
    for column in ("open", "high", "low", "close"):
        b["s_" + column] = b[column] * factor
    return b


class Asset:
    def __init__(self, b: pd.DataFrame, step: float):
        self.b = b
        self.o, self.h, self.l, self.c = (
            b["s_" + name].to_numpy(float) for name in ("open", "high", "low", "close")
        )
        self.atr = talib.ATR(self.h, self.l, self.c, 14)
        self.day = b.index.date
        self.year = b.index.year.to_numpy()
        self.roll = b.roll.to_numpy(bool)
        opens = b.open.to_numpy(float)
        old = b.old_open.to_numpy(float)
        following = np.append(opens[1:], b.close.iloc[-1])
        rolls_next = np.append(self.roll[1:], False)
        following = np.where(rolls_next, np.append(old[1:], np.nan), following)
        self.move = (following - opens) / step
        self.percent = step / opens * 100
        moves = pd.Series(self.move).groupby(self.day).sum()
        self.vol = moves.rolling(60, min_periods=20).std().shift().bfill()
        self.code = pd.factorize(self.day)[0]
        self.scale = self.vol.to_numpy()

    def signal(self, cfg: tuple) -> np.ndarray:
        rule, s, m, k, x = cfg
        h, low, c = self.h, self.l, self.c
        if rule == "sma":
            return np.nan_to_num(np.sign(c - talib.SMA(c, int(k))))
        if rule == "heikin":
            hh, hl = heikin(self.o, h, low, c)
            return _psar(hh, hl, s, s, m)[2]
        sar = _psar(h, low, s, s, m)
        side, ahead = sar[2], sar[1]
        flip = np.append(0.0, np.where(side[1:] != side[:-1], side[1:], 0.0))
        flip[1] = 0
        if rule == "flip":
            return side
        if rule == "counter_long":
            return np.maximum(-side, 0)
        if rule == "daily":
            last = pd.Series(c).groupby(self.day).last()
            known = np.append(np.nan, np.sign(last - last.rolling(int(k)).mean()).to_numpy())
            return gate(side, side == known[self.code])
        if rule == "flip_sma":
            return gate(side, np.sign(c - talib.SMA(c, int(k))) == side)
        if rule == "flip_atr":
            return trail(flip, h, low, self.atr, x)
        if rule == "atr":
            with_trend = (c - talib.SMA(c, int(k))) * flip > 0
            return trail(np.where(with_trend, flip, 0.0), h, low, self.atr, x)
        if rule == "combo":
            cross = np.sign(talib.EMA(c, 20) - talib.EMA(c, 50)) == side
            return gate(side, (talib.ADX(h, low, c, 14) > k) & cross)
        if rule == "dmi18":
            adx = talib.ADX(h, low, c, 18)
            way = np.sign(talib.PLUS_DI(h, low, c, 18) - talib.MINUS_DI(h, low, c, 18))
            return gate(side, (way == side) & (adx > np.append(np.nan, adx[:-1])))
        if rule == "alligator":
            middle = pd.Series((h + low) / 2)
            jaw, teeth, lips = (
                middle.ewm(alpha=1 / n, adjust=False, min_periods=n).mean().shift(q).to_numpy()
                for n, q in ((13, 8), (8, 5), (5, 3))
            )
            average = talib.SMA(c, 200)
            up = (lips > teeth) & (teeth > jaw) & (low > jaw) & (low > average)
            down = (lips < teeth) & (teeth < jaw) & (h < jaw) & (h < average)
            entry = np.where((flip > 0) & up, 1.0, np.where((flip < 0) & down, -1.0, 0.0))
            return bracket(entry, h, low, c, ahead, k)
        if rule == "macd":
            fast, slow, _ = talib.MACD(c, 12, 26, 9)
            both = np.where(np.nan_to_num(np.sign(fast - slow)) == side, side, 0.0)
            new = np.append(0.0, np.where(both[1:] != both[:-1], both[1:], 0.0))
            entry = np.where((c - talib.EMA(c, 200)) * new > 0, new, 0.0)
            return bracket(entry, h, low, c, ahead, k)
        raise ValueError(rule)

    def run(self, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Прибыль бара в шагах, число сторон сделки и позиция. Последние два бара вне рынка."""
        s = signal.copy()
        s[-2:] = 0
        position = np.append(0.0, s[:-1])
        before = np.append(0.0, position[:-1])
        both = np.abs(position) + np.abs(before)
        legs = np.where(self.roll, both, np.abs(position - before))
        return position * self.move, legs, position

    def daily(self, values: np.ndarray) -> np.ndarray:
        return np.bincount(self.code, values) / self.scale


def trades(a: Asset, signal: np.ndarray) -> list[tuple[int, float, float, int]]:
    """Год входа, результат в дневных колебаниях, направление и длительность каждой сделки."""
    gross, legs, position = a.run(signal)
    change = position != np.append(0.0, position[:-1])
    number = np.cumsum(change)
    # Плата за выход попадает в бар после сделки, поэтому берём по одной стороне на вход и выход.
    net = gross / a.scale[a.code]
    out = []
    for i in np.unique(number[position != 0]):
        at = np.flatnonzero(number == i)
        sides = 2 + 2 * int(a.roll[at[1:]].sum())
        cost = sides / a.scale[a.code[at[0]]]
        out.append((int(a.year[at[0]]), float(net[at].sum() - cost), position[at[0]], len(at)))
    return out


def study(job: tuple[str, str]) -> dict[str, Any]:
    folder, asset = job
    raw = minutes(Path(folder), asset)
    out: dict[str, Any] = {"asset": asset, "runs": {}, "trades": {}, "totals": {}}
    for name, frame in FRAMES.items():
        a = Asset(link(raw, asset, frame), STEP[asset])
        days = pd.Index(sorted(set(a.day)))
        wanted = [*COMMON, *EXTRA.get(name, []), *[c for f, c in PUBLISHED if f == name]]
        for cfg in dict.fromkeys(wanted):
            signal = a.signal(cfg)
            gross, legs, position = a.run(signal)
            table = pd.DataFrame({"gross": a.daily(gross), "legs": a.daily(legs)}, index=days)
            out["runs"][name, cfg] = table
            late = a.year >= 2024
            net = gross - legs
            out["totals"][name, cfg] = {
                "early": float(net[~late].sum()),
                "late": float(net[late].sum()),
                "early_pct": float((net * a.percent)[~late].sum()),
                "late_pct": float((net * a.percent)[late].sum()),
                "long": float(net[(position > 0)].sum()),
                "short": float(net[(position < 0)].sum()),
                "sides_early": float(legs[~late].sum()),
                "sides_late": float(legs[late].sum()),
                "busy": float((position != 0).mean()),
            }
            if name == "H4" and cfg in (RULE, COMMON[0]):
                out["trades"][cfg] = trades(a, signal)
        if name != "H4":
            continue
        frame_bars = pd.DataFrame({"high": a.h, "low": a.l, "close": a.c})
        assert np.array_equal(target_position(frame_bars).to_numpy(), a.signal(RULE)), asset
        out["bars"] = a.b
        block = np.zeros((len(days), len(GRID)), np.float32)
        for j, (s, m, k, x) in enumerate(GRID):
            gross, legs, _ = a.run(a.signal(("atr", s, m, k, x)))
            block[:, j] = a.daily(gross - legs)
        out["grid"] = pd.DataFrame(block, index=days)
    print(asset, "готово", flush=True)
    return out


def pool(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Среднее по инструментам, торговавшимся в этот день."""
    index = sorted(set().union(*(t.index for t in tables)))
    total = sum(t.reindex(index).fillna(0) for t in tables)
    count = sum(pd.Series(1, t.index).reindex(index).fillna(0) for t in tables)
    return total.div(count, axis=0)  # type: ignore[union-attr]


def sharpe(x: pd.Series) -> float:
    return float(np.sqrt(252) * x.mean() / x.std())


def flat_mirror(b: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Рынок без памяти: у каждой свечи случайный знак, размах прежний."""
    prices = np.log(b[["s_open", "s_high", "s_low", "s_close"]].to_numpy(float))
    previous = np.append(prices[0, 0], prices[:-1, 3])
    relative = prices - previous[:, None]
    sign = rng.choice([-1.0, 1.0], len(b))
    up = sign > 0
    path = np.append(0.0, np.cumsum(sign * relative[:, 3])[:-1]) + prices[0, 0]
    out = b.copy()
    out["s_open"] = np.exp(path + sign * relative[:, 0])
    out["s_close"] = np.exp(path + sign * relative[:, 3])
    out["s_high"] = np.exp(path + np.where(up, relative[:, 1], -relative[:, 2]))
    out["s_low"] = np.exp(path + np.where(up, relative[:, 2], -relative[:, 1]))
    return out


def relative_grid(b: pd.DataFrame, cost: np.ndarray) -> np.ndarray:
    """Перебор на одном ряду, прибыль и издержки в долях цены."""
    plain = b.assign(open=b.s_open, close=b.s_close, old_open=b.s_open)
    a = Asset(plain, 1.0)
    a.move = a.move / b.s_open.to_numpy(float)
    moves = pd.Series(a.move).groupby(a.day).sum()
    a.scale = moves.rolling(60, min_periods=20).std().shift().bfill().to_numpy()
    out = np.zeros((a.code.max() + 1, len(GRID)), np.float32)
    for j, (s, m, k, x) in enumerate(GRID):
        gross, legs, _ = a.run(a.signal(("atr", s, m, k, x)))
        out[:, j] = a.daily(gross - legs * cost)
    return out


def mirror(job: tuple[dict[str, pd.DataFrame], int]) -> tuple[float, float]:
    """Лучший и медианный Шарп перебора. seed 0 — настоящий рынок."""
    bars, seed = job
    rng = np.random.default_rng(seed)
    tables = []
    for asset, b in bars.items():
        cost = STEP[asset] / b.open.to_numpy(float)
        world = b if seed == 0 else flat_mirror(b, rng)
        index = pd.Index(sorted(set(b.index.date)))
        tables.append(pd.DataFrame(relative_grid(world, cost), index=index))
    x = pool(tables).to_numpy(float)
    score = np.sqrt(252) * x.mean(0) / x.std(0)
    return float(score.max()), float(np.median(score))


def random_entries(bars: dict[str, pd.DataFrame], seed: int, count: int) -> list[float]:
    """Те же фильтр и стоп, но моменты разворотов SAR сдвинуты во времени."""
    rng = np.random.default_rng(seed)
    assets = [Asset(b, STEP[name]) for name, b in bars.items()]
    prepared = []
    for a in assets:
        side = _psar(a.h, a.l, RULE[1], RULE[1], RULE[2])[2]
        changed = np.append(0.0, (np.diff(side) != 0).astype(float))
        prepared.append((a, changed, a.signal(("sma", 0, 0, 200, 0))))
    out = []
    for _ in range(count):
        tables = []
        for a, changed, way in prepared:
            moved = np.roll(changed, int(rng.integers(100, len(a.c) - 100))) * way
            gross, legs, _ = a.run(trail(moved, a.h, a.l, a.atr, RULE[4]))
            days = pd.Index(sorted(set(a.day)))
            tables.append(pd.DataFrame({"x": a.daily(gross - legs)}, index=days))
        out.append(sharpe(pool(tables).x))
    return out


def main() -> None:
    folder = sys.argv[1] if len(sys.argv) > 1 else "data/releases/quotes-2026-12-15"
    target = Path(sys.argv[2] if len(sys.argv) > 2 else "data/psar_study")
    if not (Path(folder) / "alias_fragments.zip").exists():
        address = "https://github.com/BazanovGo/AlfaNadzor/releases/download/quotes-2026-12-15"
        raise SystemExit(f"Скачайте в {folder} ещё один архив: {address}/alias_fragments.zip")
    target.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as workers:
        order = ["BR", "Si", "NG", "GOLD", "MXI", "UCNY", "TTF", "COFFEE"]
        done = {r["asset"]: r for r in workers.map(study, [(folder, a) for a in order])}
        cut = pd.Timestamp("2024-01-01", tz="Europe/Moscow")
        train = {a: done[a]["bars"][done[a]["bars"].index < cut] for a in CORE}
        real, *worlds = workers.map(mirror, [(train, seed) for seed in range(41)])
        jobs = [workers.submit(random_entries, train, seed, 100) for seed in range(4)]
        luck = [x for job in jobs for x in job.result()]
    pd.to_pickle({"done": done, "mirror": (real, worlds), "luck": luck}, target / "study.pkl")
    print("mirror", real, np.max(worlds, axis=0), "luck", np.quantile(luck, [0.5, 0.95]))


if __name__ == "__main__":
    main()
