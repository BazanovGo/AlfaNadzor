"""Первый бэктест торговых систем на границах канала. Только 2015–2023.

python "BB Cloud/bb_trade.py" — пишет data/bb_cloud/trade.pkl.

Сигнал — на закрытии бара, вход — на следующем открытии, выход — на открытии через h баров.
Стопов нет. Пока сделка открыта, новые сигналы пропускаются. Издержки — шаг цены на сторону,
переход между контрактами стоит ещё два шага. Комиссии нет.
"""

import itertools
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import bb_core as B
import numpy as np
import pandas as pd
from bb_answers import breakout, level_for
from bb_data import OUT, bars
from bb_events import ago, place
from bb_scan import volatility
from numba import njit
from psar_research import STEP, Asset
from scipy import stats

FRAMES = ["H1", "H4"]
SIZES = [20, 100]
RULES = ["пробой", "3 бара", "импульс"]
HOLDS = [10, 50]
SIDES = {"обе": 0, "Long": 1, "Short": -1}
YEAR = 252
RNG = 29
VARIANTS = list(itertools.product(FRAMES, SIZES, RULES, HOLDS))


def third(z: np.ndarray, k: float = 2.0) -> np.ndarray:
    """Третье закрытие подряд за границей."""
    out = np.zeros(len(z), int)
    for side in (1, -1):
        run = pd.Series(side * z >= k).rolling(3).sum().to_numpy() == 3
        out += side * (run & ~np.append(False, run[:-1]))
    return out


def signals(frame: str, size: int) -> dict[str, dict[str, np.ndarray]]:
    """Сигналы всех правил. У импульса порог подобран только под то же число пробоев."""
    data = bars(frame)
    z, pure = [], []
    for b in data.values():
        x = b.s_close.to_numpy(float)
        mid, own = B.line("SMA", x, None, size)
        z.append(B.score(x, mid, B.width("A", x, mid, own, size)))
        log = np.log(x)
        far = np.append(np.full(size, np.nan), log[size:] - log[:-size])
        pure.append(far / (volatility(log) * np.sqrt(size)))
    k = level_for(pure, int(sum(np.abs(breakout(v, 2)).sum() for v in z)))
    return {
        "пробой": {a: breakout(v, 2) for a, v in zip(data, z, strict=True)},
        "3 бара": {a: third(v) for a, v in zip(data, z, strict=True)},
        "импульс": {a: breakout(v, k) for a, v in zip(data, pure, strict=True)},
    }


@njit(cache=True)
def entries(signal, hold):  # type: ignore[no-untyped-def]
    """Бары сигналов, по которым сделка открыта: одна позиция за раз."""
    out, free = [], 0
    for t in range(len(signal) - hold - 2):
        if t >= free and signal[t] != 0:
            out.append(t)
            free = t + hold
    return np.array(out, dtype=np.int64)


def fills(
    a: Asset, at: np.ndarray, side: np.ndarray, hold: int, cost: float = 1
) -> tuple[np.ndarray, ...]:
    """Результат сделок в шагах, издержки и доход каждого бара в дневных колебаниях."""
    first, last = at + 1, at + 1 + hold
    total = np.append(0.0, np.cumsum(a.move))
    rolls = np.append(0, np.cumsum(a.roll))
    # Переход в день выхода отдельно не оплачивается: позиция закрывается в старом контракте.
    paid = cost * (2 + 2 * (rolls[last] - rolls[first + 1]))
    gross = side * (total[last] - total[first])
    held = np.zeros(len(a.move) + 1)
    np.add.at(held, first, side)
    np.add.at(held, last, -side)
    pnl = np.cumsum(held)[:-1] * a.move
    np.subtract.at(pnl, first, paid / 2)
    np.subtract.at(pnl, last - 1, paid / 2)
    return gross, paid, np.bincount(a.code, pnl) / a.scale


def series(assets: dict[str, Asset], daily: dict[str, np.ndarray]) -> pd.Series:
    """Портфель: у всех инструментов одинаковое дневное колебание, день без баров — ноль."""
    parts = {}
    for name, v in daily.items():
        a = assets[name]
        parts[name] = pd.Series(v, index=pd.to_datetime(pd.unique(a.day)))
    d = pd.DataFrame(parts)
    out: pd.Series = d.sum(axis=1) / d.notna().sum(axis=1)
    return out


def sharpe(x: np.ndarray) -> float:
    s = x.std()
    return float(x.mean() / s * np.sqrt(YEAR)) if s > 0 else 0.0


def journal(frame: str, size: int, rule: str, hold: int) -> pd.DataFrame:
    """Все сделки правила с ценами контрактов."""
    data, sig = bars(frame), signals(frame, size)[rule]
    rows = []
    for name, b in data.items():
        a, step = Asset(b, STEP[name]), STEP[name]
        s = sig[name]
        at = entries(s, hold)
        side = s[at]
        gross, paid, _ = fills(a, at, side, hold)
        opens, old = b.open.to_numpy(float), b.old_open.to_numpy(float)
        factor = b.s_open.to_numpy(float) / opens
        for i, t in enumerate(at):
            f, e = t + 1, t + 1 + hold
            risk = 3 * a.atr[t] / factor[f] / step
            up = side[i] * (a.h[f:e] - a.o[f]) / factor[f] / step
            down = side[i] * (a.l[f:e] - a.o[f]) / factor[f] / step
            net = gross[i] - paid[i]
            rows.append(
                {
                    "asset": name,
                    "signal": t,
                    "entry": b.index[f],
                    "exit": b.index[e],
                    "side": int(side[i]),
                    "contract": b.secid.iloc[f],
                    "contract_out": b.secid.iloc[e - 1],
                    "price_in": opens[f],
                    "price_out": old[e] if a.roll[e] else opens[e],
                    "rolls": int(a.roll[f + 1 : e].sum()),
                    "gross": gross[i],
                    "cost": paid[i],
                    "net": net,
                    "pct": net * step / opens[f] * 100,
                    "r": net / risk,
                    "mfe": max(up.max(), down.max(), 0) / risk,
                    "mae": max(-min(up.min(), down.min()), 0) / risk,
                }
            )
    d = pd.DataFrame(rows)
    d["year"] = d.entry.dt.year
    return d


def simulate(
    assets: dict[str, Asset], sig: dict[str, np.ndarray], hold: int, only: int = 0, cost: float = 1
) -> Any:
    """Дневной ряд портфеля и сделки в R."""
    daily, r, who, when = {}, [], [], []
    for name, a in assets.items():
        s = sig[name] if only == 0 else np.where(sig[name] == only, only, 0)
        at = entries(s, hold)
        gross, paid, daily[name] = fills(a, at, s[at], hold, cost)
        risk = 3 * a.atr[at] / (a.o[at + 1] / a.b.open.to_numpy(float)[at + 1]) / STEP[name]
        r.append((gross - paid) / risk)
        who += [name] * len(at)
        when.append(a.year[at + 1])
    return (
        series(assets, daily),
        pd.DataFrame({"r": np.concatenate(r), "asset": who, "year": np.concatenate(when)}),
        daily,
    )


FEATURES = [
    "сила выхода, отклонений",
    "ширина канала: место за 250 баров",
    "ширина за 5 баров: рост, раз",
    "волатильность: место за 2 000 баров",
    "ход за 200 баров в сторону сделки, σ",
    "ход за 5 баров в сторону сделки, σ",
    "наклон средней в сторону сделки, σ",
    "баров с прошлого пробоя в ту же сторону",
    "объём к обычному, раз",
    "час входа",
    "день недели",
    "прошлая сделка, R",
    "убытков подряд перед входом",
]


def known(frame: str, size: int, d: pd.DataFrame) -> pd.DataFrame:
    """Что было известно на закрытии сигнального бара."""
    d = d.copy()
    for name, b in bars(frame).items():
        use = d.index[d.asset == name]
        t, side = d.loc[use, "signal"].to_numpy(), d.loc[use, "side"].to_numpy()
        x = b.s_close.to_numpy(float)
        log = np.log(x)
        mid, own = B.line("SMA", x, None, size)
        sd = B.width("A", x, mid, own, size)
        z, sigma, band = B.score(x, mid, sd), volatility(log), sd / x
        volume = b.volume / b.volume.rolling(250).median()
        # Сколько баров назад цена впервые вышла за ту же границу в прошлый раз.
        hit = breakout(z, 2)
        gone = np.full(len(t), np.nan)
        for i, (bar, way) in enumerate(zip(t, side, strict=True)):
            before = np.flatnonzero(hit[max(bar - 500, 0) : bar] == way)
            gone[i] = min(bar, 500) - before[-1] if len(before) else 500
        columns = {
            "сила выхода, отклонений": np.abs(z[t]),
            "ширина канала: место за 250 баров": place(band)[t],
            "ширина за 5 баров: рост, раз": (band / ago(band, 5))[t],
            "волатильность: место за 2 000 баров": place(sigma, 2000)[t],
            "ход за 200 баров в сторону сделки, σ": side
            * ((log - ago(log, 200)) / (sigma * np.sqrt(200)))[t],
            "ход за 5 баров в сторону сделки, σ": side
            * ((log - ago(log, 5)) / (sigma * np.sqrt(5)))[t],
            "наклон средней в сторону сделки, σ": side * ((mid - ago(mid, 5)) / (x * sigma))[t],
            "баров с прошлого пробоя в ту же сторону": gone,
            "объём к обычному, раз": volume.to_numpy()[t],
        }
        for key, v in columns.items():
            d.loc[use, key] = v
        r = d.loc[use, "r"]
        lost = (r <= 0).astype(int)
        # Итог прошлой сделки известен: она закрылась не позже нового входа.
        d.loc[use, "прошлая сделка, R"] = r.shift()
        d.loc[use, "убытков подряд перед входом"] = (
            lost.groupby((lost == 0).cumsum()).cumsum().shift()
        )
    d["час входа"] = d.entry.dt.hour.astype(float)
    d["день недели"] = d.entry.dt.weekday.astype(float)
    return d


def patterns(d: pd.DataFrame) -> pd.DataFrame:
    """Средний результат в нижней, средней и верхней трети каждого признака."""
    month = d.entry.dt.year * 12 + d.entry.dt.month
    rows = []
    for key in FEATURES:
        v = d[key]
        ok = v.notna()
        group = pd.qcut(v[ok].rank(method="first"), 3, labels=False)
        r, m = d.r[ok], month[ok]
        mean = r.groupby(group).mean()
        low, high = group == 0, group == 2
        parts = (r - mean[2]).where(high, 0) / high.sum() - (r - mean[0]).where(low, 0) / low.sum()
        error = np.sqrt((parts.groupby(m).sum() ** 2).sum())
        t = (mean[2] - mean[0]) / error
        early = d.year[ok] < 2020
        halves = [r[high & u].mean() - r[low & u].mean() for u in (early, ~early)]
        edge = v[ok].groupby(group)
        rows.append(
            (key, edge.max()[0], edge.min()[2], *mean, mean[2] - mean[0], *halves, t)
            + (2 * stats.t.sf(abs(t), m.nunique() - 1),)
        )
    cols = "признак,низ до,верх от,низ,середина,верх,разница,2015–2019,2020–2023,t,p"
    return pd.DataFrame(rows, columns=cols.split(","))


def loaded(frame: str) -> tuple[dict[str, Asset], dict[tuple, dict[str, np.ndarray]]]:
    assets = {n: Asset(b, STEP[n]) for n, b in bars(frame).items()}
    sig = {(size, rule): v for size in SIZES for rule, v in signals(frame, size).items()}
    return assets, sig


def shifted(job: tuple[str, int, int]) -> np.ndarray:
    """Контроль: те же сигналы, сдвинутые по времени. Стороны, число и длина сделок сохранены."""
    frame, seed, count = job
    assets, sig = loaded(frame)
    rng = np.random.default_rng((RNG, seed))
    keys = list(itertools.product(SIZES, RULES, HOLDS, SIDES.values()))
    out = np.empty((count, len(keys)))
    for i in range(count):
        # Доля сдвига общая для инструментов и правил, поэтому связь между ними остаётся.
        part = rng.uniform(0.05, 0.95)
        moved = {
            k: {n: np.roll(s, int(part * len(s))) for n, s in v.items()} for k, v in sig.items()
        }
        for j, (size, rule, hold, side) in enumerate(keys):
            out[i, j] = sharpe(simulate(assets, moved[size, rule], hold, side)[0].to_numpy())
    return out


def resample(x: np.ndarray, draws: int = 4000, block: int = 60) -> np.ndarray:
    """Наборы дней кусками по 60, одинаковые для всех правил."""
    n = len(x)
    start = np.random.default_rng(RNG).integers(0, n, (draws, n // block + 1))
    out = np.empty((draws, x.shape[1]))
    for i in range(draws):
        y = x[((start[i][:, None] + np.arange(block)) % n).ravel()[:n]]
        out[i] = y.mean(0) / y.std(0) * np.sqrt(YEAR)
    return out


def main() -> None:
    rows, days = [], {}
    for frame in FRAMES:
        assets, sig = loaded(frame)
        for size, rule, hold in itertools.product(SIZES, RULES, HOLDS):
            for label, only in SIDES.items():
                p, d, by = simulate(assets, sig[size, rule], hold, only)
                if only == 0:
                    days[frame, size, rule, hold] = p
                early = p.index.year < 2020
                r = d.r
                losing = r.groupby(d.asset).apply(
                    lambda x: max((sum(1 for _ in g) for k, g in itertools.groupby(x <= 0) if k))
                )
                total = p.cumsum()
                rows.append(
                    {
                        "ТФ": frame,
                        "канал": size,
                        "вход": rule,
                        "выход": hold,
                        "сторона": label,
                        "сделок": len(d),
                        "в плюсе, %": (r > 0).mean() * 100,
                        "средняя, R": r.mean(),
                        "PF": r[r > 0].sum() / -r[r <= 0].sum(),
                        "Шарп": sharpe(p.to_numpy()),
                        "2015–2019": sharpe(p[early].to_numpy()),
                        "2020–2023": sharpe(p[~early].to_numpy()),
                        "Шарп, издержки вдвое": sharpe(
                            simulate(assets, sig[size, rule], hold, only, 2)[0].to_numpy()
                        ),
                        "просадка, дневных σ": (np.maximum(total.cummax(), 0) - total).max(),
                        "убытков подряд": losing.max(),
                        **{n: sharpe(v) for n, v in by.items()},
                    }
                )
    table = pd.DataFrame(rows)
    jobs = [(f, s, 50) for f in FRAMES for s in range(10)]
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(shifted, jobs))
    luck = np.hstack([np.vstack(done[:10]), np.vstack(done[10:])])
    real = table["Шарп"].to_numpy()
    table["случайный вход"] = luck.mean(0)
    table["p входа"] = (1 + (luck >= real).sum(0)) / (len(luck) + 1)
    d = pd.DataFrame(days).fillna(0.0)
    boot = resample(d.to_numpy())
    found = []
    trades = {}
    # Сделки разбираем у правил канала с выходом через 10 баров: у них больше всего событий.
    for frame, size, rule in itertools.product(FRAMES, SIZES, RULES[:2]):
        j = known(frame, size, journal(frame, size, rule, 10))
        trades[frame, size, rule] = j
        found.append(patterns(j).assign(ТФ=frame, канал=size, вход=rule))
    p = pd.concat(found, ignore_index=True)
    p["p с поправкой"] = stats.false_discovery_control(p["p"], method="by")
    pd.to_pickle(
        {
            "table": table,
            "luck": luck,
            "days": d,
            "boot": boot,
            "patterns": p,
            "trades": trades,
        },
        OUT / "trade.pkl",
    )


if __name__ == "__main__":
    main()
