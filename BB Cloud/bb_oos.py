"""Однократная проверка замороженного правила на 2024–2026.

python "BB Cloud/bb_oos.py" --rehearsal — репетиция на 2021–2023, новые данные не читаются.
python "BB Cloud/bb_oos.py" — сама проверка. Настройки — configs/bb_oos.yaml.
"""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any

import bb_data as D
import bb_grid as G
import bb_trade as T
import numpy as np
import pandas as pd
import yaml
from bb_answers import breakout

CONFIG = D.HERE.parent / "configs/bb_oos.yaml"
ZONE = "Europe/Moscow"


def weekdays(x: pd.Series) -> pd.Series:
    """Торги выходного дня относятся к ближайшему буднему: в году остаётся около 252 дней."""
    shift = np.array([0, 0, 0, 0, 0, 2, 1])[x.index.dayofweek]
    out: pd.Series = x.groupby(x.index + pd.to_timedelta(shift, unit="D")).sum()
    return out


def joint(parts: list[pd.Series], scales: list[float]) -> pd.Series:
    """Таймфреймы поровну, размер — по колебанию до начала проверки."""
    d = pd.concat([p / s for p, s in zip(parts, scales, strict=True)], axis=1).fillna(0)
    out: pd.Series = d.mean(axis=1)
    return out


class Exam:
    """Правило на одном таймфрейме: сигналы считаются на всей истории, сделки — с даты старта."""

    def __init__(self, frame: str, data: dict[str, pd.DataFrame], cfg: dict, start: pd.Timestamp):
        rule = cfg["rule"]
        self.desk = G.Desk(frame, data)
        self.hold, self.start, self.data = rule["hold"], start, data
        self.sig = {
            n: breakout(z, rule["multiplier"]) for n, z in self.desk.channel(rule["period"]).items()
        }
        self.new = {n: np.asarray(b.index >= start) for n, b in data.items()}

    def run(
        self, stop: float, cost: float = 1, late: bool = True, part: float = 0, side: int = 0
    ) -> tuple[pd.Series, dict[str, list]]:
        """Дневной ряд и сделки. part — сдвиг сигналов по кругу внутри своего периода."""
        sig = {}
        for n, s in self.sig.items():
            use = self.new[n] == late
            v = s[use] if side == 0 else np.where(s[use] == side, side, 0)
            sig[n] = np.zeros_like(s)
            sig[n][use] = np.roll(v, int(part * len(v)))
        x, trades = self.desk.run(sig, self.hold, stop, cost)
        x = pd.Series(x, index=self.desk.days)
        x = x[(x.index >= self.start.tz_localize(None)) == late]
        return weekdays(x), trades

    def journal(self, trades: dict[str, list], stop: float, late: bool = True) -> pd.DataFrame:
        rows = []
        for n, out in trades.items():
            b, a = self.data[n], self.desk.assets[n]
            step = T.STEP[n]
            opens, old = b.open.to_numpy(float), b.old_open.to_numpy(float)
            for t, net, length, hit in out:
                f = int(t) + 1
                side = int(self.sig[n][f - 1])
                if hit:
                    e = f + int(length) - 1
                    level = a.o[f] - side * stop * a.atr[f - 1]
                    gap = side * (a.o[e] - level) <= 0
                    price = opens[e] if gap else level * opens[e] / a.o[e]
                    out_of = b.secid.iloc[e]
                else:
                    e = f + int(length)
                    price = old[e] if a.roll[e] else opens[e]
                    out_of = b.secid.iloc[e - 1]
                rows.append(
                    {
                        "asset": n,
                        "вход": b.index[f],
                        "выход": b.index[e],
                        "сторона": "Long" if side > 0 else "Short",
                        "контракт входа": b.secid.iloc[f],
                        "контракт выхода": out_of,
                        "цена входа": opens[f],
                        "цена выхода": price,
                        "по стопу": "да" if hit else "нет",
                        "результат, шагов": net,
                        "результат, % цены": net * step / opens[f] * 100,
                        "результат, R": net / self.desk.risk[n][f - 1],
                    }
                )
        return pd.DataFrame(rows)


def describe(x: pd.Series, r: np.ndarray, boot: dict) -> dict[str, Any]:
    v = x.to_numpy()
    q = T.resample(v[:, None], boot["draws"], boot["block_days"])[:, 0]
    total = x.cumsum() / (v.std() * np.sqrt(T.YEAR)) * 10
    return {
        "сделок": len(r),
        "в плюсе, %": (r > 0).mean() * 100,
        "средняя, R": r.mean(),
        "PF": r[r > 0].sum() / -r[r <= 0].sum(),
        "Шарп": T.sharpe(v),
        "от": np.percentile(q, 2.5),
        "до": np.percentile(q, 97.5),
        "просадка при 10%, %": (np.maximum(total.cummax(), 0) - total).max(),
    }


def exam(data: dict[str, dict], cfg: dict, start: pd.Timestamp) -> dict[str, Any]:
    frames, stop, boot = cfg["frames"], cfg["rule"]["stop_atr"], cfg["bootstrap"]
    runs = {f: Exam(f, data[f], cfg, start) for f in frames}
    past = {f: e.run(stop, late=False) for f, e in runs.items()}
    scales = [past[f][0].std() for f in frames]
    rows, days, books = [], {}, {}
    cases: list[tuple[str, float, float, int]] = [("правило", stop, 1, 0)]
    cases += [("издержки вдвое", stop, c, 0) for c in cfg["costs_steps"][1:]]
    cases += [("без стопа", 0, 1, 0), ("только Long", stop, 1, 1), ("только Short", stop, 1, -1)]
    for late in (False, True):
        for label, level, cost, side in cases:
            series, tables = [], []
            for f, e in runs.items():
                x, trades = e.run(level, cost, late, side=side)
                d = e.desk.table(trades)
                series.append(x)
                tables.append(d.r.to_numpy())
                if label == "правило":
                    books[f, late] = e.journal(trades, stop, late)
            both = joint(series, scales)
            names = [cfg["primary"], *frames]
            results = [np.concatenate(tables), *tables]
            for name, x, r in zip(names, [both, *series], results, strict=True):
                rows.append({"новые": late, "ТФ": name, "вариант": label} | describe(x, r, boot))
                days[name, label, late] = x
    rng = np.random.default_rng(G.RNG)
    luck = []
    for part in rng.uniform(0.05, 0.95, cfg["random_shifts"]):
        s = [e.run(stop, part=part)[0] for e in runs.values()]
        luck.append([T.sharpe(v.to_numpy()) for v in (joint(s, scales), *s)])
    return {"table": pd.DataFrame(rows), "days": days, "books": books, "luck": np.array(luck)}


def load(cfg: dict, rehearsal: bool) -> tuple[dict[str, dict], pd.Timestamp]:
    old = {f: D.bars(f) for f in cfg["frames"]}
    if rehearsal:
        return old, pd.Timestamp("2021-01-01", tz=ZONE)
    end = pd.Timestamp(cfg["oos_to"], tz=ZONE) + pd.Timedelta(days=1)
    with ProcessPoolExecutor(4) as run:
        made = dict(
            zip(cfg["assets"], run.map(partial(D.make, end=end), cfg["assets"]), strict=True)
        )
    data = {f: {a: made[a][f] for a in cfg["assets"]} for f in cfg["frames"]}
    for f, a in itertools.product(cfg["frames"], cfg["assets"]):
        # Прошлое не должно измениться от того, что добавились новые бары.
        pd.testing.assert_frame_equal(data[f][a][data[f][a].index < D.CUT], old[f][a])
    return data, pd.Timestamp(cfg["oos_from"], tz=ZONE)


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--rehearsal", action="store_true")
    rehearsal = args.parse_args().rehearsal
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    data, start = load(cfg, rehearsal)
    result = exam(data, cfg, start)
    pd.to_pickle(result, D.OUT / ("rehearsal.pkl" if rehearsal else "oos.pkl"))
    if not rehearsal:
        pd.to_pickle(data, D.OUT / "bars_oos.pkl")
    print(result["table"].round(3).to_string())
    real = result["table"].query("новые and вариант == 'правило'")["Шарп"].to_numpy()
    print("случайный вход, p:", (1 + (result["luck"] >= real).sum(0)) / (len(result["luck"]) + 1))


if __name__ == "__main__":
    main()
