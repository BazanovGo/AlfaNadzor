"""Свойства центральных линий: веса, память, запаздывание, шум, выбросы, режимы. До 2024 года.

python "BB Cloud/bb_lines.py" — пишет data/bb_cloud/lines.pkl.
"""

from typing import Any

import bb_core as B
import numpy as np
import pandas as pd
from bb_data import OUT, bars
from bb_scan import volatility

SIZE = 6000
ADAPTIVE = ("VIDYA", "KAMA")
# Одинаковый формальный период 20; у KAMA — обычные 10/2/30, у VIDYA — CMO за 9 баров.
FORMAL = {
    "SMA": (20,),
    "EMA": (2 / 21,),
    "WMA": (20,),
    "PWMA": (20, 5),
    "VWMA": (20,),
    "VIDYA": (20, 9),
    "KAMA": (10, 2, 30),
    "ZLEMA": (20,),
    "TEMA": (20,),
}


def space() -> pd.DataFrame:
    """Полный декартов размер задания: сколько каналов описывает каждая линия."""
    n, k = 499, 50 * 50
    size = {
        "SMA": n,
        "EMA": 999,
        "WMA": n,
        "PWMA": n * 41,
        "VWMA": n,
        "VIDYA": n * 99,
        "KAMA": 99 * 19 * 180,
        "ZLEMA": n,
        "TEMA": n,
    }
    rows = []
    for name, v in size.items():
        # Четыре ширины со своим периодом 2–500 и одна без него, если веса неотрицательны.
        channels = v * (4 * n + (name not in B.SIGNED))
        rows.append((name, v, channels, channels * k))
    return pd.DataFrame(rows, columns=["линия", "линий", "каналов", "с множителями"])


def speed(kind: str, x: np.ndarray, *p: float) -> np.ndarray:
    return B.speeds(kind, x, *p)[0]


def alive(kind: str, b: pd.DataFrame, p: tuple, step: int = 37) -> pd.DataFrame:
    """Свойства весов средней, которая меняется со временем: по выборке баров настоящего рынка."""
    x, v = b.s_close.to_numpy(float), b.volume.to_numpy(float)
    rows = []
    for t in range(3000, len(x), step):
        if kind == "VWMA":
            w = v[t - p[0] + 1 : t + 1][::-1]
            w = w / w.sum()
        else:
            w = B.recovered(STORE[kind, p, id(b)], t, 3000)
            # Самое старое наблюдение несёт остаток веса.
            w[-1] += max(1 - w.sum(), 0)
        rows.append(B.describe(w))
    return pd.DataFrame(rows)


STORE: dict[Any, np.ndarray] = {}


def properties(kind: str, p: tuple, b: pd.DataFrame) -> pd.DataFrame:
    if kind in ADAPTIVE:
        STORE[kind, p, id(b)] = speed(kind, b.s_close.to_numpy(float), *p)
    if kind in (*ADAPTIVE, "VWMA"):
        return alive(kind, b, p)
    return pd.DataFrame([B.describe(B.weights(kind, SIZE, *p))])


# --- Уравнивание средних


def noise_of(kind: str, p: tuple, frame: dict[str, pd.DataFrame]) -> float:
    """Доля шума цены, проходящая в линию. На рынке: волнистость линии к волнистости цены."""
    out = []
    for b in frame.values():
        x = np.log(b.s_close.to_numpy(float))
        mid = B.line(kind, x, b.volume.to_numpy(float), *p)[0]
        out.append(np.nanstd(np.diff(mid)) / np.std(np.diff(x)))
    return float(np.mean(out))


FREE = {
    "SMA": lambda q: (max(int(round(q)), 2),),
    "EMA": lambda q: (2 / (q + 1),),
    "WMA": lambda q: (max(int(round(q)), 2),),
    "PWMA": lambda q: (max(int(round(q)), 2), 5),
    "PWMA 500": lambda q: (500, q),
    "VWMA": lambda q: (max(int(round(q)), 2),),
    "VIDYA": lambda q: (q, 9),
    "KAMA": lambda q: (10, q, 15 * q),
    "ZLEMA": lambda q: (max(int(round(q)), 2),),
    "TEMA": lambda q: (max(int(round(q)), 2),),
}


def equal(target: float, frame: dict[str, pd.DataFrame]) -> dict[str, tuple]:
    """Параметры, при которых все линии одинаково гладкие на настоящем рынке."""
    found = {}
    for name, make in FREE.items():
        kind = name.split()[0]
        low, high = {"PWMA 500": (0.0, 400.0), "KAMA": (2.0, 30.0)}.get(name, (2.0, 900.0))
        rising = name == "PWMA 500"
        for _ in range(13):
            q = (low + high) / 2
            rough = noise_of(kind, make(q), frame)
            if (rough > target) != rising:
                low = q
            else:
                high = q
        found[name] = make((low + high) / 2)
    return found


def fit(kind: str, p: tuple, frame: dict[str, pd.DataFrame]) -> dict[str, float]:
    """Поведение линии на настоящем рынке. Расстояния — в σ бара."""
    rows: dict[str, list[float]] = {}
    for b in frame.values():
        x = np.log(b.s_close.to_numpy(float))
        sigma = volatility(x)
        mid = B.line(kind, x, b.volume.to_numpy(float), *p)[0]
        gap = (x - mid) / sigma
        ok = np.isfinite(gap)
        rough = np.nanstd(np.diff(mid)) / np.std(np.diff(x))
        turns = np.sign(np.diff(mid))
        rows.setdefault("волнистость к цене", []).append(rough)
        rows.setdefault("расстояние до цены, σ", []).append(float(np.sqrt(np.mean(gap[ok] ** 2))))
        rows.setdefault("разворотов на 100 баров", []).append(
            float(np.mean(turns[1:] * turns[:-1] < 0) * 100)
        )
        # Устойчивость к режиму: то же расстояние в спокойной и бурной трети истории.
        rank = pd.Series(sigma).rolling(2000, min_periods=500).rank(pct=True).to_numpy()
        way = np.abs(pd.Series(x).diff(50)) / (sigma * np.sqrt(50))
        for label, use in {
            "расстояние: спокойный рынок, σ": rank < 1 / 3,
            "расстояние: бурный рынок, σ": rank > 2 / 3,
            "расстояние: боковик, σ": (way < 0.4).to_numpy(),
            "расстояние: тренд, σ": (way > 1.5).to_numpy(),
        }.items():
            rows.setdefault(label, []).append(float(np.sqrt(np.mean(gap[ok & use] ** 2))))
    return {k: float(np.mean(v)) for k, v in rows.items()}


# --- Искусственные ряды с известным ответом


def synthetic(kind: str, p: tuple, seeds: int = 200) -> dict[str, float]:
    """Скачок, выброс и ровный тренд на фоне шума σ = 1. Объём одинаковый: VWMA здесь равна SMA."""
    size, at = 2400, 2000
    t = np.arange(size)
    step, late, spike, over, calm = [], [], [], [], []
    for seed in range(seeds):
        e = np.random.default_rng(seed).normal(0, 1, size)
        ones = np.ones(size)

        def go(y: np.ndarray, ones: np.ndarray = ones) -> np.ndarray:
            return B.line(kind, y + 1000, ones, *p)[0] - 1000

        flat = go(e)
        calm.append(np.nanstd(flat[1000:]))
        step.append(go(e + 20 * (t >= at))[at : at + 400])
        late.append(np.nanmean((0.5 * t - go(e + 0.5 * t))[1500:]) / 0.5)
        single = e.copy()
        single[at] += 20
        spike.append(np.nanmax(np.abs(go(single) - flat)[at:]) / 20)
        over.append(np.nanmax(step[-1]) / 20 - 1)
    curve = np.mean(step, axis=0) / 20

    def reach(v: float) -> float:
        hit = curve >= v
        return float(np.argmax(hit) + 1) if hit.any() else np.nan

    return {
        "остаток шума, σ": float(np.mean(calm)),
        "отставание в тренде, баров": float(np.mean(late)),
        "половина скачка, баров": reach(0.5),
        "90% скачка, баров": reach(0.9),
        "след выброса, %": float(np.mean(spike) * 100),
        "перелёт, %": float(max(curve.max() - 1, 0) * 100),
    }


def twins() -> pd.DataFrame:
    """PWMA длиной 500 и ближайшая к ней EMA с тем же средним возрастом весов."""
    rows = []
    for power in (0, 0.5, 1, 2, 3, 5, 8, 12, 16, 20):
        for n in (20, 100, 500):
            w = B.weights("PWMA", SIZE, n, power)
            d = B.describe(w)
            a = 1 / (d["средний возраст, баров"] + 1)
            e = B.weights("EMA", SIZE, a)
            rows.append(
                {
                    "период": n,
                    "степень": power,
                    **d,
                    "EMA с тем же возрастом": a,
                    "совпадение весов с EMA, %": float(np.minimum(w, e).sum() * 100),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    frame = bars("H1")
    one = frame["BR"]
    target = noise_of("SMA", (20,), frame)
    same = equal(target, frame)
    names = {k: k.split()[0] for k in FREE}
    result = {
        "space": space(),
        "formal": {k: properties(k, p, one) for k, p in FORMAL.items()},
        "formal_long": {
            k: properties(k, p, one)
            for k, p in {
                "SMA": (200,),
                "EMA": (2 / 201,),
                "WMA": (200,),
                "PWMA": (200, 5),
                "VWMA": (200,),
                "VIDYA": (200, 9),
                "KAMA": (10, 2, 200),
                "ZLEMA": (200,),
                "TEMA": (200,),
            }.items()
        },
        "equal": same,
        "equal_weights": {k: properties(names[k], p, one) for k, p in same.items()},
        "equal_fit": pd.DataFrame({k: fit(names[k], p, frame) for k, p in same.items()}).T,
        "equal_synth": pd.DataFrame({k: synthetic(names[k], p) for k, p in same.items()}).T,
        "formal_synth": pd.DataFrame({k: synthetic(k, p) for k, p in FORMAL.items()}).T,
        "twins": twins(),
    }
    pd.to_pickle(result, OUT / "lines.pkl")


if __name__ == "__main__":
    main()
