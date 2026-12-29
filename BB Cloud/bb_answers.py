"""Ответы на вопросы задания: линии при равной гладкости, веса, импульс, асимметрия. До 2024 года.

python "BB Cloud/bb_answers.py" ТАЙМФРЕЙМ — после bb_scan.py; пишет data/bb_cloud/answers_*.pkl.
python "BB Cloud/bb_answers.py" full — все пары «период средней × период отклонения» 2–500 на H4.
"""

import sys
from typing import Any

import bb_core as B
import numpy as np
import pandas as pd
from bb_data import OUT, bars
from bb_lines import equal, noise_of
from bb_scan import (
    HORIZONS,
    LEVELS,
    STATE,
    collect,
    configs,
    crossings,
    follow,
    forward,
    lines,
    prepare,
    volatility,
)
from psar_research import STEP
from scipy import stats

RNG = 23
MONTHS = 108


def month_of(b: pd.DataFrame) -> np.ndarray:
    m: np.ndarray = ((b.index.year - 2015) * 12 + b.index.month - 1).to_numpy()
    return m


def resampled(values: np.ndarray, draws: int = 4000, block: int = 3) -> np.ndarray:
    """Суммы по случайным наборам месяцев, кусками по три месяца."""
    start = np.random.default_rng(RNG).integers(0, MONTHS, (draws, MONTHS // block))
    at = (start[:, :, None] + np.arange(block)) % MONTHS
    out: np.ndarray = values[at.reshape(draws, -1)].sum(1)
    return out


def breakout(z: np.ndarray, k: float) -> np.ndarray:
    was = np.append(np.nan, z[:-1])
    side: np.ndarray = ((was < k) & (z >= k)).astype(int) - ((was > -k) & (z <= -k)).astype(int)
    return side


def level_for(z: list[np.ndarray], count: int) -> float:
    """Множитель, при котором событий столько же, сколько у эталона."""
    low, high = 0.05, 8.0
    for _ in range(30):
        k = (low + high) / 2
        if sum(np.abs(breakout(v, k)).sum() for v in z) > count:
            low = k
        else:
            high = k
    return (low + high) / 2


def duel(frame: str, horizon: int = 10) -> pd.DataFrame:
    """Все линии и ширины против SMA при равной гладкости и равном числе пробоев."""
    data = bars(frame)
    future = [forward(b, np.array([horizon]))[:, 0] for b in data.values()]
    months = [month_of(b) for b in data.values()]
    sigma = [volatility(np.log(b.s_close.to_numpy(float))) for b in data.values()]

    def monthly(z: list[np.ndarray], k: float) -> np.ndarray:
        total = np.zeros((MONTHS, 2))
        for v, f, m in zip(z, future, months, strict=True):
            s = breakout(v, k)
            use = (s != 0) & np.isfinite(f)
            np.add.at(total[:, 0], m[use], (s * f)[use])
            np.add.at(total[:, 1], m[use], 1)
        return total

    rows = []
    for size in (20, 100):
        same = equal(noise_of("SMA", (size,), data), data)
        same["SMA"] = (size,)

        def scores(name: str, way: str, size: int = size, same: dict = same) -> list[np.ndarray]:
            out = []
            for b in data.values():
                x = b.s_close.to_numpy(float)
                mid, own = B.line(name.split()[0], x, b.volume.to_numpy(float), *same[name])
                out.append(B.score(x, mid, B.width(way, x, mid, own, size)))
            return out

        base = scores("SMA", "A")
        count = int(sum(np.abs(breakout(v, 2)).sum() for v in base))
        plain = monthly(base, 2)
        sets = {
            (n, w): scores(n, w) for n in same for w in B.WIDTHS if not (w == "B" and n in B.SIGNED)
        }
        # Контроль без канала: чистый импульс, ход за n баров в обычных колебаниях.
        for n in (size // 2, size):
            pure = []
            for b, s in zip(data.values(), sigma, strict=True):
                x = np.log(b.s_close.to_numpy(float))
                pure.append(np.append(np.full(n, np.nan), x[n:] - x[:-n]) / (s * np.sqrt(n)))
            sets[f"импульс {n}", "—"] = pure
        for (name, way), z in sets.items():
            k = 2.0 if name == "SMA" and way in "AB" else level_for(z, count)
            got = monthly(z, k)
            one, two = resampled(got), resampled(plain)
            diff = one[:, 0] / one[:, 1] - two[:, 0] / two[:, 1]
            real = got[:, 0].sum() / got[:, 1].sum()
            gap = real - plain[:, 0].sum() / plain[:, 1].sum()
            rows.append(
                {
                    "набор": size,
                    "линия": name,
                    "ширина": way,
                    "множитель": k,
                    "событий": int(got[:, 1].sum()),
                    "ход, σ√h": real,
                    "t": got[:, 0].sum() / np.sqrt((got[:, 0] ** 2).sum()),
                    "разница с SMA": gap,
                    "от": np.percentile(diff, 2.5),
                    "до": np.percentile(diff, 97.5),
                    "p": 2 * stats.t.sf(abs(gap / diff.std()), MONTHS - 1),
                }
            )
    return pd.DataFrame(rows)


def halves(frame: str, horizon: int = 10, size: int = 20) -> pd.DataFrame:
    """Разница с SMA отдельно в 2015–2019 и 2020–2023 и по инструментам, ширина A."""
    data = bars(frame)
    same = equal(noise_of("SMA", (size,), data), data)
    same["SMA"] = (size,)
    parts: dict[str, Any] = {}
    count = 0
    for name in ("SMA", *(n for n in same if n != "SMA")):
        z = []
        for b in data.values():
            x = b.s_close.to_numpy(float)
            mid, own = B.line(name.split()[0], x, b.volume.to_numpy(float), *same[name])
            z.append(B.score(x, mid, B.width("A", x, mid, own, size)))
        k = 2.0 if name == "SMA" else level_for(z, count)
        count = count or int(sum(np.abs(breakout(v, 2)).sum() for v in z))
        rows = []
        for a, (v, b) in enumerate(zip(z, data.values(), strict=True)):
            s, f = breakout(v, k), forward(b, np.array([horizon]))[:, 0]
            use = (s != 0) & np.isfinite(f)
            rows.append(pd.DataFrame({"a": a, "m": month_of(b)[use], "x": (s * f)[use]}))
        parts[name] = pd.concat(rows)
    out = []
    names = list(data)
    base = parts["SMA"]
    for name, d in parts.items():
        cuts = {"2015–2019": d.m < 60, "2020–2023": d.m >= 60}
        same_cuts = {"2015–2019": base.m < 60, "2020–2023": base.m >= 60}
        for a, asset in enumerate(names):
            cuts[asset], same_cuts[asset] = d.a == a, base.a == a
        out.append(
            {"линия": name}
            | {c: d.x[u].mean() - base.x[same_cuts[c]].mean() for c, u in cuts.items()}
        )
    return pd.DataFrame(out)


def beyond_momentum(frame: str) -> pd.DataFrame:
    """Регрессия хода на положение в канале и на чистый импульс вместе. t — по месяцам."""
    data = bars(frame)
    out = []
    for h in (1, 10, 50):
        for size in (20, 100):
            parts = []
            for b in data.values():
                x = b.s_close.to_numpy(float)
                log = np.log(x)
                mid, own = B.line("SMA", x, None, size)
                z = B.score(x, mid, B.width("A", x, mid, own, size))
                s = volatility(log)
                # Импульс за половину окна: у SMA(n) средний возраст цены как раз (n − 1) / 2.
                n = size // 2
                r = np.append(np.full(n, np.nan), log[n:] - log[:-n]) / (s * np.sqrt(n))
                f = forward(b, np.array([h]))[:, 0]
                d = np.column_stack([np.clip(z, -4, 4), np.clip(r, -4, 4), f, month_of(b)])
                parts.append(d[np.isfinite(d).all(1)])
            d = np.concatenate(parts)
            q = d[:, :2] / d[:, :2].std(0)
            for label, use in (("вместе", [0, 1]), ("только канал", [0]), ("только импульс", [1])):
                v = q[:, use]
                inverse = np.linalg.inv(v.T @ v)
                beta = inverse @ v.T @ d[:, 2]
                rest = (d[:, 2] - v @ beta)[:, None] * v
                total = np.zeros((MONTHS, len(use)))
                np.add.at(total, d[:, 3].astype(int), rest)
                error = np.sqrt(np.diag(inverse @ (total.T @ total) @ inverse))
                for j, c in enumerate(use):
                    out.append(
                        (h, size, label, ("канал", "импульс")[c], beta[j], beta[j] / error[j])
                    )
    return pd.DataFrame(
        out, columns=["горизонт", "период", "модель", "признак", "ход на 1σ признака", "t"]
    )


def family(frame: str) -> pd.DataFrame:
    """Все линии поиска: гладкость, средний возраст и сила продолжения на каждой ширине."""
    r = np.load(OUT / f"scan_{frame}.npy").sum(1).astype(float)
    gap, t = follow(r)
    c = configs()
    c["номер"] = np.arange(len(c))
    data = bars(frame)
    rough = {x: noise_of(x[0], x[1:], data) for x in lines()}
    c["волнистость"] = [rough[x] for x in c.line]
    for j, h in enumerate(HORIZONS):
        c[f"ход {h}"] = np.nanmean(gap[:, 9:30, j], axis=1)
        c[f"t {h}"] = np.nanmean(t[:, 9:30, j], axis=1)
    return c


def asymmetry(frame: str) -> pd.DataFrame:
    """Множители верха и низа выбраны на 2015–2019, проверены на 2020–2023."""
    r = np.load(OUT / f"scan_{frame}.npy").astype(float)
    n = r[..., 0]
    with np.errstate(all="ignore"):
        mean = np.where(n >= 200, r[..., 1] / n, np.nan)
        t = np.where(n >= 200, r[..., 1] / np.sqrt(r[..., 2]), np.nan)
    # Знак: продолжение. Уровни не дальше 3,5, чтобы событий хватало в обеих половинах.
    sign = np.array([1.0, -1.0])[None, None, :, None, None]
    mean, t = (mean * sign)[..., :35, :], (t * sign)[..., :35, :]
    ok = np.isfinite(t).all((1, 2, 3, 4))
    mean, t = mean[ok], t[ok]
    rows = []
    who = np.arange(len(t))
    for j, h in enumerate(HORIZONS):
        up, down = t[:, 0, 0, :, j].argmax(1), t[:, 0, 1, :, j].argmax(1)
        both = (t[:, 0, 0, :, j] + t[:, 0, 1, :, j]).argmax(1)
        late = mean[:, 1, :, :, j]
        free = (late[who, 0, up] + late[who, 1, down]) / 2
        tied = (late[who, 0, both] + late[who, 1, both]) / 2
        fixed = (late[:, 0, 19] + late[:, 1, 19]) / 2
        early = mean[:, 0, :, :, j]
        rows.append(
            {
                "горизонт": h,
                "настроек": len(t),
                "на выборе: свои множители": np.mean(early[who, 0, up] + early[who, 1, down]) / 2,
                "на выборе: общий": np.mean(early[who, 0, both] + early[who, 1, both]) / 2,
                "проверка: свои множители": free.mean(),
                "проверка: общий": tied.mean(),
                "проверка: всегда 2": fixed.mean(),
                "связь разницы двух половин": np.corrcoef(
                    (up - down).astype(float),
                    (t[:, 1, 0, :, j].argmax(1) - t[:, 1, 1, :, j].argmax(1)).astype(float),
                )[0, 1],
            }
        )
    return pd.DataFrame(rows)


def chosen(frame: str) -> pd.DataFrame:
    """Лучшие каналы 2015–2019 против среднего канала на 2020–2023 годах."""
    r = np.load(OUT / f"scan_{frame}.npy").astype(float)
    early, late = follow(r[:, 0]), follow(r[:, 1])
    rows = []
    for j, h in enumerate(HORIZONS):
        t, was, now = (x[..., 9:30, j].ravel() for x in (early[1], early[0], late[0]))
        ok = np.isfinite(t) & np.isfinite(now)
        t, was, now = t[ok], was[ok], now[ok]
        order = np.argsort(-t)
        one, ten = order[: len(t) // 100], order[: len(t) // 10]
        rows.append(
            {
                "горизонт": h,
                "вариантов": len(t),
                "лучший 1% на выборе": was[one].mean(),
                "лучший 1% на проверке": now[one].mean(),
                "лучшие 10% на проверке": now[ten].mean(),
                "все на проверке": now.mean(),
                "лучшая настройка на проверке": now[order[0]],
                "её место на проверке, %": (now < now[order[0]]).mean() * 100,
                "связь двух половин": pd.Series(was).corr(pd.Series(now), method="spearman"),
            }
        )
    return pd.DataFrame(rows)


def position(frame: str, size: int = 20) -> pd.DataFrame:
    """Средний ход в зависимости от места цены в канале SMA: корзины по 0,5 отклонения."""
    parts = []
    for b in bars(frame).values():
        x = b.s_close.to_numpy(float)
        mid, own = B.line("SMA", x, None, size)
        z = B.score(x, mid, B.width("A", x, mid, own, size))
        parts.append(np.column_stack([z, month_of(b), forward(b, np.array([1, 10, 50]))]))
    d = np.concatenate(parts)
    d = d[np.isfinite(d).all(1)]
    bin_ = np.clip(np.floor(d[:, 0] * 2) / 2, -3.5, 3)
    rows = []
    for v in np.unique(bin_):
        x = d[bin_ == v]
        total = np.zeros((MONTHS, 3))
        np.add.at(total, x[:, 1].astype(int), x[:, 2:] - x[:, 2:].mean(0))
        error = np.sqrt((total**2).sum(0)) / len(x)
        for j, h in enumerate((1, 10, 50)):
            rows.append((v + 0.25, h, len(x), x[:, 2 + j].mean(), error[j]))
    return pd.DataFrame(rows, columns=["место", "горизонт", "баров", "ход", "ошибка"])


def money(frame: str) -> pd.DataFrame:
    """Средний ход после пробоя SMA(n) ± 2 в процентах цены рядом с издержками: шаг цены на сторону."""
    rows = []
    for size in (20, 100):
        for name, b in bars(frame).items():
            x, o = b.s_close.to_numpy(float), b.s_open.to_numpy(float)
            mid, own = B.line("SMA", x, None, size)
            s = breakout(B.score(x, mid, B.width("A", x, mid, own, size)), 2)
            cost = 2 * STEP[name] / b.open.to_numpy(float) * 100
            for h in (10, 50):
                at = np.flatnonzero(s[: len(b) - h - 1])
                move = (o[at + 1 + h] / o[at + 1] - 1) * 100 * s[at]
                total = np.zeros(MONTHS)
                np.add.at(total, month_of(b)[at], move)
                t = move.sum() / np.sqrt((total**2).sum())
                rows.append((size, name, h, len(at), move.mean(), cost[at].mean(), t))
    cols = ["период", "инструмент", "горизонт", "событий", "ход, %", "издержки, %", "t"]
    return pd.DataFrame(rows, columns=cols)


def full(step: int = 1) -> None:
    """Исчерпывающий перебор SMA: 499 × 499 периодов, 50 × 2 множителей, H4."""
    prepare("H4", 0)
    sizes = np.arange(2, 501, step)
    out = np.full((len(sizes), len(sizes), LEVELS, len(HORIZONS)), np.nan, np.float32)
    sd = [[B.deviation(x, m) for m in sizes] for x, *_ in STATE["sets"]]
    sums = np.zeros((MONTHS, 2, LEVELS + 1, len(HORIZONS)))
    counts = np.zeros_like(sums)
    for i, n in enumerate(sizes):
        mids = [B.line("SMA", x, None, n)[0] for x, *_ in STATE["sets"]]
        for j in range(len(sizes)):
            for (x, _, f, month), mid, w in zip(STATE["sets"], mids, sd, strict=True):
                crossings(B.score(x, mid, w[j]), f, month, sums, counts)
            got = np.zeros((2, 2, LEVELS, len(HORIZONS), 3))
            collect(sums, counts, STATE["late"], got)
            out[i, j] = follow(got.sum(0)[None])[1][0]
    np.save(OUT / "full_H4.npy", out)


def main() -> None:
    frame = sys.argv[1]
    if frame == "full":
        return full()
    result: dict[str, Any] = {
        "duel": pd.concat([duel(frame, h).assign(горизонт=h) for h in (1, 10, 50)]),
        "halves": halves(frame),
        "momentum": beyond_momentum(frame),
        "position": position(frame),
        "money": money(frame),
    }
    if (OUT / f"scan_{frame}.npy").exists():
        result |= {"family": family(frame), "asymmetry": asymmetry(frame), "chosen": chosen(frame)}
    pd.to_pickle(result, OUT / f"answers_{frame}.pkl")
    print(frame, "готово", flush=True)


if __name__ == "__main__":
    main()
