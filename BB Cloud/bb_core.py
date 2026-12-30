"""Центральные линии и ширина канала: девять средних, пять способов посчитать отклонение.

Все величины в баре t зависят только от баров 0…t. Там, где истории не хватает, стоит NaN.
"""

import numpy as np
from numba import njit

NAN = np.nan
# Вид линии и смысл её параметров.
LINES = {
    "SMA": ("период",),
    "EMA": ("коэффициент",),
    "WMA": ("период",),
    "PWMA": ("период", "степень"),
    "VWMA": ("период",),
    "VIDYA": ("период", "период CMO"),
    "KAMA": ("период ER", "быстрый период", "медленный период"),
    "ZLEMA": ("период",),
    "TEMA": ("период",),
}
FINITE = ("SMA", "WMA", "PWMA", "VWMA")
RECURSIVE = ("EMA", "VIDYA", "KAMA")
SIGNED = ("ZLEMA", "TEMA")
WIDTHS = {
    "A": "стандартное отклонение цены за m баров",
    "B": "взвешенное отклонение с весами самой линии",
    "C": "среднеквадратичный остаток цены от линии того же бара",
    "C0": "стандартное отклонение тех же остатков, среднее вычтено",
    "D": "среднеквадратичный остаток цены от линии прошлого бара",
}


# --- Центральные линии


def powers(n: int, p: float) -> np.ndarray:
    """Веса PWMA от свежего бара к старому: ((n − i) / n)^p. p = 0 — SMA, p = 1 — WMA."""
    w: np.ndarray = ((n - np.arange(n)) / n) ** p
    return w / w.sum()


@njit(cache=True, fastmath=True)
def finite(x, w):  # type: ignore[no-untyped-def]
    n = len(w)
    out = np.full(len(x), NAN)
    for t in range(n - 1, len(x)):
        s = 0.0
        for i in range(n):
            s += w[i] * x[t - i]
        out[t] = s
    return out


@njit(cache=True)
def rolling(x, n):  # type: ignore[no-untyped-def]
    """Сумма последних n значений; NaN в начале ряда пропускается целиком."""
    out = np.full(len(x), NAN)
    first = 0
    while first < len(x) and np.isnan(x[first]):
        first += 1
    s = c = 0.0
    for t in range(first, len(x)):
        # Сложение Кэхэна: на 450 тысячах баров обычная сумма теряет точность.
        for v in (x[t], -x[t - n] if t - n >= first else 0.0):
            y = v - c
            z = s + y
            c = (z - s) - y
            s = z
        if t - first >= n - 1:
            out[t] = s
    return out


@njit(cache=True)
def recursive(x, a, warm):  # type: ignore[no-untyped-def]
    """mid += a·(x − mid) и точная дисперсия с весами самой линии. a — коэффициент каждого бара."""
    mid = np.full(len(x), NAN)
    var = np.full(len(x), NAN)
    m, s, begun, age = 0.0, 0.0, False, 0
    for t in range(len(x)):
        if np.isnan(a[t]) or np.isnan(x[t]):
            continue
        if not begun:
            m, begun = x[t], True
        d = x[t] - m
        m += a[t] * d
        s = (1 - a[t]) * (s + a[t] * d * d)
        age += 1
        if age > warm:
            mid[t], var[t] = m, s
    return mid, var


def ema(x: np.ndarray, a: float, warm: int) -> np.ndarray:
    line: np.ndarray = recursive(x, np.full(len(x), a), warm)[0]
    return line


def cmo(x: np.ndarray, n: int) -> np.ndarray:
    """Модуль осциллятора Чанде: доля направленного движения за n баров, от 0 до 1."""
    d = np.append(NAN, np.diff(x))
    up, down = rolling(np.where(np.isnan(d), NAN, np.maximum(d, 0)), n), rolling(np.abs(d), n)
    with np.errstate(all="ignore"):
        out: np.ndarray = np.where(down > 1e-12, np.abs(2 * up - down) / down, 0.0)
    out[np.isnan(down)] = NAN
    return np.clip(out, 0, 1)


def efficiency(x: np.ndarray, n: int) -> np.ndarray:
    """Коэффициент эффективности Кауфмана: путь по прямой к полному пути за n баров."""
    path = rolling(np.abs(np.append(NAN, np.diff(x))), n)
    out = np.full(len(x), NAN)
    way = np.abs(x[n:] - x[:-n])
    out[n:] = np.where(path[n:] > 1e-12, way / np.maximum(path[n:], 1e-12), 0.0)
    out[np.isnan(path)] = NAN
    return np.clip(out, 0, 1)


def speeds(kind: str, x: np.ndarray, *p: float) -> tuple[np.ndarray, int]:
    """Коэффициент сглаживания каждого бара для рекурсивных линий и длина разгона."""
    if kind == "EMA":
        a = p[0]
        return np.full(len(x), a), int(np.ceil(3 / a))
    if kind == "VIDYA":
        return 2 / (p[0] + 1) * cmo(x, int(p[1])), int(3 * p[0])
    if kind == "KAMA":
        fast, slow = 2 / (p[1] + 1), 2 / (p[2] + 1)
        speed: np.ndarray = (efficiency(x, int(p[0])) * (fast - slow) + slow) ** 2
        return speed, int(3 * p[2])
    raise ValueError(kind)


def line(
    kind: str, x: np.ndarray, volume: np.ndarray | None, *p: float
) -> tuple[np.ndarray, np.ndarray]:
    """Центральная линия и дисперсия с её собственными весами (NaN, если весов ≥ 0 нет)."""
    none = np.full(len(x), NAN)
    if kind in RECURSIVE:
        mid, var = recursive(x, *speeds(kind, x, *p))
        return mid, var
    n = int(p[0])
    if kind == "ZLEMA":
        lag = (n - 1) // 2
        fast = none.copy()
        fast[lag:] = 2 * x[lag:] - x[: len(x) - lag]
        return ema(fast, 2 / (n + 1), 3 * n), none
    if kind == "TEMA":
        a, warm = 2 / (n + 1), 3 * n
        one = ema(x, a, 0)
        two = ema(one, a, 0)
        out = 3 * one - 3 * two + ema(two, a, 0)
        out[: 2 * warm] = NAN
        return out, none
    # Отсчёт от начальной цены не меняет ни линию, ни дисперсию, но бережёт точность.
    y = x - x[0]
    if kind in ("SMA", "VWMA"):
        v = np.ones(len(x)) if kind == "SMA" else volume
        if v is None:
            raise ValueError("VWMA требует торговый объём")
        total = rolling(v, n)
        with np.errstate(all="ignore"):
            mid, square = rolling(v * y, n) / total, rolling(v * y * y, n) / total
    else:
        w = powers(n, 1.0 if kind == "WMA" else p[1])
        mid, square = finite(y, w), finite(y * y, w)
    return mid + x[0], np.maximum(square - mid * mid, 0)


# --- Ширина канала


def deviation(x: np.ndarray, m: int) -> np.ndarray:
    """Стандартное отклонение за m баров, деление на m, как у Боллинджера."""
    first = int(np.argmax(~np.isnan(x)))
    y = x - x[first]
    mean = rolling(y, m) / m
    out: np.ndarray = np.sqrt(np.maximum(rolling(y * y, m) / m - mean * mean, 0))
    return out


def width(kind: str, x: np.ndarray, mid: np.ndarray, own: np.ndarray, m: int) -> np.ndarray:
    if kind == "A":
        return deviation(x, m)
    if kind == "B":
        root: np.ndarray = np.sqrt(own)
        return root
    if kind == "D":
        rest = x - np.append(NAN, mid[:-1])
    else:
        rest = x - mid
    if kind == "C0":
        return deviation(rest, m)
    square: np.ndarray = np.sqrt(np.maximum(rolling(rest * rest, m) / m, 0))
    return square


def score(x: np.ndarray, mid: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Положение цены в канале: сколько отклонений до центральной линии. NaN, если ширина нулевая."""
    ok = sd > 1e-9 * np.abs(x)
    return np.where(ok, (x - mid) / np.where(ok, sd, 1), NAN)


# --- Веса истории


def weights(kind: str, size: int, *p: float) -> np.ndarray:
    """Веса линейной средней от свежего бара к старому."""
    if kind in ("SMA", "WMA", "PWMA"):
        n = int(p[0])
        w = powers(n, {"SMA": 0.0, "WMA": 1.0}.get(kind, p[-1]))
        return np.append(w, np.zeros(max(size - n, 0)))[:size]
    i = np.arange(size)
    if kind == "EMA":
        geometric: np.ndarray = p[0] * (1 - p[0]) ** i
        return geometric
    n = int(p[0])
    a = 2 / (n + 1)
    one = a * (1 - a) ** i
    if kind == "ZLEMA":
        lag = (n - 1) // 2
        late = np.append(np.zeros(lag), one)[:size]
        out: np.ndarray = 2 * one - late
        return out
    if kind == "TEMA":
        two = (i + 1) * a * one
        three = (i + 1) * (i + 2) / 2 * a * a * one
        triple: np.ndarray = 3 * one - 3 * two + three
        return triple
    raise ValueError(kind)


@njit(cache=True)
def recovered(a, t, size):  # type: ignore[no-untyped-def]
    """Веса адаптивной средней в баре t, восстановленные из её коэффициентов."""
    out = np.zeros(size)
    rest = 1.0
    for i in range(min(size, t + 1)):
        if np.isnan(a[t - i]):
            break
        out[i] = rest * a[t - i]
        rest *= 1 - a[t - i]
    return out


def describe(w: np.ndarray) -> dict[str, float]:
    """Свойства набора весов: доли свежих баров, глубина памяти, размер выборки, шум."""
    i = np.arange(len(w))
    total = np.abs(w).sum()
    share = np.cumsum(np.abs(w)) / total
    step = np.cumsum(w)
    return {
        **{f"вес последних {k}, %": float(w[:k].sum() * 100) for k in (1, 3, 5, 10, 20)},
        "средний возраст, баров": float((w * i).sum() / w.sum()),
        "90% веса, баров": float(np.argmax(share >= 0.9) + 1),
        "эффективная выборка": float(1 / (w * w).sum()) if (w >= 0).all() else NAN,
        "доля шума, %": float(np.sqrt((w * w).sum()) * 100),
        "половина скачка, баров": float(np.argmax(step >= 0.5) + 1),
        "90% скачка, баров": float(np.argmax(step >= 0.9) + 1),
        "перелёт после скачка, %": float(max(step.max() - 1, 0) * 100),
        "отрицательный вес, %": float(-w[w < 0].sum() * 100),
    }
