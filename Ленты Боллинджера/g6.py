"""Полный бэктест G6 по минутным котировкам: сигналы, кампании, лимит портфеля, размер.

python "Ленты Боллинджера/g6.py" --bars — часовые бары из архивов релиза, один раз.
python "Ленты Боллинджера/g6.py" — расчёт и сверка с журналом notebooks/G6/trades.
Правила описаны в G6_spec.ipynb, числа — в configs/g6.yaml. Итог — data/g6/g6.pkl.
"""

import argparse
import io
import json
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/g6.yaml").read_text(encoding="utf-8"))
STEP = {
    k: v["step"]
    for k, v in yaml.safe_load((ROOT / "configs/vince.yaml").read_text("utf-8"))[
        "contracts"
    ].items()
}
RAW, OUT = ROOT / "data/releases/quotes-2026-12-15", ROOT / "data/g6"
LEDGER = ROOT / "notebooks/G6/trades"
TEAM: list[str] = CFG["team"]
SPLIT = pd.Timestamp(CFG["split"])
HOUR = pd.Timedelta("1h")
Array = np.ndarray


# --- Бары


def expiry(asset: str, secid: str) -> date:
    """Последний день торгов ещё живого контракта, примерно. У закрытых он виден по котировкам."""
    first = date(2020 + int(secid[3]), "FGHJKMNQUVXZ".index(secid[2]) + 1, 1)
    if asset in ("NG", "BR"):
        last = first - timedelta(days=4 if asset == "NG" else 2)
    else:
        last = first + timedelta(days=(3 - first.weekday()) % 7 + 14 + (asset == "GOLD"))
    while last.weekday() > 4:
        last -= timedelta(days=1)
    return last


def minutes(asset: str) -> pd.DataFrame:
    """Минуты всех контрактов архива с торговой датой и границами сессии."""
    from fw.data.forts import assign_sessions, restore_sessions

    chains = json.loads((ROOT / "PSAR/chains.json").read_text("utf-8"))
    alias, known = chains["alias"].get(asset, {}), set(chains["chains"][asset].values())
    parts = []
    for path in (RAW / f"{asset}.zip", RAW / "alias_fragments.zip"):
        z = zipfile.ZipFile(path)
        for name in z.namelist():
            hit = re.fullmatch(r"group1/([^/]+)/([^/]+)/(part\w*|\d{4}-\d\d)\.parquet", name)
            if not hit or hit[1] not in (asset, "alias_fragments"):
                continue
            secid = alias.get(hit[2], hit[2])
            if hit[1] == asset or secid in known:
                cols = ["begin", "open", "high", "low", "close", "volume"]
                parts.append(pd.read_parquet(io.BytesIO(z.read(name)))[cols].assign(secid=secid))
    x = pd.concat(parts)
    x["begin"] = pd.to_datetime(x.begin).dt.tz_localize("Europe/Moscow")
    x = x[x.begin < pd.Timestamp(CFG["end"], tz="Europe/Moscow") + pd.Timedelta("1D")]
    x = x.drop_duplicates(["secid", "begin"]).sort_values(["begin", "secid"])
    price = x[["open", "high", "low", "close"]]
    x = x[x.high.ge(price.max(axis=1)) & x.low.le(price.min(axis=1))]  # две битые минуты Si
    dates = pd.DatetimeIndex(sorted(x.begin.dt.normalize().dt.tz_localize(None).unique()))
    extra = (dates.dayofweek >= 5) & (dates >= "2025-08-16") & (dates != "2025-11-01")
    s = restore_sessions([d.date() for d in dates[~extra]])
    # Дополнительные сессии выходных: часы считаются от 10:00, как в журнале исследования.
    early = s.time_from.dt.strftime("%H:%M").eq("09:50") & s.time_from.isin(
        dates[extra] + pd.Timedelta("590min")
    )
    ten = s.time_from.dt.normalize() + pd.Timedelta("10h")
    s = pd.concat(
        [s[~early], s[early].assign(time_till=ten[early]), s[early].assign(time_from=ten[early])]
    )
    return assign_sessions(x.reset_index(drop=True), s, "Europe/Moscow")


def make(asset: str) -> str:
    from fw.data.forts import aggregate, roll_plan, synchronize

    x = minutes(asset)
    volume = x.groupby(["tradedate", "secid"]).volume.sum().unstack()
    end = pd.Timestamp(CFG["end"]).date()
    last = {c: volume[c].last_valid_index() for c in volume}
    last = {c: expiry(asset, c) if d >= end else d for c, d in last.items()}
    main: dict[date, str] = {}
    for c in sorted(last, key=lambda c: -volume[c].sum()):
        main.setdefault(last[c], c)
    days = [
        *volume.index,
        *(d.date() for d in pd.bdate_range(end + timedelta(days=1), "2028-12-31")),
    ]
    policy: Any = SimpleNamespace(confirm_days=2, days_before_last_trade=3)
    chain = {c: d for d, c in main.items()}
    plan = roll_plan(volume[list(chain)], chain, days, policy)
    x = x[x.secid.eq(x.tradedate.map(plan)) | x.secid.eq(x.tradedate.map(plan.shift()))]
    x = x.assign(ticker=asset, end=x.begin + pd.Timedelta("59s"))
    x = synchronize(x.reset_index(drop=True), plan)
    h = aggregate(aggregate(x, 5), 60)

    def bucket(y: pd.DataFrame) -> pd.Series:
        out: pd.Series = y.time_from + ((y.begin - y.time_from) // HOUR) * HOUR
        return out

    count = x.groupby(["secid", bucket(x)]).size()
    h["bucket"] = bucket(h)
    h["minutes"] = count.reindex(pd.MultiIndex.from_frame(h[["secid", "bucket"]])).to_numpy()
    price = h.set_index(["begin", "secid"]).open
    b = h[h.secid.eq(h.tradedate.map(plan))].sort_values("begin", ignore_index=True)
    before = b.secid.shift()
    b["roll"] = before.notna() & before.ne(b.secid)
    b["old_open"] = b.open.astype(float)
    keys = pd.MultiIndex.from_arrays([b.begin[b.roll], before[b.roll]])
    b.loc[b.roll, "old_open"] = price.reindex(keys).to_numpy()
    if b.old_open.isna().any():
        raise ValueError(f"{asset}: нет общей цены при смене контракта")
    m = x[x.secid.eq(x.tradedate.map(plan))].sort_values("begin")
    m = m.assign(bar=np.searchsorted(b.begin.to_numpy(), m.begin.to_numpy(), side="right") - 1)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(
        (b, m[["begin", "bar", "open", "high", "low", "close"]]), OUT / f"bars_{asset}.pkl"
    )
    return (
        f"{asset}: {len(b)} часовых баров, переходов {int(b.roll.sum())}, с {b.begin[0]:%d.%m.%Y}"
    )


# --- Индикаторы и кандидаты


class Market:
    """Один инструмент: признаки на закрытии каждого бара и кандидаты раздела 3."""

    def __init__(self, asset: str, made: tuple[pd.DataFrame, pd.DataFrame] | None = None):
        import talib

        b, m = made or pd.read_pickle(OUT / f"bars_{asset}.pkl")
        self.asset, self.b, self.m, self.step = asset, b, m, STEP[asset]
        gap = np.where(b.roll, b.open - b.old_open, 0.0)
        self.gap, self.J = gap, np.cumsum(gap)
        self.K = np.cumprod(np.where(b.roll, b.old_open / b.open, 1.0))
        self.o, self.h, self.l, self.c = (
            b[k].to_numpy(float) - self.J for k in ("open", "high", "low", "close")
        )
        self.raw_open = b.open.to_numpy(float)
        hx, lx, self.cx = (b[k].to_numpy(float) * self.K for k in ("high", "low", "close"))
        p, e = CFG["bands"], CFG["entry"]
        self.mid = talib.SMA(self.cx, p["period"])
        sd = pd.Series(self.cx).rolling(p["period"]).std(ddof=0).to_numpy()
        self.up, self.low = self.mid + p["width"] * sd, self.mid - p["width"] * sd
        self.width = 2 * p["width"] * sd / np.abs(self.mid)
        self.half = p["width"] * sd / self.K
        rank = pd.Series(self.width).rolling(p["rank"]).rank(pct=True).shift().to_numpy()
        change = self.width / lag(self.width) - 1
        self.atr = talib.ATR(self.h, self.l, self.c, CFG["atr"])
        self.adx = talib.ADX(self.h, self.l, self.c, CFG["adx"])
        unit = self.atr * self.K
        slope = (self.mid - lag(self.mid)) / unit
        bend = (self.mid - 2 * lag(self.mid) + lag(self.mid, 2)) / unit
        d = np.where(slope > e["slope"], 1, np.where(slope < -e["slope"], -1, 0))
        new = np.r_[True, d[1:] != d[:-1]]
        age = np.arange(len(d)) - np.flatnonzero(new)[np.cumsum(new) - 1] + 1
        v = pd.Series(b.volume / b.minutes)
        self.v = (v / v.rolling(CFG["volume"]).mean().shift()).to_numpy()
        self.day = pd.DatetimeIndex(b.tradedate)
        self.begin = pd.DatetimeIndex(b.begin.dt.tz_localize(None))
        # Последняя минута бара с котировками
        tail = m.begin.dt.tz_localize(None).groupby(m.bar.to_numpy()).last()
        self.tail = tail.reindex(range(len(b))).to_numpy()
        # Длина бара — от первой до последней минуты с котировками: так совпадает с журналом
        span = np.round((pd.Series(self.tail) - self.begin).dt.total_seconds() / 60).to_numpy() + 1
        up_ok, down_ok = self.daily()
        with np.errstate(invalid="ignore"):
            good = (self.atr > 0) & (rank > e["rank"]) & (d != 0)
            good &= (hx >= self.up) | (lx <= self.low)
            climax = (self.v >= e["climax_volume"]) & (change > 0)
            climax &= self.h - self.l >= e["climax_range"] * lag(self.atr)
            late = (d < 0) & (age > e["late_age"]) & (bend > 0)
            late &= (change < 0) | (self.adx < lag(self.adx))
            good &= ~climax & ~late & (span >= e["span"]) & (2 * self.step <= e["cost"] * self.atr)
            good &= np.where(d > 0, up_ok, down_ok)
            # Средняя в ценах контракта следующего бара
            self.line = np.r_[self.mid[:-1] / self.K[:-1] + gap[1:], np.nan]
            ahead = np.r_[self.raw_open[1:], np.nan]
            good &= d * (ahead - self.line) > 1e-8
        self.cand = np.where(good, d, 0)
        self.stop()
        self.features()

    def daily(self) -> tuple[Array, Array]:
        """Дневной фильтр по последнему завершённому торговому дню."""
        import talib

        g = pd.DataFrame({"h": self.h, "l": self.l, "c": self.c}).groupby(self.day)
        q = CFG["daily"]
        h, low, z = g.h.max(), g.l.min(), g.c.last()
        n = z.rolling(q["period"]).mean()
        t = pd.Series(talib.ATR(h.to_numpy(), low.to_numpy(), z.to_numpy(), q["period"]), z.index)
        self.days, self.dclose = z.index, z
        long_ = (z > n) & (n - 2 * n.shift(q["lag"]) + n.shift(2 * q["lag"]) > q["turn"] * t)
        side = np.sign(z - n)
        short = ~((low <= n) & (n <= h) & (side == side.shift()))
        self.prev = z.index.get_indexer(self.day) - 1
        at = np.maximum(self.prev, 0)
        ok = self.prev >= 0
        return long_.to_numpy()[at] & ok, short.to_numpy()[at] & ok

    def stop(self) -> None:
        """Первая минута каждого бара, где цена достала до средней прошлого бара, и цена выхода."""
        level = np.r_[np.nan, self.line[:-1]]
        level = np.floor(level / self.step + 1e-7) * self.step
        bar = self.m.bar.to_numpy()
        hit = np.flatnonzero(self.m.low.to_numpy(float) <= level[bar] + 1e-9)
        first = hit[np.r_[True, np.diff(bar[hit]) > 0]] if len(hit) else hit
        n = len(self.c)
        self.hit, self.hit_price = np.zeros(n, bool), np.full(n, np.nan)
        self.hit_time = np.full(n, np.datetime64("NaT"), "datetime64[ns]")
        at = bar[first]
        self.hit[at] = True
        self.hit_price[at] = np.minimum(level[at], self.m.open.to_numpy(float)[first]) - self.J[at]
        self.hit_time[at] = self.m.begin.dt.tz_localize(None).to_numpy()[first]

    def features(self) -> None:
        """Девять признаков модели размера D9 на каждом баре."""
        c, half = self.c, pd.Series(self.half)
        path = pd.Series(np.abs(np.diff(c, prepend=np.nan))).rolling(14).sum().to_numpy()
        now = self.begin
        h4 = now.normalize() + pd.to_timedelta(now.hour // 4 * 4, unit="h")
        new = np.r_[True, h4[1:] != h4[:-1]]
        group = np.cumsum(new) - 1
        last = np.r_[np.flatnonzero(new)[1:] - 1, len(c) - 1]
        c4, done = c[last], group - 1
        sign4 = np.where(
            done >= 3, np.sign(c4[np.maximum(done, 0)] - c4[np.maximum(done - 3, 0)]), 0
        )
        z = self.dclose.to_numpy()
        p = self.prev
        day = np.where(p >= 3, np.sign(z[np.maximum(p, 0)] - z[np.maximum(p - 3, 0)]), 0)
        with np.errstate(all="ignore"):
            self.x = np.column_stack([
                self.adx - lag(self.adx), self.adx - 2 * lag(self.adx) + lag(self.adx, 2),
                self.half / lag(self.half) - 1, (self.h - self.l) / self.atr, self.v,
                (c - self.l) / (self.h - self.l) - 0.5, (c - lag(c, 14)) / path,
                half.rolling(20).min().shift() / half.rolling(100).median().shift(),
                np.sign(c - lag(c, 3)) + sign4 + day,
            ])  # fmt: skip


def lag(x: Array, n: int = 1) -> Array:
    return np.r_[np.full(n, np.nan), x[:-n]]


# --- Кампании одного инструмента


def leave_short(k: Market, first: int, end: int, shorts: Array) -> tuple[int, bool, int]:
    """Бар выхода из Short, продлевался ли он, и плановый бар до досрочной проверки."""
    q = CFG["short"]
    inside = (k.low <= k.cx) & (k.cx <= k.up)
    later = np.flatnonzero(inside[first + 1 : end + 1])
    b = first + 1 + int(later[0]) if len(later) else end
    longer = False
    while b < end and ((shorts >= max(b - q["extend"], first + 1)) & (shorts < b)).any():
        b, longer = b + 1, True
    plan, c = b, q["check"]
    if first + c < plan:
        s = slice(first + 1, first + 1 + c)
        start, unit = k.o[first + 1], k.atr[first]
        votes = [
            (start - k.l[s].min()) / unit < q["move"],
            (k.h[s].max() - start) / unit >= q["against"],
            k.width[first + c] <= k.width[first + c - 1],
            k.c[first + c] >= k.c[first + 1],
        ]
        if sum(votes) >= q["votes"]:
            return first + c, False, plan
    return b, longer, plan


def campaigns(k: Market, start: int, stop: int) -> list[dict[str, Any]]:
    """Виртуальный журнал отрезка [start, stop): все кампании без лимита портфеля."""
    out: list[dict[str, Any]] = []
    a, f7 = CFG["add"], CFG["protect"]
    end = stop - 1
    at = np.flatnonzero(k.cand[:end] != 0)
    at = at[at >= start]
    shorts, longs = at[k.cand[at] < 0], at[k.cand[at] > 0]
    free, last = start, None
    for i in at:
        d = int(k.cand[i])
        if i < free:
            continue
        if (
            d > 0
            and last
            and last["d"] > 0
            and not ((shorts > last["signal"]) & (shorts < i)).any()
        ):
            s = slice(last["bar"] + 1, i + 1)
            if last["base"] > 0:
                top = k.h[last["signal"] + 1 : last["bar"] + 1].max()
                fresh = bool((k.h[s] > top).any())
            else:
                fresh = touch(k, s)
            if not fresh:
                continue
        price, unit = k.o[i + 1], k.atr[i]
        half = -1
        if d > 0:
            where = np.flatnonzero(k.hit[i + 1 : end + 1])
            b = i + 1 + int(where[0]) if len(where) else end
            leave = k.hit_price[b] if len(where) else k.c[b]
            when = k.hit_time[b] if len(where) else k.tail[b]
            for j in range(i + 1 + f7["bars"], b):
                if (
                    k.c[i + 1 : j + 1].max() - price >= f7["atr"] * unit
                    and k.c[j] < k.c[j - f7["bars"] : j].min()
                    and k.half[j] < k.half[j - 1]
                ):
                    half = j + 1
                    break
        else:
            b, longer, _ = leave_short(k, i, end, shorts)
            closing = longer or b == end
            leave = k.c[b] if closing else k.o[b + 1]
            when = k.tail[b] if closing else k.begin[b + 1].to_datetime64()
        legs = [(int(i), 1, 1.0)]
        same = longs if d > 0 else shorts
        most = a["long"] if d > 0 else a["short"]
        for n, j in enumerate(same[(same > i) & (same < b)], 2):
            if len(legs) > most or k.adx[j] - k.adx[i] <= a["adx"]:
                continue
            if d > 0 and (price - k.l[i + 1 : j + 1].min()) / unit >= a["mae"]:
                continue
            strong = (k.c[j] - price) / unit > a["profit"] and k.adx[j] > k.adx[j - 1]
            legs.append((int(j), n, (a["strong"] if strong else a["weak"]) if d > 0 else 1.0))
        last = {
            "asset": k.asset, "d": d, "signal": int(i), "bar": b, "exit": leave, "finish": when, "half": half,
            "atr0": unit, "legs": legs, "base": d * (leave - price) - k.step * (2 + 2 * k.b.roll[i + 2 : b + 1].sum()),
            "closing": bool(d < 0 and (closing)),
        }  # fmt: skip
        out.append(last)
        free = b
    return out


def touch(k: Market, s: slice) -> bool:
    low, high = (k.l[s] + k.J[s]) * k.K[s], (k.h[s] + k.J[s]) * k.K[s]
    return bool(((low <= k.mid[s]) & (k.mid[s] <= high)).any())


def legs(k: Market, start: int, stop: int) -> pd.DataFrame:
    """Части всех кампаний: вход, выход, половина и признаки для размера."""
    rows = []
    for c in campaigns(k, start, stop):
        for n, (j, level, more) in enumerate(c["legs"]):
            f = j + 1
            half = c["half"] if c["half"] > 0 else -1
            if 0 < half <= f:  # после защиты новых частей нет
                continue
            rows.append({
                "asset": k.asset, "d": c["d"], "first": c["signal"], "signal": j, "leg": n, "level": level,
                "start": k.begin[f], "finish": pd.Timestamp(c["finish"]), "bar": f, "end_bar": c["bar"],
                "entry": k.o[f], "exit": c["exit"], "closing": c["closing"], "atr0": c["atr0"], "more": more,
                "half_bar": half, "partial": k.begin[half] if half > 0 else pd.NaT,
                "partial_price": k.o[half] if half > 0 else np.nan,
            })  # fmt: skip
    return pd.DataFrame(rows)


# --- Портфель


def admit(t: pd.DataFrame, limit: float, halves: bool, weights: Array | None = None) -> Array:
    """Какие части помещаются в общий лимит. Место освобождается только строго позже выхода."""
    order = t.sort_values(["start", "level", "asset"]).index
    start, finish = t.start.to_numpy(), t.finish.to_numpy()
    part, first = t.partial.to_numpy(), t.leg.to_numpy() == 0
    key = list(zip(t.asset, t["first"], strict=True))
    w = np.ones(len(t)) if weights is None else weights
    held: list[int] = []
    taken: set[Any] = set()
    ok = np.zeros(len(t), bool)
    for i in order:
        now = start[i]
        held = [j for j in held if finish[j] >= now]
        used = sum(w[j] * (0.5 if halves and part[j] < now else 1.0) for j in held)
        if not first[i] and key[i] not in taken:
            continue
        if used + w[i] > limit + 1e-9:
            continue
        ok[i] = True
        held.append(i)
        if first[i]:
            taken.add(key[i])
    return ok


def rolls(k: Market, f: Array, e: Array) -> Array:
    """Сколько смен контракта пройдено после входа на баре f до бара выхода e."""
    total = np.cumsum(k.b.roll.to_numpy())
    out: Array = total[e] - total[f]
    return out


def points(t: pd.DataFrame, ks: dict[str, Market], halves: bool, slip: float = 1.0) -> Array:
    """Результат части единичного веса, пунктов."""
    out = np.zeros(len(t))
    for a, g in t.groupby("asset"):
        k, i = ks[str(a)], g.index
        d, f, e = g.d.to_numpy(), g.bar.to_numpy(), g.end_bar.to_numpy()
        # Short, закрытый на открытии бара b+1, проходит и смену контракта на этом баре
        e = np.where((d < 0) & ~g.closing.to_numpy(), np.minimum(e + 1, len(k.c) - 1), e)
        x = d * (g.exit - g.entry).to_numpy() - slip * k.step * (2 + 2 * rolls(k, f, e))
        h = g.half_bar.to_numpy()
        if halves and (h > 0).any():
            u = h > 0
            y = d[u] * (g.partial_price - g.entry).to_numpy()[u] - slip * k.step * (
                2 + 2 * rolls(k, f[u], h[u])
            )
            x[u] = (x[u] + y) / 2
        out[i] = x
    return out


def unit_points(t: pd.DataFrame) -> Array:
    return np.asarray(t.asset.map(CFG["points"]).to_numpy(float))


def sizes(t: pd.DataFrame, ok: Array, pnl: Array, ks: dict[str, Market]) -> pd.Series:
    """Множитель D9 каждой кампании Long: ежегодная модель, обученная только на закрытых ранее."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    q = CFG["size"]
    u = t[ok & (t.d > 0)].assign(r=pnl[ok & (t.d > 0)])
    g = u.groupby(["asset", "first"]).agg(
        r=("r", "sum"), finish=("finish", "max"), start=("start", "min")
    )
    x = np.array([ks[a].x[i] for a, i in g.index])
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    m = pd.Series(1.0, g.index)
    for year in range(q["from"], g.start.dt.year.max() + 1):
        train = (g.finish < pd.Timestamp(year, 1, 1)).to_numpy()
        use = (g.start.dt.year == year).to_numpy()
        y = g.r[train] >= np.quantile(g.r[train], q["top"])
        if y.sum() < 3 or y.all() or not use.any():
            continue
        model = make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", C=1.0, max_iter=500)
        )
        model.fit(x[train], y)
        ref = np.sort(model.predict_proba(x[train])[:, 1])
        rank = np.searchsorted(ref, model.predict_proba(x[use])[:, 1], side="left") / len(ref)
        m[use] = np.where(rank >= q["high"], q["big"], np.where(rank < q["low"], q["small"], 1.0))
    return m


def backtest(ks: dict[str, Market], slip: float = 1.0, limit: float = CFG["limit"]) -> pd.DataFrame:
    parts = []
    for k in ks.values():
        cut = int((k.day < SPLIT).sum())
        parts += [legs(k, 0, cut), legs(k, cut, len(k.c))]
    t = pd.concat(parts, ignore_index=True)
    plain = admit(t, limit, halves=False)
    r = points(t, ks, False, slip) / unit_points(t)
    m = sizes(t, plain, r, ks)
    ok = admit(t, limit, halves=True)
    many = pd.Series(pd.MultiIndex.from_frame(t[["asset", "first"]]).map(m), t.index).fillna(1.0)
    t["weight"] = np.where(t.d > 0, many * t.more, 1.0)
    t["r"] = points(t, ks, True, slip) / unit_points(t) * t.weight * CFG["scale"]
    out: pd.DataFrame = t[ok].sort_values(["start", "level", "asset"], ignore_index=True)
    return out


def compare(t: pd.DataFrame) -> pd.DataFrame:
    """Сверка с журналом исследования: каждая часть ищется по рынку, стороне и времени входа."""
    p = pd.read_csv(LEDGER / "portfolio.csv", parse_dates=["start", "finish"])
    key = ["asset", "d", "start"]
    x = p.merge(t, on=key, how="outer", suffixes=("_p", "_m"), indicator=True)
    rows = []
    for a, g in [("все", x), *x.groupby("asset")]:
        both = g[g._merge == "both"]
        rows.append({
            "рынок": a, "в журнале": int((g._merge != "right_only").sum()), "у нас": int((g._merge != "left_only").sum()),
            "общих": len(both), "выход совпал": (both.finish_p == both.finish_m).mean(),
            "вес совпал": np.isclose(both.weight_p, both.weight_m).mean(),
            "R журнала": g.net_R.sum(), "R у нас": g.r.sum(), "R общих: журнал": both.net_R.sum(), "R общих: мы": both.r.sum(),
        })  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    cli.add_argument("--bars", action="store_true", help="собрать часовые бары из минут")
    if cli.parse_args().bars:
        with ProcessPoolExecutor(3) as run:
            for line in run.map(make, TEAM):
                print(line, flush=True)
        return
    with ProcessPoolExecutor(4) as run:
        ks = dict(zip(TEAM, run.map(Market, TEAM), strict=True))
    t = backtest(ks)
    t.to_pickle(OUT / "legs.pkl")
    print(compare(t).round(3).to_string())


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
