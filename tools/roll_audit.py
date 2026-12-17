"""Candidate switches only. Observed RFUD days are not an exchange calendar."""

from bisect import bisect_left
from pathlib import Path

import pandas as pd


def audit(root: Path) -> None:
    records = []
    for marker in sorted(root.glob("*/*/done.json")):
        d = pd.read_parquet(marker.parent / "daily.parquet")
        if d.empty or set(d.secid) != {marker.parent.name} or d.tradedate.duplicated().any():
            raise ValueError(str(marker))
        records.append(d.assign(asset=marker.parent.parent.name))
    data = pd.concat(records, ignore_index=True)
    days = sorted(data.tradedate.unique())
    rows = []
    for asset, group in data.groupby("asset"):
        chain = group.sort_values("last").drop_duplicates("secid")
        volumes = group.pivot(index="tradedate", columns="secid", values="volume").reindex(days)
        start = group.tradedate.min()
        for i in range(len(chain) - 1):
            old, new = chain.iloc[i], chain.iloc[i + 1]
            pos = bisect_left(days, old["last"])
            if pos < 3:
                raise ValueError(old.secid)
            limit = days[pos - 3] if pos < len(days) else None
            pair = volumes[[old.secid, new.secid]]
            wins = pair.iloc[:, 1] > pair.iloc[:, 0]
            triggers = (wins & wins.shift()).shift(fill_value=False)
            eligible = triggers[triggers & (triggers.index > start)]
            signal = eligible.index[0] if len(eligible) else None
            if not signal and not limit:
                break
            switch = min(v for v in (signal, limit) if v)
            if switch <= start:
                raise ValueError(old.secid)
            missing = pair.loc[start:switch].iloc[:-1].isna().any(axis=1).sum()
            rows.append(
                dict(
                    asset=asset,
                    old=old.secid,
                    new=new.secid,
                    expiry=old["last"],
                    source=old.get("origin") if pd.notna(old.get("origin")) else "LSTTRADE",
                    candidate=switch,
                    reason="volume" if signal == switch else "deadline",
                    incomplete_pairs=missing,
                )
            )
            start = switch
    result = pd.DataFrame(rows)
    result.to_csv(root / "provisional-rolls.csv", index=False)
    print(result.groupby(["asset", "reason"]).size(), len(result))


if __name__ == "__main__":
    audit(Path("data/group1"))
