"""Check minute overlap on candidate civil dates, without inferring a trading session."""

from bisect import bisect_left
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def minutes(folder: Path, day: str) -> pd.DataFrame:
    parts = []
    paths = sorted(folder.glob("part*.parquet"), key=lambda f: int(f.stem[4:]))

    def last(path: Path) -> str:
        meta = pq.ParquetFile(path)
        i = meta.schema.names.index("begin")
        return str(meta.metadata.row_group(meta.num_row_groups - 1).column(i).statistics.max)

    for path in paths[bisect_left(paths, day, key=last) :]:
        if pq.read_table(path, columns=["begin"])[0][0].as_py()[:10] > day:
            break
        frame = pd.read_parquet(
            path,
            columns=["begin", "open", "volume"],
            filters=[("begin", ">=", day), ("begin", "<=", day + " 23:59:59")],
        )
        if not frame.empty:
            parts.append(frame.loc[frame.volume > 0, ["begin", "open"]])
    if not parts:
        return pd.DataFrame(columns=["open"], index=pd.Index([], name="begin"))
    return pd.concat(parts).set_index("begin", verify_integrity=True)


def main(root: Path) -> None:
    rolls = pd.read_csv(root / "provisional-rolls.csv")
    evidence = []
    for row in rolls.itertuples():
        old = minutes(root / row.asset / row.old, row.candidate)
        new = minutes(root / row.asset / row.new, row.candidate)
        common = old.join(new, how="inner", lsuffix="_old", rsuffix="_new").dropna().sort_index()
        evidence.append((len(common), common.index[0] if len(common) else None))
    rolls[["shared_minutes", "first_common_msk"]] = pd.DataFrame(evidence)
    rolls.to_csv(root / "roll-overlap.csv", index=False)
    print(len(rolls), (rolls.shared_minutes > 0).sum())


if __name__ == "__main__":
    main(Path("data/group1"))
