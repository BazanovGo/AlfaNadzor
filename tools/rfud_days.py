"""Download MOEX dated trading-day mappings. No intraday boundaries are inferred."""

import ssl
from pathlib import Path

import httpx
import pandas as pd

from fw.data.forts import Profile
from fw.sources.moex import authorization, request


def load(profile: Profile, root: Path) -> None:
    with httpx.Client(
        headers=authorization(), verify=ssl.create_default_context(), timeout=30
    ) as client:
        for year in range(profile.start.year, profile.end.year + 1):
            path = root / f"days-{year}.parquet"
            if path.exists():
                continue
            expected = pd.date_range(f"{year}-01-01", f"{year}-12-31").strftime("%Y-%m-%d")
            data = request(
                client,
                "/calendars/futures.json",
                **{"from": expected[0], "till": expected[-1], "show_all_days": 1},
            )["off_days"]
            frame = pd.DataFrame(data["data"], columns=data["columns"])
            if (
                frame.tradedate.tolist() != expected.tolist()
                or not frame.is_traded.isin([0, 1]).all()
            ):
                print(year, "incomplete", len(frame), flush=True)
                continue
            frame.to_parquet(path, index=False)
            print(year, frame.is_traded.sum(), frame.trade_session_date.notna().sum(), flush=True)


if __name__ == "__main__":
    load(Profile.load(Path("configs/forts.yaml")), Path("data/group1"))
