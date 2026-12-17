"""Validate RFUD identities and last trading days against MOEX's historical cards."""

import html
import re
import ssl
from datetime import datetime
from pathlib import Path

import httpx
import pandas as pd

URL = "https://www.moex.com/ru/derivatives/contractresults.aspx"
ROOT = Path("data/group1")


def card(client: httpx.Client, code: str, secid: str) -> dict[str, str]:
    response = client.get(URL, params={"code": code})
    response.raise_for_status()
    plain = " ".join(html.unescape(re.sub(r"<[^>]*>", " ", response.text)).split())
    match = re.search(
        r"Полный код контракта: (\S+) Код в торговой системе: (\S+) Дата начала обращения: ([.\d]+) Последний день обращения: ([.\d]+) Дата экспирации: ([.\d]+)",
        plain,
    )
    if not match or match[1] != code or match[2] != secid.split("_")[0]:
        raise ValueError(f"Unverified identity {secid}")
    first, last, expiry = [
        datetime.strptime(v, "%d.%m.%Y").date().isoformat() for v in match.groups()[2:]
    ]
    if not first <= last <= expiry:
        raise ValueError(secid)
    return dict(
        secid=secid,
        code=code,
        alias=match[2],
        first=first,
        last=last,
        expiry=expiry,
        url=str(response.url),
    )


def main() -> None:
    catalog = pd.concat(pd.read_parquet(f) for f in ROOT.glob("20??.parquet"))
    required = set(pd.read_csv(ROOT / "provisional-rolls.csv").query("source=='listed_till'").old)
    required.update(
        ["SiH8_2018", "BRF8_2018", "FFZ5", "FFF6", "SiZ7_2017", "BRF0", "BRF1", "BRN0", "BRK1"]
    )
    out = ROOT / "cards"
    out.mkdir(exist_ok=True)
    with httpx.Client(timeout=25, verify=ssl.create_default_context()) as client:
        for secid in sorted(required):
            path = out / f"{secid}.parquet"
            if path.exists():
                continue
            row = catalog[catalog.secid == secid].drop_duplicates(["shortname", "expiration_date"])
            if len(row) != 1:
                raise ValueError(secid)
            info = card(client, row.shortname.item(), secid)
            info["catalog_expiry"] = row.expiration_date.item()
            if info["expiry"] != info["catalog_expiry"]:
                print("Conflicting expiry", secid, info["catalog_expiry"], info["expiry"])
            pd.DataFrame([info]).to_parquet(path, index=False)
            print(secid, info["last"], flush=True)


if __name__ == "__main__":
    main()
