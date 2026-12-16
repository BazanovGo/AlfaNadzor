"""Expand one explicitly chosen strategy into independent instrument/timeframe studies."""

import argparse
import json
from pathlib import Path

import yaml

from fw.core import Study
from fw.core.config import digest
from fw.core.security import inspect_text
from fw.data.forts import Profile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--research", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    p = Profile.load(args.profile)
    source = Path("data/forts-index.json")
    if not source.exists():
        parser.error("Сначала загрузите профиль AlgoPack")
    body = yaml.safe_load(args.research.read_text(encoding="utf-8-sig"))
    inspect_text(json.dumps(body, default=str))
    rows = json.loads(source.read_text(encoding="utf-8"))
    if not rows or any("blocked" in entry for entry in rows):
        parser.error("Неполный каталог инструментов")
    batches = []
    for entry in rows:
        if entry["query"]["universe_id"] != digest(p.model_dump(mode="json")):
            parser.error("Манифест другого профиля")
        name = body["name"] + "_" + entry["asset"] + "_" + entry["tf"]
        terms = {
            "commission": p.exchange_commission + p.broker_commission,
            "slippage_ticks": p.slippage_ticks,
        }
        study = Study.model_validate(
            dict(
                **{k: v for k, v in body.items() if k != "name"},
                name=name,
                seed=p.seed,
                data=entry["query"],
                oos_from=entry["oos_from"],
                instruments={entry["asset"]: terms},
            )
        )
        batches.append(study)
    args.out.mkdir(exist_ok=True, parents=True)
    for study in batches:
        path = args.out / (study.name + ".yaml")
        with path.open("x", encoding="utf-8") as file:
            yaml.safe_dump(study.model_dump(mode="json"), file, sort_keys=False, allow_unicode=True)
        print(path)


if __name__ == "__main__":
    main()
