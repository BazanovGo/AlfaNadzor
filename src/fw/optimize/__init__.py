from __future__ import annotations

import importlib
import json
import os
import random
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fw.backtest import Run, simulate
from fw.controls import controls
from fw.core import Study
from fw.core.config import digest
from fw.core.statistics import adjusted
from fw.data import manifest, quality, read
from fw.verdict import decide, measure


@dataclass
class Research:
    info: dict[str, Any]
    runs: dict[str, dict[str, Run]]


def select_is(study: Study, train: pd.DataFrame) -> dict[str, Any]:
    safe = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {"PATH", "SYSTEMROOT", "TEMP", "TMP", "WINDIR", "LANG", "LOCALAPPDATA", "USERPROFILE"}
    }
    payload = study.model_dump_json().encode() + b"\n" + train.to_parquet(index=False)
    with tempfile.TemporaryDirectory() as work:
        result = subprocess.run(
            [sys.executable, "-I", "-m", "fw.optimize.worker"],
            cwd=work,
            env=safe,
            capture_output=True,
            input=payload,
            check=False,
        )
    if result.returncode:
        raise ValueError("Отбор IS не завершён. Проверьте установку пакета, стратегию и сетку")
    return json.loads(result.stdout)


def investigate(
    study: Study,
    *,
    optimize: bool = False,
    override: bool = False,
    replay: dict[str, Any] | None = None,
) -> Research:
    boundary = study.oos_from
    if not boundary:
        raise ValueError("Для изоляции OOS задайте oos_from в конфиге или --oos-from")
    if not optimize and study.grid:
        raise ValueError("Для backtest укажите фиксированные params и пустую grid")
    if optimize and not study.grid:
        raise ValueError("Для optimize нужна явно заданная сетка grid")
    if study.data.automatic:
        index = json.loads(Path("data/forts-index.json").read_text(encoding="utf-8"))
        match = [row for row in index if row.get("query") == study.data.model_dump(mode="json")]
        if len(match) != 1 or match[0]["oos_from"] != boundary.isoformat():
            raise ValueError("Граница OOS не соответствует сохранённому разделению FORTS")
    doc = manifest(study.data)
    train = read(study.data, before=boundary)
    if study.data.source == "algopack":
        control = controls(study.data, train, study.seed)
    else:
        control = dict(passed=False, reason="Требуется отдельный профиль контроля AlgoPack")
    if optimize and not control["passed"] and not override:
        raise ValueError("Оптимизация заблокирована контрольными испытаниями")
    config = study.model_dump(mode="json")
    if replay is not None:
        if replay["config"] != config or replay["checksum"] != doc["checksum"]:
            raise ValueError("Изменились конфиг или кэш исследования")
        frozen = replay["selection"]
    elif optimize:
        frozen = select_is(study, train)
    else:
        frozen = {"best": 0, "records": [{"params": study.params}]}
    records = frozen["records"]
    params = records[frozen["best"]]["params"]
    # Count distinct attempted configurations including earlier fixed IS trials.
    family = digest([study.data.key, boundary, study.strategy])
    history = Path("data") / "trials" / family
    if replay is None:
        history.mkdir(parents=True, exist_ok=True)
        for record in records:
            identity = digest([record["params"], study.plugins, study.higher_tf, study.instruments])
            trial_file = history / (identity + ".json")
            if not trial_file.exists():
                trial_file.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        trials = max(len(records), len(list(history.glob("*.json"))))
    else:
        trials = int(replay["trials"])
        if trials < len(records):
            raise ValueError("Потеряны записи о переборе")
    for plugin in study.plugins:
        importlib.import_module(plugin)
    random.seed(study.seed)
    np.random.seed(study.seed)
    runs = {"IS": simulate(study, train, params)}
    train_metrics = {k: measure(v, study) for k, v in runs["IS"].items()}
    if not optimize:
        records[0].update(train_metrics)
    if records[frozen["best"]]["net"] != train_metrics["net"]:
        raise ValueError("Результат IS не воспроизводится")
    variance = (
        float(np.var([r["net"]["sharpe"] for r in records], ddof=1)) if len(records) > 1 else 0.0
    )
    info: dict[str, Any] = dict(
        config=config,
        checksum=doc["checksum"],
        controls=control,
        override=override,
        selection=frozen,
        trials=trials,
        quality={"IS": quality(study.data, train)},
        warnings=doc["warnings"],
        metrics={"IS": train_metrics},
        optimized=optimize,
    )
    if optimize:
        receipt = dict(
            config=config, checksum=doc["checksum"], selection=digest(frozen), trials=trials
        )
        lock = (
            Path("data") / "locks" / (digest([study.data.key, boundary, study.strategy]) + ".json")
        )
        lock.parent.mkdir(exist_ok=True)
        if replay is None:
            try:
                with lock.open("x", encoding="utf-8") as f:
                    json.dump(receipt, f, sort_keys=True)
            except FileExistsError:
                raise ValueError(
                    "OOS уже открывался. Допустимо воспроизведение зафиксированного опыта"
                ) from None
        elif not lock.exists() or json.loads(lock.read_text(encoding="utf-8")) != receipt:
            raise ValueError("Конфликт зафиксированного выбора")
        test = read(study.data, since=boundary)
        info["quality"]["OOS"] = quality(study.data, test)
        random.seed(study.seed)
        np.random.seed(study.seed)
        runs["OOS"] = simulate(
            study,
            pd.concat([train, test], ignore_index=True),
            params,
            pd.Timestamp(boundary, tz=study.data.tz),
        )
        info["metrics"]["OOS"] = {k: measure(v, study) for k, v in runs["OOS"].items()}
    for period, pair in runs.items():
        for k, r in pair.items():
            info["metrics"][period][k].update(
                adjusted(r.returns.to_numpy(), trials, variance, study.permutations, study.seed)
            )
    info["verdict"] = decide(
        study, train_metrics["net"], info["metrics"].get("OOS", {}).get("net"), control, override
    )
    if replay is not None and digest(info["metrics"]) != digest(replay["metrics"]):
        raise ValueError("Расхождение при воспроизведении результатов")
    return Research(info, runs)
