"""Append-only registry of regime trials. A trial is written before its result exists."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from pathlib import Path

KEY = "run, asset, tf, instrument, output, derivative, period, label, test"
COLUMNS = KEY.split(", ")


class Journal:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=120)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            f"CREATE TABLE IF NOT EXISTS trial ({KEY}, config TEXT, "
            f"registered TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY ({KEY}, config))"
        )

    def register(self, rows: Iterable[tuple], config: str) -> None:
        marks = ",".join("?" * (len(COLUMNS) + 1))
        with self.db:
            self.db.executemany(
                f"INSERT OR IGNORE INTO trial ({KEY}, config) VALUES ({marks})",
                ((*row, config) for row in rows),
            )

    def registered(self, run: str, asset: str, tf: str, config: str) -> set[tuple]:
        """Keys of one series without run, asset and timeframe."""
        return set(
            self.db.execute(
                "SELECT instrument, output, derivative, period, label, test FROM trial "
                "WHERE run=? AND asset=? AND tf=? AND config=?",
                (run, asset, tf, config),
            )
        )

    def count(self) -> int:
        return int(self.db.execute("SELECT COUNT(*) FROM trial").fetchone()[0])
