"""Write match records into the SQLite `matches` table the agent already reads.

Only finished matches are written, since the agent's analysis assumes every
row has a score. Writes are upserts keyed on (league, date, home, away), so
replaying the topic, or two sources reporting the same match, never creates
duplicates. A NULL from one source never wipes a value another source wrote.
"""
import logging
import sqlite3
from dataclasses import dataclass
from typing import Iterable

from core.config import TABLE_NAME

from .schema import STAT_COLUMNS, MatchRecord, utc_now_iso
from .teams import TeamResolver

log = logging.getLogger(__name__)

# Columns the pipeline adds to the original CSV-derived table.
LINEAGE_COLUMNS = {
    "season": "TEXT",
    "source": "TEXT",
    "source_match_id": "TEXT",
    "kickoff_utc": "TEXT",
    "updated_at": "TEXT",
}
KEY_COLUMNS = ("league_name", "Date", "HomeTeam", "AwayTeam")


@dataclass
class WriteResult:
    written: int = 0
    skipped_unfinished: int = 0


class SqliteSink:
    def __init__(self, db_path: str, table: str = TABLE_NAME) -> None:
        self.table = table
        self.conn = sqlite3.connect(db_path)
        self.migrate()
        self.teams = TeamResolver.from_db(self.conn, table)
        self._upsert_sql = self._build_upsert()

    def migrate(self) -> None:
        t = self.table
        stat_defs = ", ".join(f'"{c}" {typ}' for c, typ in STAT_COLUMNS.items())
        self.conn.execute(
            f'CREATE TABLE IF NOT EXISTS "{t}" (id INTEGER PRIMARY KEY AUTOINCREMENT, '
            f'"Date" TEXT, "HomeTeam" TEXT, "AwayTeam" TEXT, {stat_defs}, "league_name" TEXT)'
        )
        existing = {row[1] for row in self.conn.execute(f'PRAGMA table_info("{t}")')}
        for col, typ in {**STAT_COLUMNS, **LINEAGE_COLUMNS}.items():
            if col not in existing:
                self.conn.execute(f'ALTER TABLE "{t}" ADD COLUMN "{col}" {typ}')
        cols = ", ".join(f'"{c}"' for c in KEY_COLUMNS)
        self.conn.execute(f'CREATE UNIQUE INDEX IF NOT EXISTS "ux_{t}_fixture" ON "{t}" ({cols})')
        self.conn.commit()

    def _build_upsert(self) -> str:
        stat_cols = list(STAT_COLUMNS)
        cols = list(KEY_COLUMNS) + stat_cols + list(LINEAGE_COLUMNS)
        col_sql = ", ".join(f'"{c}"' for c in cols)
        placeholders = ", ".join(f":{c}" for c in cols)
        updates = [f'"{c}" = COALESCE(excluded."{c}", "{self.table}"."{c}")' for c in stat_cols]
        updates += [f'"{c}" = COALESCE(excluded."{c}", "{self.table}"."{c}")' for c in LINEAGE_COLUMNS]
        return (
            f'INSERT INTO "{self.table}" ({col_sql}) VALUES ({placeholders}) '
            f'ON CONFLICT({", ".join(KEY_COLUMNS)}) DO UPDATE SET {", ".join(updates)}'
        )

    def _row(self, rec: MatchRecord) -> dict:
        row = {c: rec.stats.get(c) for c in STAT_COLUMNS}
        row.update(
            league_name=rec.league,
            Date=rec.date,
            HomeTeam=self.teams.resolve(rec.league, rec.home_team, *rec.home_team_alt),
            AwayTeam=self.teams.resolve(rec.league, rec.away_team, *rec.away_team_alt),
            season=rec.season,
            source=rec.source,
            source_match_id=rec.source_match_id,
            kickoff_utc=rec.kickoff_utc,
            updated_at=utc_now_iso(),
        )
        return row

    def write(self, records: Iterable[MatchRecord]) -> WriteResult:
        """Upsert a batch in one transaction; raises (and rolls back) on DB errors."""
        result = WriteResult()
        rows = []
        for rec in records:
            if rec.status != "FINISHED":
                result.skipped_unfinished += 1
                continue
            rows.append(self._row(rec))
        with self.conn:
            self.conn.executemany(self._upsert_sql, rows)
        result.written = len(rows)
        return result

    def close(self) -> None:
        self.conn.close()
