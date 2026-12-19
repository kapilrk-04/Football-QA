"""Write match records into SQLite.

- `matches` (the table the agent's history queries read): finished matches
  only, since the analysis assumes every row has a score. Upserts are keyed
  on (league, date, home, away), and a NULL from one source never wipes a
  value another source wrote.
- `fixtures`: the latest known state of every match, whatever its status
  (scheduled, live, finished, postponed, cancelled). Keyed on (league,
  season, home, away): in a league season each pairing happens once, so a
  rescheduled match moves instead of leaving a stale row behind, and two
  sources reporting the same match share one row.

Replaying the topic never creates duplicates in either table.
"""
import logging
import sqlite3
from dataclasses import dataclass
from typing import Iterable

from core.config import FIXTURES_TABLE, TABLE_NAME

from .schema import STAT_COLUMNS, MatchRecord, utc_now_iso
from core.teams import TeamResolver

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

FIXTURE_KEY = ("league_name", "season", "HomeTeam", "AwayTeam")
FIXTURE_COLUMNS = FIXTURE_KEY + (
    "Date", "kickoff_utc", "status", "FTHG", "FTAG", "source", "source_match_id", "fetched_at", "updated_at",
)


@dataclass
class WriteResult:
    written: int = 0
    skipped_unfinished: int = 0
    fixtures: int = 0


class SqliteSink:
    def __init__(self, db_path: str, table: str = TABLE_NAME) -> None:
        self.table = table
        self.conn = sqlite3.connect(db_path, timeout=30)
        # WAL lets the web app keep reading while the consumer writes.
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.migrate()
        self.teams = TeamResolver.from_db(self.conn, (table, FIXTURES_TABLE))
        self._upsert_sql = self._build_upsert()
        self._fixture_sql = self._build_fixture_upsert()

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
        self.conn.execute(
            f'CREATE TABLE IF NOT EXISTS {FIXTURES_TABLE} ('
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "league_name TEXT NOT NULL, season TEXT NOT NULL, HomeTeam TEXT NOT NULL, AwayTeam TEXT NOT NULL, "
            "Date TEXT NOT NULL, kickoff_utc TEXT, status TEXT NOT NULL, FTHG INTEGER, FTAG INTEGER, "
            "source TEXT, source_match_id TEXT, fetched_at TEXT, updated_at TEXT, "
            f"UNIQUE ({', '.join(FIXTURE_KEY)}))"
        )
        self.conn.execute(
            f"CREATE INDEX IF NOT EXISTS ix_{FIXTURES_TABLE}_status_kickoff ON {FIXTURES_TABLE} (status, kickoff_utc)"
        )
        self.conn.execute(f"CREATE INDEX IF NOT EXISTS ix_{FIXTURES_TABLE}_date ON {FIXTURES_TABLE} (Date)")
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

    def _build_fixture_upsert(self) -> str:
        f = FIXTURES_TABLE
        cols = ", ".join(FIXTURE_COLUMNS)
        placeholders = ", ".join(f":{c}" for c in FIXTURE_COLUMNS)
        return (
            f"INSERT INTO {f} ({cols}) VALUES ({placeholders}) "
            f"ON CONFLICT({', '.join(FIXTURE_KEY)}) DO UPDATE SET "
            "Date = excluded.Date, "
            f"kickoff_utc = COALESCE(excluded.kickoff_utc, {f}.kickoff_utc), "
            "status = excluded.status, FTHG = excluded.FTHG, FTAG = excluded.FTAG, "
            "source = excluded.source, source_match_id = excluded.source_match_id, "
            "fetched_at = excluded.fetched_at, updated_at = excluded.updated_at "
            # Newest fetch wins, so a replayed old message cannot roll a match
            # back; and a finished match never goes back to scheduled or live
            # because one source lags another.
            f"WHERE excluded.fetched_at >= {f}.fetched_at "
            f"AND NOT ({f}.status = 'FINISHED' AND excluded.status IN ('SCHEDULED', 'LIVE'))"
        )

    def _fixture_row(self, rec: MatchRecord, home: str, away: str) -> dict:
        scored = rec.status in ("LIVE", "FINISHED")
        return {
            "league_name": rec.league,
            "season": rec.season,
            "HomeTeam": home,
            "AwayTeam": away,
            "Date": rec.date,
            "kickoff_utc": rec.kickoff_utc,
            "status": rec.status,
            "FTHG": rec.stats.get("FTHG") if scored else None,
            "FTAG": rec.stats.get("FTAG") if scored else None,
            "source": rec.source,
            "source_match_id": rec.source_match_id,
            "fetched_at": rec.fetched_at,
            "updated_at": utc_now_iso(),
        }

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
        rows, fixture_rows = [], []
        for rec in records:
            row = self._row(rec)
            fixture_rows.append(self._fixture_row(rec, row["HomeTeam"], row["AwayTeam"]))
            if rec.status == "FINISHED":
                rows.append(row)
            else:
                result.skipped_unfinished += 1
        with self.conn:
            self.conn.executemany(self._upsert_sql, rows)
            self.conn.executemany(self._fixture_sql, fixture_rows)
        result.written = len(rows)
        result.fixtures = len(fixture_rows)
        return result

    def close(self) -> None:
        self.conn.close()
