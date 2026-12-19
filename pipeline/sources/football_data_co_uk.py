"""football-data.co.uk season CSVs.

This is the upstream of the CSVs the DB was originally built from, so it has
every column of the `matches` table (shots, corners, cards, referee...).
Updated a few times a week during the season; results only, no fixtures.
No key required.
"""
import csv
import io
from datetime import datetime
from typing import Iterator, Optional

from ..config import parse_season
from ..schema import STAT_COLUMNS, MatchRecord
from .base import Source, to_int

BASE_URL = "https://www.football-data.co.uk/mmz4281/{code}/{div}.csv"

_TEXT_COLUMNS = {"FTR", "HTR", "Referee"}


def season_code(season: str) -> str:
    start = parse_season(season)
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def _parse_date(value: str) -> Optional[str]:
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(value.strip(), fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _decode(content: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


class FootballDataCoUkSource(Source):
    name = "football-data-co-uk"
    league_ids = {
        "premier-league": "E0",
        "la-liga": "SP1",
        "serie-a": "I1",
        "bundesliga": "D1",
        "ligue-1": "F1",
    }

    def fetch(self, league: str, season: str) -> Iterator[MatchRecord]:
        div = self.league_ids[league]
        url = BASE_URL.format(code=season_code(season), div=div)
        resp = self._get(url)
        yield from self.parse_csv(_decode(resp.content), league, season)

    def parse_csv(self, text: str, league: str, season: str) -> Iterator[MatchRecord]:
        div = self.league_ids[league]
        for row in csv.DictReader(io.StringIO(text)):
            row = {(k or "").strip(): (v or "").strip() for k, v in row.items()}
            home, away = row.get("HomeTeam"), row.get("AwayTeam")
            match_date = _parse_date(row.get("Date", ""))
            if not home or not away or not match_date:
                continue
            stats = {}
            for col in STAT_COLUMNS:
                value = row.get(col)
                if value in (None, ""):
                    continue
                stats[col] = value if col in _TEXT_COLUMNS else to_int(value)
            stats = {k: v for k, v in stats.items() if v is not None}
            if stats.get("FTHG") is None or stats.get("FTAG") is None:
                continue  # row for a match not played yet
            kickoff = None
            if row.get("Time"):
                kickoff = f"{match_date}T{row['Time']}:00"  # UK local time, as published
            yield MatchRecord(
                source=self.name,
                source_match_id=f"{div}:{match_date}:{home}:{away}",
                league=league,
                season=season,
                date=match_date,
                kickoff_utc=kickoff,
                status="FINISHED",
                home_team=home,
                away_team=away,
                stats=stats,
            )
