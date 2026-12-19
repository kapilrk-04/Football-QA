"""football-data.org v4 REST API (official, free tier).

Free tier: top-5 leagues + a few more, fixtures, live status and scores,
10 requests/minute. No shots/cards on the free tier. Needs a free token from
https://www.football-data.org/client/register in FOOTBALL_DATA_ORG_TOKEN.
"""
from typing import Any, Dict, Iterator, Optional

from ..config import load_secret, parse_season
from ..schema import MatchRecord
from .base import Source, SourceError

BASE_URL = "https://api.football-data.org/v4"

STATUS_MAP = {
    "SCHEDULED": "SCHEDULED",
    "TIMED": "SCHEDULED",
    "IN_PLAY": "LIVE",
    "PAUSED": "LIVE",
    "LIVE": "LIVE",
    "FINISHED": "FINISHED",
    "AWARDED": "FINISHED",
    "POSTPONED": "POSTPONED",
    "SUSPENDED": "POSTPONED",
    "CANCELLED": "CANCELLED",
}


class FootballDataOrgSource(Source):
    name = "football-data-org"
    league_ids = {
        "premier-league": "PL",
        "la-liga": "PD",
        "serie-a": "SA",
        "bundesliga": "BL1",
        "ligue-1": "FL1",
    }

    def __init__(self, token: Optional[str] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.token = token or load_secret("FOOTBALL_DATA_ORG_TOKEN")

    def fetch(self, league: str, season: str) -> Iterator[MatchRecord]:
        if not self.token:
            raise SourceError(
                "football-data-org needs FOOTBALL_DATA_ORG_TOKEN (env var or config.json); "
                "register for a free token at football-data.org"
            )
        code = self.league_ids[league]
        resp = self._get(
            f"{BASE_URL}/competitions/{code}/matches",
            params={"season": parse_season(season)},
            headers={"X-Auth-Token": self.token},
        )
        yield from self.parse_matches(resp.json(), league, season)

    def parse_matches(self, payload: Dict[str, Any], league: str, season: str) -> Iterator[MatchRecord]:
        for m in payload.get("matches", []):
            utc = m.get("utcDate") or ""
            home, away = m.get("homeTeam") or {}, m.get("awayTeam") or {}
            if not utc or not home.get("name") or not away.get("name"):
                continue  # e.g. knockout slots whose teams are not known yet
            score = m.get("score") or {}
            full, half = score.get("fullTime") or {}, score.get("halfTime") or {}
            stats: Dict[str, Any] = {
                "FTHG": full.get("home"),
                "FTAG": full.get("away"),
                "HTHG": half.get("home"),
                "HTAG": half.get("away"),
            }
            referee = next(
                (r.get("name") for r in m.get("referees") or [] if r.get("type") == "REFEREE"), None
            )
            if referee:
                stats["Referee"] = referee
            yield MatchRecord(
                source=self.name,
                source_match_id=str(m["id"]),
                league=league,
                season=season,
                date=utc[:10],
                kickoff_utc=utc,
                status=STATUS_MAP.get(m.get("status", ""), "SCHEDULED"),
                home_team=home["name"],
                away_team=away["name"],
                home_team_alt=[n for n in (home.get("shortName"), home.get("tla")) if n],
                away_team_alt=[n for n in (away.get("shortName"), away.get("tla")) if n],
                stats={k: v for k, v in stats.items() if v is not None},
            )
