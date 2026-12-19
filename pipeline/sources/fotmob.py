"""FotMob (experimental).

FotMob has no public API; this reads the JSON endpoints its website uses.
They are undocumented, change without notice, and FotMob's terms do not grant
reuse of the data. FotMob has also started rejecting requests that lack a
signed header its web app generates; this adapter does not try to get around
that, so expect HTTP 401/403 unless FotMob relaxes it. Use it for personal
experiments; prefer football-data-org or football-data-co-uk for anything else.
"""
import logging
import re
from typing import Any, Dict, Iterator, Optional

from ..config import parse_season
from ..schema import MatchRecord
from .base import Source, SourceError, to_int

log = logging.getLogger(__name__)

BASE_URL = "https://www.fotmob.com/api"

# FotMob stat keys (lowercased, underscores removed) -> DB columns (home, away).
DETAIL_STATS = {
    "totalshots": ("HS", "AS"),
    "shotsontarget": ("HST", "AST"),
    "corners": ("HC", "AC"),
    "fouls": ("HF", "AF"),
    "yellowcards": ("HY", "AY"),
    "redcards": ("HR", "AR"),
}


def _score(score_str: Optional[str]) -> tuple:
    m = re.match(r"\s*(\d+)\s*-\s*(\d+)", score_str or "")
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def _status(status: Dict[str, Any]) -> str:
    reason = ((status.get("reason") or {}).get("short") or "").upper()
    if status.get("cancelled"):
        return "POSTPONED" if reason in ("PP", "POSTP", "PPD") else "CANCELLED"
    if status.get("finished"):
        return "FINISHED"
    if status.get("started"):
        return "LIVE"
    return "SCHEDULED"


class FotMobSource(Source):
    name = "fotmob"
    league_ids = {
        "premier-league": 47,
        "la-liga": 87,
        "serie-a": 55,
        "bundesliga": 54,
        "ligue-1": 53,
    }

    def __init__(self, with_details: bool = False, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.with_details = with_details
        self._detail_cache: Dict[str, Dict[str, Any]] = {}

    def fetch(self, league: str, season: str) -> Iterator[MatchRecord]:
        start = parse_season(season)
        resp = self._get(
            f"{BASE_URL}/leagues",
            params={"id": self.league_ids[league], "season": f"{start}/{start + 1}"},
        )
        for record in self.parse_league(resp.json(), league, season):
            if self.with_details and record.status == "FINISHED":
                record.stats.update(self._details(record.source_match_id))
            yield record

    def parse_league(self, payload: Dict[str, Any], league: str, season: str) -> Iterator[MatchRecord]:
        block = payload.get("fixtures") or payload.get("matches") or {}
        for m in block.get("allMatches", []):
            home, away, status = m.get("home") or {}, m.get("away") or {}, m.get("status") or {}
            utc = status.get("utcTime") or ""
            if not m.get("id") or not utc or not home.get("name") or not away.get("name"):
                continue
            fthg, ftag = _score(status.get("scoreStr"))
            if fthg is None:
                fthg, ftag = to_int(home.get("score")), to_int(away.get("score"))
            state = _status(status)
            stats = {"FTHG": fthg, "FTAG": ftag} if state in ("FINISHED", "LIVE") else {}
            yield MatchRecord(
                source=self.name,
                source_match_id=str(m["id"]),
                league=league,
                season=season,
                date=utc[:10],
                kickoff_utc=utc,
                status=state,
                home_team=home["name"],
                away_team=away["name"],
                home_team_alt=[n for n in (home.get("shortName"),) if n],
                away_team_alt=[n for n in (away.get("shortName"),) if n],
                stats={k: v for k, v in stats.items() if v is not None},
            )

    def _details(self, match_id: str) -> Dict[str, Any]:
        if match_id in self._detail_cache:
            return self._detail_cache[match_id]
        try:
            payload = self._get(f"{BASE_URL}/matchDetails", params={"matchId": match_id}).json()
        except SourceError as exc:
            log.warning("fotmob: no details for match %s: %s", match_id, exc)
            return {}
        stats = self.parse_details(payload)
        self._detail_cache[match_id] = stats
        return stats

    @staticmethod
    def parse_details(payload: Dict[str, Any]) -> Dict[str, Any]:
        content = payload.get("content") or {}
        out: Dict[str, Any] = {}
        periods = ((content.get("stats") or {}).get("Periods") or {}).get("All") or {}
        for group in periods.get("stats") or []:
            for item in group.get("stats") or []:
                key = str(item.get("key") or "").lower().replace("_", "")
                values = item.get("stats") or []
                if key in DETAIL_STATS and len(values) == 2:
                    home_col, away_col = DETAIL_STATS[key]
                    out.setdefault(home_col, to_int(values[0]))
                    out.setdefault(away_col, to_int(values[1]))
        referee = (((content.get("matchFacts") or {}).get("infoBox") or {}).get("Referee") or {}).get("text")
        if referee:
            out["Referee"] = referee
        return {k: v for k, v in out.items() if v is not None}
