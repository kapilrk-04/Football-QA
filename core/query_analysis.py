import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

try:
    from rapidfuzz import process as rf_process
    from rapidfuzz import fuzz as rf_fuzz
    RAPIDFUZZ_AVAILABLE = True
except Exception:
    RAPIDFUZZ_AVAILABLE = False


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


def extract_years(query: str) -> List[int]:
    return sorted({int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", query)})


def years_to_date_range(years: Sequence[int]) -> Tuple[Optional[str], Optional[str]]:
    if not years:
        return None, None
    start_year = min(years)
    end_year = max(years)
    start_date = f"{start_year:04d}-01-01"
    end_date = f"{end_year:04d}-12-31"
    return start_date, end_date


def extract_teams(query: str, teams: Sequence[str], max_matches: int = 3, score_cutoff: int = 85) -> List[str]:
    normalized_query = _normalize_text(query)
    direct_matches = []
    for team in sorted(teams, key=len, reverse=True):
        if _normalize_text(team) in normalized_query:
            direct_matches.append(team)
    if direct_matches:
        return direct_matches[:max_matches]

    if RAPIDFUZZ_AVAILABLE and teams:
        matches = rf_process.extract(
            query, teams, scorer=rf_fuzz.WRatio, score_cutoff=score_cutoff, limit=max_matches
        )
        return [m[0] for m in matches]

    try:
        import difflib

        return difflib.get_close_matches(query, teams, n=max_matches, cutoff=0.6)
    except Exception:
        return []


@dataclass
class QueryContext:
    teams: List[str]
    years: List[int]
    start_date: Optional[str]
    end_date: Optional[str]


def analyze_query(user_query: str, teams: Sequence[str]) -> QueryContext:
    detected_teams = extract_teams(user_query, teams)
    detected_years = extract_years(user_query)
    start_date, end_date = years_to_date_range(detected_years)
    return QueryContext(
        teams=detected_teams,
        years=detected_years,
        start_date=start_date,
        end_date=end_date,
    )


def infer_league_from_query(user_query: str) -> Optional[str]:
    q = user_query.lower()
    aliases = {
        "premier league": "premier-league",
        "epl": "premier-league",
        "england": "premier-league",
        "la liga": "la-liga",
        "laliga": "la-liga",
        "spain": "la-liga",
        "serie a": "serie-a",
        "italy": "serie-a",
        "bundesliga": "bundesliga",
        "germany": "bundesliga",
        "ligue 1": "ligue-1",
        "ligue1": "ligue-1",
        "france": "ligue-1",
    }
    for key, val in aliases.items():
        if key in q:
            return val
    return None
