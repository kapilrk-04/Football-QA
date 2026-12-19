"""Map each source's team names onto the names already in the DB.

The agent looks teams up by name, so "Manchester United FC" (football-data.org)
and "Man United" (the DB) must end up as the same string. Resolution order:
explicit alias -> exact match after normalization -> conservative fuzzy match.
A name that matches nothing (e.g. a newly promoted club) is kept, tidied up.
"""
import logging
import re
import sqlite3
import unicodedata
from typing import Dict, Iterable, List, Optional, Set

try:
    from rapidfuzz import fuzz, process
except ImportError:  # pragma: no cover
    process = None

log = logging.getLogger(__name__)

# Club-form tokens that carry no identity ("FC", "Calcio", "1. FSV"...).
_FILLER = {
    "fc", "afc", "cf", "cfc", "sc", "ac", "acf", "as", "ss", "ssc", "us", "ud", "cd", "rcd", "rc",
    "ca", "sd", "bc", "vfb", "vfl", "tsg", "sv", "fsv", "bsc", "ogc", "losc", "osc", "aj", "sco",
    "calcio", "club", "de", "the",
}

# Normalized source name -> DB name. Only names the generic rules cannot get.
ALIASES: Dict[str, str] = {
    # Premier League
    "manchester united": "Man United",
    "man utd": "Man United",
    "manchester city": "Man City",
    "tottenham hotspur": "Tottenham",
    "spurs": "Tottenham",
    "wolverhampton wanderers": "Wolves",
    "wolverhampton": "Wolves",
    "nottingham forest": "Nott'm Forest",
    "nottingham": "Nott'm Forest",
    "brighton hove albion": "Brighton",
    "brighton and hove albion": "Brighton",
    "brighton hove": "Brighton",
    "west bromwich albion": "West Brom",
    "sheffield utd": "Sheffield United",
    "newcastle united": "Newcastle",
    "west ham united": "West Ham",
    "leeds united": "Leeds",
    # La Liga
    "athletic club": "Ath Bilbao",
    "athletic bilbao": "Ath Bilbao",
    "atletico madrid": "Ath Madrid",
    "real betis": "Betis",
    "real betis balompie": "Betis",
    "celta vigo": "Celta",
    "celta de vigo": "Celta",
    "espanyol": "Espanol",
    "espanyol barcelona": "Espanol",
    "real sociedad": "Sociedad",
    "real sociedad futbol": "Sociedad",
    "rayo vallecano": "Vallecano",
    "rayo vallecano madrid": "Vallecano",
    "deportivo alaves": "Alaves",
    "real valladolid": "Valladolid",
    "real oviedo": "Oviedo",
    "real mallorca": "Mallorca",
    "racing santander": "Santander",
    "deportivo la coruna": "La Coruna",
    # Serie A
    "internazionale": "Inter",
    "internazionale milano": "Inter",
    "inter milan": "Inter",
    "hellas verona": "Verona",
    # Bundesliga
    "bayern munchen": "Bayern Munich",
    "borussia dortmund": "Dortmund",
    "bayer leverkusen": "Leverkusen",
    "eintracht frankfurt": "Ein Frankfurt",
    "borussia monchengladbach": "M'gladbach",
    "borussia m gladbach": "M'gladbach",
    "monchengladbach": "M'gladbach",
    "gladbach": "M'gladbach",
    "cologne": "FC Koln",
    "hamburger": "Hamburg",
    # Ligue 1
    "paris saint germain": "Paris SG",
    "psg": "Paris SG",
    "olympique marseille": "Marseille",
    "olympique lyonnais": "Lyon",
    "saint etienne": "St Etienne",
    "stade rennais": "Rennes",
    "stade brestois": "Brest",
    "strasbourg alsace": "Strasbourg",
    "stade reims": "Reims",
}


# Trailing words that some sources add and the DB usually omits
# ("Leicester City" -> "Leicester", "Newcastle United" -> "Newcastle").
_SUFFIXES = {"city", "town", "united", "county", "albion", "rovers", "wanderers", "athletic"}


def normalize(name: str) -> str:
    """'1. FC Köln' -> 'koln', 'Brighton & Hove Albion FC' -> 'brighton hove albion'."""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    tokens = [t for t in text.split() if t not in _FILLER and not t.isdigit()]
    return " ".join(tokens)


def _without_suffix(key: str) -> str:
    tokens = key.split()
    while len(tokens) > 1 and tokens[-1] in _SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


_ALIASES = {normalize(k): v for k, v in ALIASES.items()}


class TeamResolver:
    def __init__(self, known_by_league: Optional[Dict[str, Iterable[str]]] = None, fuzzy_cutoff: int = 90):
        self.fuzzy_cutoff = fuzzy_cutoff
        self._known: Dict[Optional[str], Dict[str, str]] = {None: {}}
        self._warned: Set[str] = set()
        for league, names in (known_by_league or {}).items():
            for n in names:
                self.add_known(league, n)

    @classmethod
    def from_db(cls, conn: sqlite3.Connection, table: str = "matches") -> "TeamResolver":
        known: Dict[str, List[str]] = {}
        try:
            rows = conn.execute(
                f'SELECT DISTINCT league_name, HomeTeam FROM "{table}" '
                f'UNION SELECT DISTINCT league_name, AwayTeam FROM "{table}"'
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []
        for league, team in rows:
            if team:
                known.setdefault(league, []).append(team)
        return cls(known)

    def add_known(self, league: Optional[str], name: str) -> None:
        key = normalize(name)
        self._known.setdefault(league, {}).setdefault(key, name)
        self._known[None].setdefault(key, name)

    def resolve(self, league: str, *names: str) -> str:
        """Return the DB name for a team given every name the source offers."""
        candidates = [n for n in names if n]
        if not candidates:
            raise ValueError("no team name given")
        league_known = self._known.get(league, {})
        normalized = [normalize(n) for n in candidates]

        for key in normalized:
            if key in _ALIASES:
                return _ALIASES[key]
        for keys in (normalized, [_without_suffix(k) for k in normalized]):
            for pool in (league_known, self._known[None]):
                for key in keys:
                    if key in pool:
                        return pool[key]
        if process is not None:
            for pool in (league_known, self._known[None]):
                if not pool:
                    continue
                for key in normalized:
                    if not key:
                        continue
                    match = process.extractOne(key, list(pool), scorer=fuzz.ratio, score_cutoff=self.fuzzy_cutoff)
                    if match:
                        return pool[match[0]]

        # Unknown team: prefer the source's short name, then the full one.
        chosen = candidates[1] if len(candidates) > 1 and len(candidates[1]) > 3 else candidates[0]
        if chosen not in self._warned:
            self._warned.add(chosen)
            log.warning("team %r (%s) not in DB; storing as-is. Add an alias in pipeline/teams.py if this is a known club.", chosen, league)
        self.add_known(league, chosen)
        return chosen
