import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import DB_PATH, FIXTURES_TABLE, TABLE_NAME

# A match marked live whose kick-off is older than this is treated as stale
# (the pipeline stopped before it saw the final whistle).
LIVE_WINDOW = timedelta(hours=4)


def get_unique_teams(db_file: str = DB_PATH) -> List[str]:
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()
    query = """
    SELECT DISTINCT HomeTeam FROM matches
    UNION
    SELECT DISTINCT AwayTeam FROM matches
    """
    # Clubs that only appear in fixtures (e.g. newly promoted) are teams too.
    if table_exists(db_file, FIXTURES_TABLE):
        query += f"""
    UNION SELECT DISTINCT HomeTeam FROM {FIXTURES_TABLE}
    UNION SELECT DISTINCT AwayTeam FROM {FIXTURES_TABLE}
    """
    cur.execute(query + " ORDER BY 1;")
    teams = [row[0] for row in cur.fetchall() if row[0]]
    conn.close()
    return teams


def table_exists(db_file: str, table_name: str = TABLE_NAME) -> bool:
    try:
        conn = sqlite3.connect(db_file)
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name = ? LIMIT 1",
            (table_name,),
        )
        exists = cur.fetchone() is not None
        conn.close()
        return exists
    except Exception:
        return False


def head_to_head_scores(
    team1: str,
    team2: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    db_file: str = DB_PATH,
) -> List[Tuple[str, str, str, int, int, str]]:
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()

    query = """
        SELECT Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR
        FROM matches
        WHERE ((HomeTeam = ? AND AwayTeam = ?)
            OR (HomeTeam = ? AND AwayTeam = ?))
    """
    params = [team1, team2, team2, team1]

    if start_date:
        query += " AND Date >= ?"
        params.append(start_date)
    if end_date:
        query += " AND Date <= ?"
        params.append(end_date)

    query += " ORDER BY Date;"

    cur.execute(query, tuple(params))
    results = cur.fetchall()
    conn.close()
    return results


def team_form(team: str, db_file: str = DB_PATH, recent_matches: int = 5) -> List[Tuple[Any, ...]]:
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()
    query = """
    SELECT Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR
    FROM matches
    WHERE HomeTeam = ? OR AwayTeam = ?
    ORDER BY Date DESC
    LIMIT ?
    """
    cur.execute(query, (team, team, recent_matches))
    results = cur.fetchall()
    conn.close()
    return results


def team_record(team: str, db_file: str = DB_PATH) -> Dict[str, Any]:
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()
    query = """
    SELECT HomeTeam, AwayTeam, FTHG, FTAG, FTR FROM matches
    WHERE HomeTeam = ? OR AwayTeam = ?
    """
    cur.execute(query, (team, team))
    rows = cur.fetchall()
    conn.close()

    wins = draws = losses = gf = ga = 0
    for home, away, fthg, ftag, ftr in rows:
        fthg = int(fthg)
        ftag = int(ftag)
        if home == team:
            gf += fthg
            ga += ftag
            if ftr == "H":
                wins += 1
            elif ftr == "A":
                losses += 1
            else:
                draws += 1
        else:
            gf += ftag
            ga += fthg
            if ftr == "A":
                wins += 1
            elif ftr == "H":
                losses += 1
            else:
                draws += 1
    return {
        "team": team,
        "matches": len(rows),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "goals_for": gf,
        "goals_against": ga,
    }


def season_matches(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    league_name: Optional[str] = None,
    db_file: str = DB_PATH,
) -> List[Tuple[str, str, str, int, int, str]]:
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()
    query = """
    SELECT Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR
    FROM matches
    WHERE 1 = 1
    """
    params: List[Any] = []

    if league_name:
        query += " AND league_name = ?"
        params.append(league_name)
    if start_date:
        query += " AND Date >= ?"
        params.append(start_date)
    if end_date:
        query += " AND Date <= ?"
        params.append(end_date)

    query += " ORDER BY Date;"
    cur.execute(query, tuple(params))
    rows = cur.fetchall()
    conn.close()
    return rows


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fixture_rows(
    db_file: str,
    where: str,
    params: List[Any],
    team: Optional[str],
    opponent: Optional[str],
    league_name: Optional[str],
    order: str,
    limit: int,
) -> List[Dict[str, Any]]:
    if not table_exists(db_file, FIXTURES_TABLE):
        return []
    if team:
        where += " AND (HomeTeam = ? OR AwayTeam = ?)"
        params += [team, team]
    if opponent:
        where += " AND (HomeTeam = ? OR AwayTeam = ?)"
        params += [opponent, opponent]
    if league_name:
        where += " AND league_name = ?"
        params.append(league_name)
    conn = sqlite3.connect(db_file)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        f"""
        SELECT Date, kickoff_utc, league_name, season, HomeTeam, AwayTeam, status, FTHG, FTAG, updated_at
        FROM {FIXTURES_TABLE}
        WHERE {where}
        ORDER BY {order}
        LIMIT ?
        """,
        tuple(params) + (limit,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def upcoming_fixtures(
    team: Optional[str] = None,
    opponent: Optional[str] = None,
    league_name: Optional[str] = None,
    limit: int = 5,
    db_file: str = DB_PATH,
    now: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Scheduled matches from now on, soonest first. Empty if the ingestion
    pipeline has never filled the fixtures table."""
    now = now or datetime.now(timezone.utc)
    # Use the kick-off time when known; otherwise fall back to the date.
    where = (
        "status = 'SCHEDULED' AND "
        "((kickoff_utc IS NOT NULL AND kickoff_utc >= ?) OR (kickoff_utc IS NULL AND Date >= ?))"
    )
    params: List[Any] = [_utc_iso(now), now.astimezone(timezone.utc).date().isoformat()]
    return _fixture_rows(db_file, where, params, team, opponent, league_name, "Date, kickoff_utc", limit)


def live_matches(
    team: Optional[str] = None,
    league_name: Optional[str] = None,
    limit: int = 20,
    db_file: str = DB_PATH,
    now: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Matches in progress, with the current score."""
    now = now or datetime.now(timezone.utc)
    where = "status = 'LIVE' AND kickoff_utc >= ? AND kickoff_utc <= ?"
    params: List[Any] = [_utc_iso(now - LIVE_WINDOW), _utc_iso(now)]
    return _fixture_rows(db_file, where, params, team, None, league_name, "kickoff_utc", limit)


def has_fixture_data(db_file: str = DB_PATH) -> bool:
    if not table_exists(db_file, FIXTURES_TABLE):
        return False
    conn = sqlite3.connect(db_file)
    found = conn.execute(f"SELECT 1 FROM {FIXTURES_TABLE} LIMIT 1").fetchone() is not None
    conn.close()
    return found
