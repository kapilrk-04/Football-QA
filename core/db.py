import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import DB_PATH, TABLE_NAME


def get_unique_teams(db_file: str = DB_PATH) -> List[str]:
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()
    query = """
    SELECT DISTINCT HomeTeam FROM matches
    UNION
    SELECT DISTINCT AwayTeam FROM matches
    ORDER BY HomeTeam;
    """
    cur.execute(query)
    teams = [row[0] for row in cur.fetchall()]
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
