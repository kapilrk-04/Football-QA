from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

Row = Union[Tuple[str, str, str, int, int, str], Dict[str, Any]]


def analyze_h2h(rows: Iterable[Row]) -> Dict[str, Any]:
    def get(row: Row, key_or_idx: str) -> Any:
        if isinstance(row, (list, tuple)):
            idx_map = {"Date": 0, "HomeTeam": 1, "AwayTeam": 2, "FTHG": 3, "FTAG": 4, "FTR": 5}
            return row[idx_map[key_or_idx]]
        return row[key_or_idx]

    rows = list(rows)
    n = len(rows)
    if n == 0:
        return {
            "matches": 0,
            "teams": [],
            "draws": 0,
            "per_team": {},
            "per_side": {"home_wins": 0, "away_wins": 0, "home_goals": 0, "away_goals": 0},
            "matches_list": [],
        }

    teams_set = set()
    for r in rows:
        teams_set.add(get(r, "HomeTeam"))
        teams_set.add(get(r, "AwayTeam"))
    teams = sorted(list(teams_set))

    per_team = {
        t: {"wins": 0, "losses": 0, "draws": 0, "goals_for": 0, "goals_against": 0, "goal_diff": 0}
        for t in teams
    }
    home_wins = away_wins = home_goals = away_goals = 0
    draws = 0
    matches_list: List[Dict[str, Any]] = []

    for r in rows:
        date_val = str(get(r, "Date"))
        home = get(r, "HomeTeam")
        away = get(r, "AwayTeam")
        fthg = int(get(r, "FTHG"))
        ftag = int(get(r, "FTAG"))
        ftr = get(r, "FTR")

        home_goals += fthg
        away_goals += ftag
        if ftr == "H":
            home_wins += 1
        elif ftr == "A":
            away_wins += 1
        else:
            draws += 1

        per_team[home]["goals_for"] += fthg
        per_team[home]["goals_against"] += ftag
        per_team[away]["goals_for"] += ftag
        per_team[away]["goals_against"] += fthg

        if ftr == "H":
            per_team[home]["wins"] += 1
            per_team[away]["losses"] += 1
        elif ftr == "A":
            per_team[away]["wins"] += 1
            per_team[home]["losses"] += 1
        else:
            per_team[home]["draws"] += 1
            per_team[away]["draws"] += 1

        matches_list.append(
            {"date": date_val, "home": home, "away": away, "score": f"{fthg}-{ftag}", "result": ftr}
        )

    for t, agg in per_team.items():
        agg["goal_diff"] = agg["goals_for"] - agg["goals_against"]

    return {
        "matches": n,
        "teams": teams,
        "draws": draws,
        "per_team": per_team,
        "per_side": {"home_wins": home_wins, "away_wins": away_wins, "home_goals": home_goals, "away_goals": away_goals},
        "matches_list": matches_list,
    }


def build_season_table(rows: Iterable[Row]) -> Dict[str, Any]:
    def get(row: Row, key_or_idx: str) -> Any:
        if isinstance(row, (list, tuple)):
            idx_map = {"Date": 0, "HomeTeam": 1, "AwayTeam": 2, "FTHG": 3, "FTAG": 4, "FTR": 5}
            return row[idx_map[key_or_idx]]
        return row[key_or_idx]

    rows = list(rows)
    teams_set = set()
    for r in rows:
        teams_set.add(get(r, "HomeTeam"))
        teams_set.add(get(r, "AwayTeam"))
    teams = sorted(list(teams_set))

    table: Dict[str, Dict[str, Any]] = {
        t: {
            "team": t,
            "played": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "goals_for": 0,
            "goals_against": 0,
            "goal_diff": 0,
            "points": 0,
        }
        for t in teams
    }

    for r in rows:
        home = get(r, "HomeTeam")
        away = get(r, "AwayTeam")
        fthg = int(get(r, "FTHG"))
        ftag = int(get(r, "FTAG"))
        ftr = get(r, "FTR")

        table[home]["played"] += 1
        table[away]["played"] += 1
        table[home]["goals_for"] += fthg
        table[home]["goals_against"] += ftag
        table[away]["goals_for"] += ftag
        table[away]["goals_against"] += fthg

        if ftr == "H":
            table[home]["wins"] += 1
            table[away]["losses"] += 1
            table[home]["points"] += 3
        elif ftr == "A":
            table[away]["wins"] += 1
            table[home]["losses"] += 1
            table[away]["points"] += 3
        else:
            table[home]["draws"] += 1
            table[away]["draws"] += 1
            table[home]["points"] += 1
            table[away]["points"] += 1

    for t in teams:
        table[t]["goal_diff"] = table[t]["goals_for"] - table[t]["goals_against"]

    table_list = sorted(
        table.values(),
        key=lambda r: (r["points"], r["goal_diff"], r["goals_for"]),
        reverse=True,
    )
    return {"teams": teams, "table": table_list, "matches": len(rows)}


def build_league_h2h(rows: Iterable[Row], focus_team: Optional[str] = None) -> Dict[str, Any]:
    rows = list(rows)
    if rows and isinstance(rows[0], (list, tuple)) and rows[0] and isinstance(rows[0][0], (list, tuple, dict)):
        flattened = []
        for chunk in rows:
            if isinstance(chunk, (list, tuple)):
                flattened.extend(chunk)
        rows = flattened
    pair_rows: Dict[Tuple[str, str], List[Row]] = {}

    for r in rows:
        home = r[1] if isinstance(r, (list, tuple)) else r["HomeTeam"]
        away = r[2] if isinstance(r, (list, tuple)) else r["AwayTeam"]
        if focus_team and focus_team not in (home, away):
            continue
        key = tuple(sorted([home, away]))
        pair_rows.setdefault(key, []).append(r)

    h2h_list = []
    for (t1, t2), pair in sorted(pair_rows.items(), key=lambda x: x[0]):
        summary = analyze_h2h(pair)
        h2h_list.append(
            {
                "team1": t1,
                "team2": t2,
                "summary": summary,
            }
        )

    return {
        "pairs": len(h2h_list),
        "matches": len(rows),
        "focus_team": focus_team,
        "h2h_list": h2h_list,
    }
