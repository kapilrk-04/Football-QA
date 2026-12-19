from core.analysis import venue_clause
from core.skills import LEAGUE_PARAM, PERIOD_PARAMS, VENUE_PARAM, SkillError, date_clause, team_param

ORDER = {
    "recent": "Date DESC",
    "oldest": "Date ASC",
    "most_goals": "(FTHG + FTAG) DESC, Date DESC",
    "biggest_margin": "ABS(FTHG - FTAG) DESC, (FTHG + FTAG) DESC, Date DESC",
}

PARAMETERS = {
    "type": "object",
    "properties": {
        "team": team_param("Only matches involving this team."),
        "opponent": team_param("Only matches against this team (needs team)."),
        "league": LEAGUE_PARAM,
        **PERIOD_PARAMS,
        "venue": VENUE_PARAM,
        "team_result": {"type": "string", "enum": ["win", "draw", "loss"], "description": "Result for `team`."},
        "min_total_goals": {"type": "integer", "minimum": 0},
        "min_margin": {"type": "integer", "minimum": 0, "description": "Minimum goal difference between the sides."},
        "sort": {"type": "string", "enum": list(ORDER), "description": "Ordering (default recent)."},
        "limit": {"type": "integer", "minimum": 1, "maximum": 50, "description": "Matches to return (default 10)."},
    },
}


def run(ctx, team=None, opponent=None, league=None, season=None, start_date=None, end_date=None, venue="all",
        team_result=None, min_total_goals=None, min_margin=None, sort="recent", limit=10):
    if (opponent or team_result or venue != "all") and not team:
        raise SkillError("opponent, team_result and venue need team")
    start, end, period = ctx.date_range(season, start_date, end_date)
    where, params = "1=1", []
    if team:
        vsql, vparams = venue_clause(team, venue)
        where += vsql
        params += vparams
    if opponent:
        where += " AND (HomeTeam = ? OR AwayTeam = ?)"
        params += [opponent, opponent]
    if team_result == "draw":
        where += " AND FTHG = FTAG"
    elif team_result in ("win", "loss"):
        op = ">" if team_result == "win" else "<"
        where += f" AND ((HomeTeam = ? AND FTHG {op} FTAG) OR (AwayTeam = ? AND FTAG {op} FTHG))"
        params += [team, team]
    if league:
        where += " AND league_name = ?"
        params.append(league)
    if min_total_goals is not None:
        where += " AND FTHG + FTAG >= ?"
        params.append(min_total_goals)
    if min_margin is not None:
        where += " AND ABS(FTHG - FTAG) >= ?"
        params.append(min_margin)
    dsql, dparams = date_clause(start, end)
    base = f"FROM matches WHERE {where}{dsql}"
    total = ctx.query(f"SELECT COUNT(*) AS n {base}", tuple(params + dparams))[0]["n"]
    rows = ctx.query(
        f"SELECT Date, league_name, HomeTeam, AwayTeam, FTHG, FTAG, HTHG, HTAG {base} ORDER BY {ORDER[sort]} LIMIT ?",
        tuple(params + dparams + [limit]),
    )
    return {
        "period": period,
        "total_matching": total,
        "returned": len(rows),
        "sort": sort,
        "matches": [
            {
                "date": r["Date"],
                "league": r["league_name"],
                "home": r["HomeTeam"],
                "away": r["AwayTeam"],
                "score": f"{r['FTHG']}-{r['FTAG']}",
                "half_time": f"{r['HTHG']}-{r['HTAG']}" if r["HTHG"] not in (None, "") else None,
            }
            for r in rows
        ],
    }
