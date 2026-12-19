from core.analysis import MATCH_COLUMNS, from_team_view, summarize_results
from core.skills import LEAGUE_PARAM, PERIOD_PARAMS, VENUE_PARAM, date_clause, team_param

PARAMETERS = {
    "type": "object",
    "properties": {
        "team1": team_param(),
        "team2": team_param("The other team."),
        **PERIOD_PARAMS,
        "venue": VENUE_PARAM,
        "league": LEAGUE_PARAM,
        "last_n": {"type": "integer", "minimum": 0, "maximum": 50, "description": "How many recent meetings to list (default 10)."},
    },
    "required": ["team1", "team2"],
}


def run(ctx, team1, team2, season=None, start_date=None, end_date=None, venue="all", league=None, last_n=10):
    start, end, period = ctx.date_range(season, start_date, end_date)
    if venue == "home":
        where, params = "HomeTeam = ? AND AwayTeam = ?", [team1, team2]
    elif venue == "away":
        where, params = "HomeTeam = ? AND AwayTeam = ?", [team2, team1]
    else:
        where, params = "((HomeTeam = ? AND AwayTeam = ?) OR (HomeTeam = ? AND AwayTeam = ?))", [team1, team2, team2, team1]
    dsql, dparams = date_clause(start, end)
    if league:
        dsql += " AND league_name = ?"
        dparams.append(league)
    rows = ctx.query(f"SELECT {MATCH_COLUMNS} FROM matches WHERE {where}{dsql} ORDER BY Date DESC", tuple(params + dparams))
    views = [from_team_view(r, team1) for r in rows]
    summary = summarize_results(views)
    return {
        "team1": team1,
        "team2": team2,
        "period": period,
        "venue": venue,
        "meetings": summary["played"],
        "team1_wins": summary["wins"],
        "team2_wins": summary["losses"],
        "draws": summary["draws"],
        "team1_goals": summary["goals_for"],
        "team2_goals": summary["goals_against"],
        "recent_meetings": [
            {"date": r["Date"], "home": r["HomeTeam"], "away": r["AwayTeam"], "score": f"{r['FTHG']}-{r['FTAG']}"}
            for r in rows[:last_n]
        ],
    }
