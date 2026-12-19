from core.analysis import from_team_view, summarize_results
from core.skills import END_DATE_PARAM, LEAGUES, PERIOD_PARAMS, SkillError, date_clause

PARAMETERS = {
    "type": "object",
    "properties": {
        "league": {"type": "string", "enum": LEAGUES, "description": "League."},
        **PERIOD_PARAMS,
        "as_of_date": {**END_DATE_PARAM, "description": "Table as it stood on this date (within the season)."},
        "venue": {"type": "string", "enum": ["all", "home", "away"], "description": "Home-only or away-only table."},
        "top_n": {"type": "integer", "minimum": 1, "maximum": 24, "description": "Rows to return (default all)."},
    },
    "required": ["league"],
}


def run(ctx, league, season=None, start_date=None, end_date=None, as_of_date=None, venue="all", top_n=24):
    if not season and not start_date and not end_date:
        season = ctx.latest_season(league)
        if as_of_date:
            y, m = int(as_of_date[:4]), int(as_of_date[5:7])
            start_year = y if m >= 7 else y - 1
            season = f"{start_year}-{start_year + 1}"
    start, end, period = ctx.date_range(season, start_date, end_date)
    if as_of_date:
        end = min(end, as_of_date) if end else as_of_date
        period += f", as of {as_of_date}"
    dsql, params = date_clause(start, end)
    rows = ctx.query(
        f"SELECT Date, HomeTeam, AwayTeam, FTHG, FTAG FROM matches WHERE league_name = ?{dsql}",
        tuple([league] + params),
    )
    if not rows:
        raise SkillError(f"no {league} matches for {period}")
    teams = sorted({r["HomeTeam"] for r in rows} | {r["AwayTeam"] for r in rows})
    table = []
    for team in teams:
        views = [
            from_team_view(r, team)
            for r in rows
            if (venue in ("all", "home") and r["HomeTeam"] == team) or (venue in ("all", "away") and r["AwayTeam"] == team)
        ]
        s = summarize_results(views)
        table.append({k: s[k] for k in ("played", "wins", "draws", "losses", "goals_for", "goals_against", "goal_diff", "points")} | {"team": team})
    table.sort(key=lambda t: (-t["points"], -t["goal_diff"], -t["goals_for"], t["team"]))
    for i, row in enumerate(table, 1):
        row["position"] = i
    return {"league": league, "period": period, "venue": venue, "matches": len(rows), "table": table[:top_n]}
