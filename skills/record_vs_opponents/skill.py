from core.analysis import MATCH_COLUMNS, from_team_view, summarize_results
from core.skills import LEAGUE_PARAM, PERIOD_PARAMS, date_clause, team_param

SORTS = {
    "matches": lambda s: -s["played"],
    "wins": lambda s: -s["wins"],
    "losses": lambda s: -s["losses"],
    "points_per_game": lambda s: -(s["points_per_game"] or 0),
    "worst_points_per_game": lambda s: s["points_per_game"] or 0,
}

PARAMETERS = {
    "type": "object",
    "properties": {
        "team": team_param(),
        **PERIOD_PARAMS,
        "league": LEAGUE_PARAM,
        "sort_by": {"type": "string", "enum": list(SORTS), "description": "Ordering (default matches)."},
        "min_matches": {"type": "integer", "minimum": 1, "description": "Skip opponents met fewer times (default 1)."},
        "limit": {"type": "integer", "minimum": 1, "maximum": 60, "description": "Rows to return (default 25)."},
    },
    "required": ["team"],
}


def run(ctx, team, season=None, start_date=None, end_date=None, league=None, sort_by="matches", min_matches=1, limit=25):
    start, end, period = ctx.date_range(season, start_date, end_date)
    dsql, params = date_clause(start, end)
    if league:
        dsql += " AND league_name = ?"
        params.append(league)
    rows = ctx.query(
        f"SELECT {MATCH_COLUMNS} FROM matches WHERE (HomeTeam = ? OR AwayTeam = ?){dsql}",
        tuple([team, team] + params),
    )
    by_opp = {}
    for r in rows:
        v = from_team_view(r, team)
        by_opp.setdefault(v["opponent"], []).append(v)
    table = []
    for opp, views in by_opp.items():
        s = summarize_results(views)
        if s["played"] >= min_matches:
            table.append({"opponent": opp, **{k: s[k] for k in ("played", "wins", "draws", "losses", "goals_for", "goals_against", "points_per_game")}})
    table.sort(key=lambda s: (SORTS[sort_by](s), s["opponent"]))
    return {"team": team, "period": period, "opponents": len(table), "sort_by": sort_by, "rows": table[:limit]}
