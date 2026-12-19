from core.analysis import MATCH_COLUMNS, from_team_view, summarize_results, venue_clause
from core.skills import LEAGUE_PARAM, PERIOD_PARAMS, VENUE_PARAM, date_clause, team_param

PARAMETERS = {
    "type": "object",
    "properties": {"team": team_param(), **PERIOD_PARAMS, "venue": VENUE_PARAM, "league": LEAGUE_PARAM},
    "required": ["team"],
}


def run(ctx, team, season=None, start_date=None, end_date=None, venue="all", league=None):
    start, end, period = ctx.date_range(season, start_date, end_date)
    vsql, params = venue_clause(team, venue)
    dsql, dparams = date_clause(start, end)
    if league:
        dsql += " AND league_name = ?"
        dparams.append(league)
    rows = ctx.query(f"SELECT {MATCH_COLUMNS} FROM matches WHERE 1=1{vsql}{dsql} ORDER BY Date", tuple(params + dparams))
    out = {"team": team, "period": period, "venue": venue, **summarize_results(from_team_view(r, team) for r in rows)}
    if rows:
        out["first_match"], out["last_match"] = rows[0]["Date"], rows[-1]["Date"]
    return out
