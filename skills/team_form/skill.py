from core.analysis import MATCH_COLUMNS, from_team_view, summarize_results, venue_clause
from core.skills import END_DATE_PARAM, VENUE_PARAM, team_param

PARAMETERS = {
    "type": "object",
    "properties": {
        "team": team_param(),
        "last_n": {"type": "integer", "minimum": 1, "maximum": 38, "description": "Number of matches (default 5)."},
        "venue": VENUE_PARAM,
        "end_date": {**END_DATE_PARAM, "description": "Form as of this date, YYYY-MM-DD (default: latest)."},
    },
    "required": ["team"],
}


def run(ctx, team, last_n=5, venue="all", end_date=None):
    vsql, params = venue_clause(team, venue)
    if end_date:
        vsql += " AND Date <= ?"
        params.append(end_date)
    rows = ctx.query(f"SELECT {MATCH_COLUMNS} FROM matches WHERE 1=1{vsql} ORDER BY Date DESC LIMIT ?", tuple(params + [last_n]))
    views = [from_team_view(r, team) for r in rows]
    return {
        "team": team,
        "venue": venue,
        "form": "".join(v["result"] for v in views),
        "summary": summarize_results(views),
        "matches": views,
    }
