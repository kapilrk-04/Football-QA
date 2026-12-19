"""Copy this folder to skills/<name>/, rename `name` in SKILL.md, and fill in."""
from core.skills import LEAGUE_PARAM, PERIOD_PARAMS, date_clause, team_param

# JSON schema for the arguments. Parameters built with team_param() are mapped
# onto DB team names before run() is called; an unknown team becomes an error
# the model sees, with suggestions.
PARAMETERS = {
    "type": "object",
    "properties": {"team": team_param(), "league": LEAGUE_PARAM, **PERIOD_PARAMS},
    "required": ["team"],
}


def run(ctx, team, league=None, season=None, start_date=None, end_date=None):
    """Return a JSON-serializable dict. Raise core.skills.SkillError for
    problems the model should fix (bad combination of arguments, no data)."""
    start, end, period = ctx.date_range(season, start_date, end_date)
    dsql, params = date_clause(start, end)
    rows = ctx.query(
        f"SELECT COUNT(*) AS n FROM matches WHERE (HomeTeam = ? OR AwayTeam = ?){dsql}",
        tuple([team, team] + params),
    )
    return {"team": team, "period": period, "matches": rows[0]["n"]}
