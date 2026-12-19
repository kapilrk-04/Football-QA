from core.config import FIXTURES_TABLE
from core.db import upcoming_fixtures
from core.skills import LEAGUE_PARAM, SkillError, team_param

PARAMETERS = {
    "type": "object",
    "properties": {
        "team": team_param("Only this team's fixtures."),
        "opponent": team_param("Only fixtures against this team (with team)."),
        "league": LEAGUE_PARAM,
        "limit": {"type": "integer", "minimum": 1, "maximum": 30, "description": "Fixtures to return (default 5)."},
    },
}


def run(ctx, team=None, opponent=None, league=None, limit=5):
    if not ctx.table_exists(FIXTURES_TABLE):
        raise SkillError("no fixture data loaded yet; the ingestion pipeline has not run")
    rows = upcoming_fixtures(team=team, opponent=opponent, league_name=league, limit=limit, db_file=ctx.db_file, now=ctx.now)
    updated = ctx.query(f"SELECT MAX(updated_at) AS t FROM {FIXTURES_TABLE}")[0]["t"]
    return {
        "now_utc": ctx.now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_updated_at": updated,
        "fixtures": [
            {
                "kickoff_utc": r["kickoff_utc"],
                "date": r["Date"],
                "league": r["league_name"],
                "home": r["HomeTeam"],
                "away": r["AwayTeam"],
            }
            for r in rows
        ],
    }
