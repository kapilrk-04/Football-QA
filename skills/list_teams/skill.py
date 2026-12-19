from core.config import FIXTURES_TABLE
from core.skills import LEAGUES, date_clause

PARAMETERS = {
    "type": "object",
    "properties": {
        "league": {"type": "string", "enum": LEAGUES, "description": "League. Omit for all five."},
        "season": {"type": "string", "description": "Season as 'YYYY-YYYY' (default latest)."},
    },
}


def run(ctx, league=None, season=None):
    out = {}
    for lg in [league] if league else LEAGUES:
        s = season or ctx.latest_season(lg)
        if not s:
            continue
        start, end, _ = ctx.date_range(s)
        dsql, params = date_clause(start, end)
        teams = {
            r["t"]
            for r in ctx.query(
                f"SELECT HomeTeam AS t FROM matches WHERE league_name = ?{dsql} "
                f"UNION SELECT AwayTeam FROM matches WHERE league_name = ?{dsql}",
                tuple([lg] + params + [lg] + params),
            )
        }
        if ctx.table_exists(FIXTURES_TABLE):
            teams |= {
                r["t"]
                for r in ctx.query(
                    f"SELECT HomeTeam AS t FROM {FIXTURES_TABLE} WHERE league_name = ? AND season = ? "
                    f"UNION SELECT AwayTeam FROM {FIXTURES_TABLE} WHERE league_name = ? AND season = ?",
                    (lg, s, lg, s),
                )
            }
        span = {
            r["team"]: (r["first"], r["last"])
            for r in ctx.query(
                "SELECT team, MIN(Date) AS first, MAX(Date) AS last FROM ("
                "SELECT HomeTeam AS team, Date FROM matches WHERE league_name = ? "
                "UNION ALL SELECT AwayTeam, Date FROM matches WHERE league_name = ?) GROUP BY team",
                (lg, lg),
            )
        }
        out[lg] = {
            "season": s,
            "teams": [
                {"team": t, "first_match": span.get(t, (None, None))[0], "last_match": span.get(t, (None, None))[1]}
                for t in sorted(teams)
            ],
        }
    return out
