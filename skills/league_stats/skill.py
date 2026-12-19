from core.skills import LEAGUE_PARAM, PERIOD_PARAMS, date_clause

PARAMETERS = {"type": "object", "properties": {"league": LEAGUE_PARAM, **PERIOD_PARAMS}}


def run(ctx, league=None, season=None, start_date=None, end_date=None):
    start, end, period = ctx.date_range(season, start_date, end_date, default="current")
    dsql, params = date_clause(start, end)
    if league:
        dsql += " AND league_name = ?"
        params.append(league)
    rows = ctx.query(
        f"""
        SELECT league_name AS league, COUNT(*) AS matches,
               ROUND(AVG(FTHG + FTAG), 2) AS goals_per_game,
               ROUND(100.0 * AVG(FTR = 'H'), 1) AS home_win_pct,
               ROUND(100.0 * AVG(FTR = 'D'), 1) AS draw_pct,
               ROUND(100.0 * AVG(FTR = 'A'), 1) AS away_win_pct,
               ROUND(100.0 * AVG(FTHG > 0 AND FTAG > 0), 1) AS both_teams_scored_pct,
               ROUND(100.0 * AVG(FTHG + FTAG > 2), 1) AS over_2_5_goals_pct,
               ROUND(100.0 * AVG(FTHG = 0 AND FTAG = 0), 1) AS goalless_pct,
               ROUND(AVG(NULLIF(HS, '') + NULLIF("AS", '')), 2) AS shots_per_game,
               ROUND(AVG(NULLIF(HY, '') + NULLIF(AY, '')), 2) AS yellows_per_game,
               ROUND(AVG(NULLIF(HR, '') + NULLIF(AR, '')), 3) AS reds_per_game
        FROM matches WHERE 1=1{dsql}
        GROUP BY league_name ORDER BY goals_per_game DESC
        """,
        tuple(params),
    )
    return {"period": period, "leagues": rows}
