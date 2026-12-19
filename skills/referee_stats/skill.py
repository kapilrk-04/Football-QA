from core.skills import LEAGUE_PARAM, PERIOD_PARAMS, date_clause, team_param

RANKINGS = {
    "matches": "matches DESC",
    "cards_per_game": "cards_per_game DESC",
    "fewest_cards_per_game": "cards_per_game ASC",
    "home_win_pct": "home_win_pct DESC",
    "red_cards_per_game": "reds_per_game DESC",
}

PARAMETERS = {
    "type": "object",
    "properties": {
        "referee": {"type": "string", "description": "Referee name or surname, e.g. 'Dean' or 'Anthony Taylor'."},
        "team": team_param("Only matches involving this team."),
        "league": LEAGUE_PARAM,
        **PERIOD_PARAMS,
        "sort_by": {"type": "string", "enum": list(RANKINGS), "description": "Ranking order when no referee is named."},
        "min_matches": {"type": "integer", "minimum": 1, "description": "Minimum matches to be ranked (default 20)."},
        "limit": {"type": "integer", "minimum": 1, "maximum": 30, "description": "Referees to return (default 10)."},
    },
}


def run(ctx, referee=None, team=None, league=None, season=None, start_date=None, end_date=None,
        sort_by="matches", min_matches=20, limit=10):
    start, end, period = ctx.date_range(season, start_date, end_date)
    where, params = "NULLIF(Referee, '') IS NOT NULL", []
    if referee:
        where += " AND Referee LIKE ?"
        params.append(f"%{referee.split()[-1]}%")
    if team:
        where += " AND (HomeTeam = ? OR AwayTeam = ?)"
        params += [team, team]
    if league:
        where += " AND league_name = ?"
        params.append(league)
    dsql, dparams = date_clause(start, end)
    team_cols, select_params = "", []
    if team:
        team_cols = (
            ", SUM((HomeTeam = ? AND FTR = 'H') OR (AwayTeam = ? AND FTR = 'A')) AS team_wins"
            ", SUM(FTR = 'D') AS team_draws"
            ", SUM((HomeTeam = ? AND FTR = 'A') OR (AwayTeam = ? AND FTR = 'H')) AS team_losses"
        )
        select_params = [team] * 4
    order = "matches DESC" if referee else RANKINGS[sort_by]
    sql = f"""
        SELECT Referee AS referee, COUNT(*) AS matches,
               MIN(Date) AS first_match, MAX(Date) AS last_match,
               ROUND(AVG(NULLIF(HY, '') + NULLIF(AY, '')), 2) AS cards_per_game,
               ROUND(AVG(NULLIF(HR, '') + NULLIF(AR, '')), 3) AS reds_per_game,
               ROUND(AVG(NULLIF(HF, '') + NULLIF(AF, '')), 2) AS fouls_per_game,
               ROUND(100.0 * AVG(FTR = 'H'), 1) AS home_win_pct
               {team_cols}
        FROM matches WHERE {where}{dsql}
        GROUP BY Referee
        HAVING COUNT(*) >= ?
        ORDER BY {order}
        LIMIT ?
    """
    min_n = 1 if referee else min_matches
    rows = ctx.query(sql, tuple(select_params + params + dparams + [min_n, limit]))
    return {"period": period, "referee_filter": referee, "team": team, "referees": rows}
