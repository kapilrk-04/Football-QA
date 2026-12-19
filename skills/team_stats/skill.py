from core.skills import LEAGUE_PARAM, PERIOD_PARAMS, VENUE_PARAM, date_clause, team_param
from core.analysis import venue_clause

PARAMETERS = {
    "type": "object",
    "properties": {"team": team_param(), **PERIOD_PARAMS, "venue": VENUE_PARAM, "league": LEAGUE_PARAM},
    "required": ["team"],
}

# stat name -> (home column, away column)
STATS = {
    "goals": ("FTHG", "FTAG"),
    "shots": ("HS", "AS"),
    "shots_on_target": ("HST", "AST"),
    "corners": ("HC", "AC"),
    "fouls": ("HF", "AF"),
    "yellow_cards": ("HY", "AY"),
    "red_cards": ("HR", "AR"),
}


def _avg(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 2) if values else None


def run(ctx, team, season=None, start_date=None, end_date=None, venue="all", league=None):
    start, end, period = ctx.date_range(season, start_date, end_date, default="current")
    vsql, params = venue_clause(team, venue)
    dsql, dparams = date_clause(start, end)
    if league:
        dsql += " AND league_name = ?"
        dparams.append(league)
    # Quoted because one of the columns is named AS, an SQL keyword.
    cols = ", ".join(f"NULLIF(\"{c}\", '') AS \"{c}\"" for pair in STATS.values() for c in pair)
    rows = ctx.query(f"SELECT HomeTeam, {cols} FROM matches WHERE 1=1{vsql}{dsql}", tuple(params + dparams))
    per_game = {}
    for stat, (hc, ac) in STATS.items():
        own = [r[hc] if r["HomeTeam"] == team else r[ac] for r in rows]
        opp = [r[ac] if r["HomeTeam"] == team else r[hc] for r in rows]
        per_game[stat] = {"for": _avg(own), "against": _avg(opp)}
    with_stats = [r for r in rows if r["HS"] is not None]
    shots = sum((r["HS"] if r["HomeTeam"] == team else r["AS"]) for r in with_stats)
    on_target = sum((r["HST"] if r["HomeTeam"] == team else r["AST"]) for r in with_stats)
    goals = sum((r["FTHG"] if r["HomeTeam"] == team else r["FTAG"]) for r in with_stats)
    return {
        "team": team,
        "period": period,
        "venue": venue,
        "matches": len(rows),
        "matches_with_stats": len(with_stats),
        "per_game": per_game,
        "shot_accuracy_pct": round(100 * on_target / shots, 1) if shots else None,
        "goals_per_shot_on_target": round(goals / on_target, 3) if on_target else None,
    }
