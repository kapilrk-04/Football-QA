"""Skill registry and every skill, run against the bundled database.

The assertions use settled historical results (e.g. Arsenal's unbeaten
2003-04), so they don't change when new seasons are ingested."""
import json
import shutil
from pathlib import Path

import pytest

from core.skills import SkillContext, SkillRegistry, load_skill, season_bounds

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def registry():
    return SkillRegistry.load()


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    db = tmp_path_factory.mktemp("db") / "match_db.sqlite3"
    shutil.copy(REPO / "match_db.sqlite3", db)
    return SkillContext(db_file=str(db))


def call(registry, ctx, name, **args):
    return registry.call(name, args, ctx)


# --- registry ----------------------------------------------------------------

EXPECTED = {
    "head_to_head", "team_record", "team_form", "league_table", "record_vs_opponents", "team_stats",
    "match_search", "referee_stats", "league_stats", "upcoming_fixtures", "list_teams", "sql_query",
}


def test_all_skills_load_and_template_is_skipped(registry):
    assert set(registry.skills) == EXPECTED


def test_tool_schemas_are_valid_and_hide_private_keys(registry):
    for schema in registry.tool_schemas():
        fn = schema["function"]
        assert schema["type"] == "function" and fn["description"] and fn["parameters"]["type"] == "object"
        assert "x-team" not in json.dumps(schema)
        for key in fn["parameters"].get("required", []):
            assert key in fn["parameters"]["properties"]


def test_every_skill_md_has_guidance(registry):
    for skill in registry.skills.values():
        assert skill.guidance, f"{skill.name} has no guidance in SKILL.md"


def test_skill_name_must_match_folder(tmp_path):
    bad = tmp_path / "wrong_name"
    shutil.copytree(REPO / "skills" / "_template", bad)
    with pytest.raises(ValueError, match="must match the folder"):
        load_skill(bad)


def test_template_works_when_copied(tmp_path, ctx):
    folder = tmp_path / "my_skill"
    shutil.copytree(REPO / "skills" / "_template", folder)
    out = SkillRegistry({"my_skill": load_skill(folder)}).call("my_skill", {"team": "Spurs", "season": "2003-2004"}, ctx)
    assert out == {"team": "Tottenham", "period": "season 2003-2004", "matches": 38}


@pytest.mark.parametrize("args,error", [
    ({"team": "Manchester Untied"}, "did you mean Man United"),
    ({"team": "Arsenal", "season": "last year"}, "bad season"),
    ({"team": "Arsenal", "colour": "red"}, "unexpected argument 'colour'"),
    ({"team": "Arsenal", "venue": "neutral"}, "venue must be one of"),
    ({"team": "Arsenal", "start_date": "01/02/2020"}, "YYYY-MM-DD"),
    ({}, "missing required argument 'team'"),
])
def test_bad_arguments_become_error_results(registry, ctx, args, error):
    assert error in call(registry, ctx, "team_record", **args)["error"]


def test_arguments_as_json_string_and_bad_json(registry, ctx):
    assert call(registry, ctx, "team_record", team="Arsenal")["played"] > 1000
    assert registry.call("team_record", '{"team": "Arsenal", "season": "2003-2004"}', ctx)["points"] == 90
    assert "not valid JSON" in registry.call("team_record", "{team:", ctx)["error"]
    assert "unknown skill" in registry.call("nope", {}, ctx)["error"]


def test_type_coercion(registry, ctx):
    out = call(registry, ctx, "team_form", team="Arsenal", last_n="3")
    assert len(out["matches"]) == 3


def test_season_parsing():
    assert season_bounds("2003-2004") == season_bounds("2003/04") == season_bounds("2003") == ("2003-07-01", "2004-06-30")


# --- skills ------------------------------------------------------------------

def test_team_record_invincibles(registry, ctx):
    out = call(registry, ctx, "team_record", team="Arsenal", season="2003/04")
    assert (out["played"], out["wins"], out["draws"], out["losses"], out["points"]) == (38, 26, 12, 0, 90)
    home = call(registry, ctx, "team_record", team="Arsenal", season="2003-2004", venue="home")
    assert home["played"] == 19


def test_head_to_head(registry, ctx):
    out = call(registry, ctx, "head_to_head", team1="Arsenal", team2="Spurs", season="2003-2004")
    assert (out["meetings"], out["team1_wins"], out["draws"], out["team2_wins"]) == (2, 1, 1, 0)
    assert out["team2"] == "Tottenham"
    home_only = call(registry, ctx, "head_to_head", team1="Arsenal", team2="Tottenham", season="2003-2004", venue="home")
    assert [m["home"] for m in home_only["recent_meetings"]] == ["Arsenal"]


def test_league_table_and_as_of_date(registry, ctx):
    out = call(registry, ctx, "league_table", league="premier-league", season="2003-2004")
    assert out["table"][0]["team"] == "Arsenal" and out["table"][0]["points"] == 90 and len(out["table"]) == 20
    mid = call(registry, ctx, "league_table", league="premier-league", as_of_date="2003-12-31")
    assert mid["period"] == "season 2003-2004, as of 2003-12-31"
    assert all(row["played"] < 38 for row in mid["table"])


def test_league_table_defaults_to_latest_season(registry, ctx):
    out = call(registry, ctx, "league_table", league="serie-a", top_n=3)
    assert out["period"].startswith("season ") and len(out["table"]) == 3


def test_team_form_order_and_string(registry, ctx):
    out = call(registry, ctx, "team_form", team="Arsenal", last_n=5, end_date="2004-05-15")
    assert out["form"] == "".join(m["result"] for m in out["matches"]) and len(out["form"]) == 5
    dates = [m["date"] for m in out["matches"]]
    assert dates == sorted(dates, reverse=True) and dates[0] <= "2004-05-15"


def test_record_vs_opponents(registry, ctx):
    out = call(registry, ctx, "record_vs_opponents", team="Arsenal", season="2003-2004")
    assert out["opponents"] == 19 and all(r["losses"] == 0 for r in out["rows"])


def test_team_stats_coverage(registry, ctx):
    out = call(registry, ctx, "team_stats", team="Man City", season="2022-2023")
    assert out["matches"] == out["matches_with_stats"] == 38
    assert out["per_game"]["shots"]["for"] > out["per_game"]["shots"]["against"]
    old = call(registry, ctx, "team_stats", team="Arsenal", season="1995-1996")
    assert old["matches_with_stats"] == 0 and old["per_game"]["shots"]["for"] is None


def test_match_search(registry, ctx):
    biggest = call(registry, ctx, "match_search", team="Liverpool", team_result="win", sort="biggest_margin", limit=1)
    assert biggest["matches"][0]["score"] == "9-0"
    last_away_win = call(registry, ctx, "match_search", team="Arsenal", opponent="Chelsea", venue="away",
                         team_result="win", end_date="2023-01-01", limit=1)
    assert last_away_win["matches"][0] == {"date": "2022-11-06", "league": "premier-league", "home": "Chelsea",
                                            "away": "Arsenal", "score": "0-1", "half_time": "0-0"}
    assert "need team" in call(registry, ctx, "match_search", opponent="Arsenal")["error"]


def test_referee_stats(registry, ctx):
    ranking = call(registry, ctx, "referee_stats", league="premier-league", sort_by="cards_per_game",
                   end_date="2024-06-30", min_matches=100, limit=3)
    cards = [r["cards_per_game"] for r in ranking["referees"]]
    assert cards == sorted(cards, reverse=True) and len(cards) == 3
    dean = call(registry, ctx, "referee_stats", referee="Dean", team="Arsenal", end_date="2024-06-30")
    top = dean["referees"][0]
    assert top["referee"] == "M Dean" and top["team_wins"] + top["team_draws"] + top["team_losses"] == top["matches"]


def test_league_stats_all_leagues(registry, ctx):
    out = call(registry, ctx, "league_stats", season="2022-2023")
    assert len(out["leagues"]) == 5
    row = out["leagues"][0]
    assert round(row["home_win_pct"] + row["draw_pct"] + row["away_win_pct"]) == 100


def test_list_teams(registry, ctx):
    out = call(registry, ctx, "list_teams", league="premier-league", season="2003-2004")
    assert len(out["premier-league"]["teams"]) == 20


def test_sql_query_is_read_only_and_capped(registry, ctx):
    ok = call(registry, ctx, "sql_query", sql='SELECT COUNT(*) AS n, MAX(NULLIF("AS", \'\')) AS max_away_shots FROM matches')
    assert ok["columns"] == ["n", "max_away_shots"] and ok["rows"][0][0] > 50000
    assert call(registry, ctx, "sql_query", sql="SELECT * FROM matches")["truncated"] is True
    assert "only SELECT" in call(registry, ctx, "sql_query", sql="DELETE FROM matches")["error"]
    sneaky = call(registry, ctx, "sql_query", sql="WITH x AS (SELECT 1) DELETE FROM matches")
    assert "error" in sneaky
    assert "error" in call(registry, ctx, "sql_query", sql="SELECT 1; DROP TABLE matches")
    assert call(registry, ctx, "team_record", team="Arsenal")["played"] > 1000  # still intact


def test_upcoming_fixtures_without_pipeline(registry, ctx):
    assert "no fixture data" in call(registry, ctx, "upcoming_fixtures", team="Arsenal")["error"]


def test_covid_season_boundaries(registry, ctx):
    """2019-20 finished in July/August 2020; those games belong to 2019-20, not 2020-21."""
    from core.seasons import season_bounds as bounds, season_of

    assert season_of("2020-07-26") == "2019-2020" and season_of("2020-08-21") == "2020-2021"
    assert bounds("2019-2020") == ("2019-07-01", "2020-08-09")
    assert bounds("2020-2021") == ("2020-08-10", "2021-06-30")
    out = call(registry, ctx, "league_table", league="la-liga", season="2019-2020")
    top = out["table"][0]
    assert (top["team"], top["played"], top["points"]) == ("Real Madrid", 38, 87)
    pl = call(registry, ctx, "league_table", league="premier-league", season="2020-2021")
    assert all(row["played"] == 38 for row in pl["table"])
