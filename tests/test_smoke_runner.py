"""The smoke-test runner itself (scripts/smoke_test.py), with a scripted model.

The real smoke test needs an OpenAI key; these tests only check that the
runner loads its cases, drives conversations and judges answers correctly."""
import importlib.util
import shutil
from pathlib import Path

import pytest

from core.agent import FootballAgent
from core.skills import SkillContext, SkillRegistry
from tests.test_agent import FakeClient, reply, tool_call

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("smoke_test", REPO / "scripts" / "smoke_test.py")
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "match_db.sqlite3"
    shutil.copy(REPO / "match_db.sqlite3", path)
    return str(path)


def case(case_id):
    return next(c for c in smoke.load_cases() if c["id"] == case_id)


def test_cases_file_is_valid():
    cases = smoke.load_cases()
    skills = set(SkillRegistry.load().skills)
    for c in cases:
        assert set(c.get("skills_any", [])) <= skills, c["id"]
        assert c.get("answer_contains") or c.get("answer_matches"), c["id"]


def test_case_expectations_hold_in_the_data(db):
    """Every fact the smoke cases expect is really what the skills return."""
    reg, ctx = SkillRegistry.load(), SkillContext(db_file=db)
    run = lambda name, **a: reg.call(name, a, ctx)  # noqa: E731

    ars = run("team_record", team="Arsenal", season="2003-2004")
    assert (ars["wins"], ars["draws"]) == (26, 12)                                   # invincibles
    liga = run("league_table", league="la-liga", season="2019-2020", top_n=1)["table"][0]
    assert (liga["team"], liga["points"]) == ("Real Madrid", 87)                     # covid_season
    win = run("match_search", team="Liverpool", team_result="win", sort="biggest_margin", limit=1)["matches"][0]
    assert (win["score"], win["away"]) == ("9-0", "Bournemouth")                     # biggest_win
    away = run("match_search", team="Arsenal", opponent="Chelsea", venue="away", team_result="win",
               end_date="2022-12-31", limit=1)["matches"][0]
    assert away["date"] == "2022-11-06"                                              # last_away_win
    top = run("league_stats", season="2022-2023")["leagues"][0]
    assert (top["league"], top["goals_per_game"]) == ("bundesliga", 3.17)            # goals_per_league
    assert run("team_record", team="Man United", season="2012-2013")["points"] == 89  # misspelled_team
    ref = run("referee_stats", league="premier-league", sort_by="cards_per_game", end_date="2024-06-30",
              min_matches=100, limit=1)["referees"][0]
    assert ref["referee"] == "D Coote"                                               # strictest_referee
    comebacks = run("sql_query", sql=(
        "SELECT CASE WHEN HTR='A' THEN HomeTeam ELSE AwayTeam END AS team, COUNT(*) AS n FROM matches "
        "WHERE league_name='premier-league' AND Date BETWEEN '2015-07-01' AND '2016-06-30' "
        "AND ((HTR='A' AND FTR='H') OR (HTR='H' AND FTR='A')) GROUP BY 1 ORDER BY 2 DESC LIMIT 2"))["rows"]
    assert comebacks[0][0] == "West Ham" and comebacks[0][1] > comebacks[1][1]       # comebacks_sql
    second = run("league_table", league="premier-league", season="2003-2004", top_n=2)["table"][1]
    assert second["points"] == 79                                                    # follow_up


def test_passing_case(db):
    client = FakeClient(
        reply(calls=[tool_call(1, "match_search", {"team": "Liverpool", "team_result": "win", "sort": "biggest_margin", "limit": 1})]),
        reply("Liverpool's biggest league win was 9-0 against Bournemouth on 27 August 2022."),
    )
    r = smoke.run_case(FootballAgent(db_file=db, client=client), case("biggest_win"), fixtures_loaded=False)
    assert r.status == "PASS" and r.skills == ["match_search"] and r.reasons == []


def test_failing_case_explains_why(db):
    client = FakeClient(reply("It was 7-0 against Man United."))  # no tool call, wrong answer
    r = smoke.run_case(FootballAgent(db_file=db, client=client), case("biggest_win"), fixtures_loaded=False)
    assert r.status == "FAIL"
    assert any("match_search" in x for x in r.reasons)
    assert "answer is missing '9-0'" in r.reasons


def test_answer_from_memory_is_caught(db):
    client = FakeClient(reply("The database has no player data, but it was Thierry Henry."))
    r = smoke.run_case(FootballAgent(db_file=db, client=client), case("out_of_scope_players"), fixtures_loaded=False)
    assert r.status == "FAIL" and any("Henry" in x for x in r.reasons)


def test_conversation_passes_history(db):
    client = FakeClient(
        reply(calls=[tool_call(1, "league_table", {"league": "premier-league", "season": "2003-2004", "top_n": 3})]),
        reply("1. Arsenal 90, 2. Chelsea 79, 3. Man United 75."),
        reply("Chelsea finished second with 79 points."),
    )
    r = smoke.run_case(FootballAgent(db_file=db, client=client), case("follow_up"), fixtures_loaded=False)
    assert r.status == "PASS"
    last_request = client.requests[-1]["messages"]
    assert [m["role"] for m in last_request[1:]] == ["user", "assistant", "user"]


def test_fixture_case_is_skipped_without_pipeline(db):
    r = smoke.run_case(FootballAgent(db_file=db, client=FakeClient()), case("next_fixture"), fixtures_loaded=False)
    assert r.status == "SKIP"


def test_model_failure_fails_the_case(db):
    client = FakeClient(RuntimeError("invalid api key"))
    r = smoke.run_case(FootballAgent(db_file=db, client=client), case("invincibles"), fixtures_loaded=False)
    assert r.status == "FAIL" and "model call failed" in r.reasons[0]


def test_cli_without_key_exits_2(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(REPO / "tests")  # no config.json here
    assert smoke.main(["--only", "invincibles"]) == 2
    assert "No model configured" in capsys.readouterr().err


def test_scores_match_whatever_dash_the_model_uses():
    case = {"answer_contains": ["9-0"]}
    assert smoke.evaluate(case, "won **9–0** at home", []) == []
    assert smoke.evaluate(case, "won 9—0", []) == []
    assert smoke.evaluate(case, "won 8-0", []) != []
