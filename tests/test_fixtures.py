"""Fixtures table: the sink's upsert rules, the upcoming/live queries, and the
agent routing fixture questions to them."""
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from core.agent import run_agent_query
from core.db import get_unique_teams, live_matches, upcoming_fixtures
from core.planning import execute_plan
from pipeline.schema import MatchRecord
from pipeline.sink import SqliteSink

NOW = datetime.now(timezone.utc).replace(microsecond=0)


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def rec(home, away, kickoff, status="SCHEDULED", score=None, fetched=None, source="football-data-org",
        league="premier-league", season="2026-2027"):
    stats = {"FTHG": score[0], "FTAG": score[1]} if score else {}
    return MatchRecord(
        source=source,
        source_match_id=f"{home}-{away}",
        league=league,
        season=season,
        date=kickoff.date().isoformat(),
        kickoff_utc=iso(kickoff),
        status=status,
        home_team=home,
        away_team=away,
        stats=stats,
        fetched_at=(fetched or NOW).isoformat(),
    ).validate()


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "db.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute(
        'CREATE TABLE matches (id INTEGER PRIMARY KEY AUTOINCREMENT, "Date" TEXT, "HomeTeam" TEXT, '
        '"AwayTeam" TEXT, "FTHG" INTEGER, "FTAG" INTEGER, "FTR" TEXT, "league_name" TEXT)'
    )
    conn.executemany(
        "INSERT INTO matches (Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, league_name) VALUES (?, ?, ?, 1, 0, 'H', ?)",
        [("2025-05-01", "Arsenal", "Chelsea", "premier-league"), ("2025-05-02", "Liverpool", "Man City", "premier-league"),
         ("2025-05-03", "Inter", "Milan", "serie-a")],
    )
    conn.commit()
    conn.close()
    return str(path)


def fixtures(db_path):
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT HomeTeam, AwayTeam, Date, status, FTHG, FTAG, source FROM fixtures ORDER BY Date, HomeTeam"
    ).fetchall()
    conn.close()
    return rows


def match_count(db_path):
    conn = sqlite3.connect(db_path)
    n = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
    conn.close()
    return n


# --- sink ------------------------------------------------------------------

def test_match_moves_through_statuses_in_one_row(db):
    sink = SqliteSink(db)
    ko = NOW - timedelta(hours=1)
    sink.write([rec("Arsenal FC", "Chelsea FC", ko, fetched=NOW - timedelta(minutes=30))])
    sink.write([rec("Arsenal FC", "Chelsea FC", ko, "LIVE", (1, 0), fetched=NOW - timedelta(minutes=20))])
    assert fixtures(db) == [("Arsenal", "Chelsea", ko.date().isoformat(), "LIVE", 1, 0, "football-data-org")]
    assert match_count(db) == 3  # not finished: history table untouched
    sink.write([rec("Arsenal FC", "Chelsea FC", ko, "FINISHED", (2, 1), fetched=NOW - timedelta(minutes=10))])
    assert fixtures(db)[0][3:6] == ("FINISHED", 2, 1)
    assert match_count(db) == 4


def test_rescheduled_match_moves_instead_of_duplicating(db):
    sink = SqliteSink(db)
    first, later = NOW + timedelta(days=3), NOW + timedelta(days=10)
    sink.write([rec("Arsenal", "Chelsea", first, fetched=NOW - timedelta(hours=2))])
    sink.write([rec("Arsenal", "Chelsea", first, "POSTPONED", fetched=NOW - timedelta(hours=1))])
    sink.write([rec("Arsenal", "Chelsea", later, fetched=NOW)])
    assert fixtures(db) == [("Arsenal", "Chelsea", later.date().isoformat(), "SCHEDULED", None, None, "football-data-org")]


def test_replayed_old_message_does_not_roll_back(db):
    sink = SqliteSink(db)
    ko = NOW - timedelta(hours=3)
    sink.write([rec("Arsenal", "Chelsea", ko, "FINISHED", (2, 1), fetched=NOW)])
    sink.write([rec("Arsenal", "Chelsea", ko, "LIVE", (1, 0), fetched=NOW - timedelta(hours=2))])
    assert fixtures(db)[0][3:6] == ("FINISHED", 2, 1)


def test_finished_is_not_downgraded_by_a_lagging_source(db):
    sink = SqliteSink(db)
    ko = NOW - timedelta(hours=3)
    sink.write([rec("Arsenal", "Chelsea", ko, "FINISHED", (2, 1), fetched=NOW - timedelta(minutes=5))])
    sink.write([rec("Arsenal", "Chelsea", ko, "LIVE", (1, 1), fetched=NOW, source="fotmob")])
    assert fixtures(db)[0][3:7] == ("FINISHED", 2, 1, "football-data-org")


def test_two_sources_share_one_fixture_row(db):
    sink = SqliteSink(db)
    ko = NOW + timedelta(days=1)
    sink.write([rec("Liverpool FC", "Manchester City FC", ko, fetched=NOW - timedelta(minutes=1))])
    sink.write([rec("Liverpool", "Man City", ko, source="fotmob", fetched=NOW)])
    assert len(fixtures(db)) == 1 and fixtures(db)[0][6] == "fotmob"


# --- queries ---------------------------------------------------------------

@pytest.fixture
def season(db):
    sink = SqliteSink(db)
    sink.write([
        rec("Arsenal", "Chelsea", NOW - timedelta(days=2), "FINISHED", (1, 1)),
        rec("Liverpool", "Arsenal", NOW + timedelta(days=4)),
        rec("Arsenal", "Man City", NOW + timedelta(days=11)),
        rec("Chelsea", "Arsenal", NOW + timedelta(days=30)),
        rec("Sunderland", "Liverpool", NOW + timedelta(days=2)),
        rec("Man City", "Chelsea", NOW - timedelta(minutes=50), "LIVE", (0, 2)),
        rec("Liverpool", "Chelsea", NOW - timedelta(days=1), "LIVE", (3, 3)),  # stale: pipeline stopped
        rec("Inter", "Milan", NOW + timedelta(days=5), league="serie-a"),
    ])
    return db


def test_upcoming_for_a_team_soonest_first(season):
    rows = upcoming_fixtures(team="Arsenal", db_file=season, now=NOW)
    assert [(r["HomeTeam"], r["AwayTeam"]) for r in rows] == [
        ("Liverpool", "Arsenal"), ("Arsenal", "Man City"), ("Chelsea", "Arsenal"),
    ]
    assert rows[0]["kickoff_utc"] == iso(NOW + timedelta(days=4))


def test_upcoming_filters(season):
    assert [r["HomeTeam"] for r in upcoming_fixtures(team="Arsenal", opponent="Chelsea", db_file=season, now=NOW)] == ["Chelsea"]
    assert [r["HomeTeam"] for r in upcoming_fixtures(league_name="serie-a", db_file=season, now=NOW)] == ["Inter"]
    assert len(upcoming_fixtures(limit=2, db_file=season, now=NOW)) == 2


def test_live_excludes_stale_rows(season):
    rows = live_matches(db_file=season, now=NOW)
    assert [(r["HomeTeam"], r["FTHG"], r["FTAG"]) for r in rows] == [("Man City", 0, 2)]


def test_queries_without_fixtures_table(db):
    assert upcoming_fixtures(db_file=db) == [] and live_matches(db_file=db) == []


def test_fixture_only_teams_are_known_to_the_agent(season):
    assert "Sunderland" in get_unique_teams(season)


# --- agent -----------------------------------------------------------------

@pytest.mark.parametrize("query,tool,team,opponent", [
    ("When do Arsenal play next?", "upcoming_fixtures", "Arsenal", None),
    ("Next match between Chelsea and Arsenal", "upcoming_fixtures", "Chelsea", "Arsenal"),
    ("Upcoming Liverpool fixtures", "upcoming_fixtures", "Liverpool", None),
    ("Is Man City playing live?", "live_matches", "Man City", None),
])
def test_agent_routes_fixture_questions(season, query, tool, team, opponent):
    out = run_agent_query(query, use_llm=False, db_file=season)
    assert out["tool"] == tool
    # team/opponent is a symmetric filter, so only the pair matters
    assert {out["args"].get("team"), out["args"].get("opponent")} == {team, opponent}
    assert out["result"], out


def test_agent_answers_next_head_to_head_fixture(season):
    out = run_agent_query("When do Arsenal play against Chelsea next?", use_llm=False, db_file=season)
    assert [(r["HomeTeam"], r["AwayTeam"]) for r in out["result"]] == [("Chelsea", "Arsenal")]


def test_liverpool_is_not_mistaken_for_live(season):
    out = run_agent_query("Liverpool record", use_llm=False, db_file=season)
    assert out["tool"] == "team_record"


def test_agent_reports_missing_fixture_data(db):
    out = run_agent_query("When do Arsenal play next?", use_llm=False, db_file=db)
    assert "No fixture data" in out["error"]


def test_planner_can_call_fixture_tools(season):
    out = execute_plan({"plan": [{"call": "upcoming_fixtures", "args": {"team": "Arsenal", "limit": 1, "db_file": season}}]})
    assert out["outputs"][0][0]["HomeTeam"] == "Liverpool"
    assert "now_utc" in out["analysis"][0]
