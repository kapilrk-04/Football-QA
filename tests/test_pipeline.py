"""Offline tests for the ingestion pipeline: source parsing, team mapping and
the SQLite sink. Payloads in tests/fixtures mirror each provider's format."""
import json
import sqlite3
from pathlib import Path

import pytest

from pipeline.schema import InvalidRecord, MatchRecord
from pipeline.sink import SqliteSink
from pipeline.sources.football_data_co_uk import FootballDataCoUkSource, season_code
from pipeline.sources.football_data_org import FootballDataOrgSource
from pipeline.sources.fotmob import FotMobSource
from pipeline.teams import TeamResolver

FIXTURES = Path(__file__).parent / "fixtures"
SEASON = "2025-2026"


def load_json(name):
    return json.loads((FIXTURES / name).read_text())


def co_uk_records():
    text = (FIXTURES / "football_data_co_uk_E0.csv").read_text()
    return list(FootballDataCoUkSource().parse_csv(text, "premier-league", SEASON))


def org_records():
    return list(FootballDataOrgSource(token="x").parse_matches(load_json("football_data_org_PL.json"), "premier-league", SEASON))


def fotmob_records():
    return list(FotMobSource().parse_league(load_json("fotmob_league_47.json"), "premier-league", SEASON))


@pytest.fixture
def db(tmp_path):
    """A DB shaped like the real one, seeded with last season's team names."""
    path = tmp_path / "matches.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute(
        'CREATE TABLE matches (id INTEGER PRIMARY KEY AUTOINCREMENT, "Date" TEXT, "HomeTeam" TEXT, '
        '"AwayTeam" TEXT, "FTHG" INTEGER, "FTAG" INTEGER, "FTR" TEXT, "HTHG" INTEGER, "HTAG" INTEGER, '
        '"HTR" TEXT, "Referee" TEXT, "HS" INTEGER, "AS" INTEGER, "HST" INTEGER, "AST" INTEGER, '
        '"HF" INTEGER, "AF" INTEGER, "HC" INTEGER, "AC" INTEGER, "HY" INTEGER, "AY" INTEGER, '
        '"HR" INTEGER, "AR" INTEGER, "league_name" TEXT)'
    )
    seed = [
        ("2025-05-25", "Liverpool", "Bournemouth"), ("2025-05-25", "Man United", "Arsenal"),
        ("2025-05-25", "Aston Villa", "Newcastle"), ("2025-05-25", "Man City", "Nott'm Forest"),
        ("2025-05-25", "West Ham", "Sunderland"), ("2025-05-25", "Wolves", "Brighton"),
        ("2025-05-25", "Tottenham", "Chelsea"),
    ]
    conn.executemany(
        "INSERT INTO matches (Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, league_name) "
        "VALUES (?, ?, ?, 1, 1, 'D', 'premier-league')",
        seed,
    )
    conn.commit()
    conn.close()
    return path


# --- sources ---------------------------------------------------------------

def test_season_code():
    assert season_code("2025-2026") == "2526"
    assert season_code("1999-2000") == "9900"


def test_football_data_co_uk_parses_all_stat_columns():
    recs = co_uk_records()
    assert len(recs) == 3
    first = recs[0]
    assert (first.date, first.home_team, first.away_team, first.status) == ("2025-08-15", "Liverpool", "Bournemouth", "FINISHED")
    assert first.stats["FTHG"] == 4 and first.stats["HS"] == 19 and first.stats["Referee"] == "A Taylor"
    assert "B365H" not in first.stats  # odds columns are dropped


def test_football_data_org_maps_status_scores_and_names():
    recs = org_records()
    assert len(recs) == 4  # the knockout slot without teams is skipped
    liv = recs[0]
    assert liv.stats == {"FTHG": 4, "FTAG": 2, "HTHG": 1, "HTAG": 0, "Referee": "Anthony Taylor"}
    assert liv.away_team == "AFC Bournemouth" and liv.away_team_alt == ["Bournemouth", "BOU"]
    upcoming = recs[3]
    assert upcoming.status == "SCHEDULED" and upcoming.stats == {}


def test_fotmob_league_parsing():
    recs = fotmob_records()
    assert [r.status for r in recs] == ["FINISHED", "LIVE", "POSTPONED"]
    assert recs[0].stats == {"FTHG": 4, "FTAG": 2}
    assert recs[0].date == "2025-08-15"


def test_fotmob_details_parsing():
    stats = FotMobSource.parse_details(load_json("fotmob_match_details.json"))
    assert stats == {
        "HS": 19, "AS": 10, "HC": 6, "AC": 7, "HST": 10, "AST": 3, "HF": 7, "AF": 10,
        "HY": 1, "AY": 2, "HR": 0, "AR": 0, "Referee": "Anthony Taylor",
    }


# --- schema ----------------------------------------------------------------

def test_schema_round_trip_and_result_code():
    rec = org_records()[2].validate()
    assert rec.stats["FTR"] == "A" and rec.stats["HTR"] == "A"
    again = MatchRecord.from_json(rec.to_json())
    assert again.key == "football-data-org:537790" and again.stats == rec.stats


@pytest.mark.parametrize("raw", [b"not json", b"[]", b'{"schema_version": 99}',
                                 json.dumps({"schema_version": 1, "source": "x"}).encode()])
def test_schema_rejects_bad_messages(raw):
    with pytest.raises(InvalidRecord):
        MatchRecord.from_json(raw)


def test_finished_without_score_is_invalid():
    rec = org_records()[0]
    rec.stats = {}
    with pytest.raises(InvalidRecord):
        rec.validate()


# --- team mapping ----------------------------------------------------------

@pytest.mark.parametrize("league,names,expected", [
    ("premier-league", ("Manchester United FC", "Man United", "MUN"), "Man United"),
    ("premier-league", ("Nottingham Forest FC", "Nottingham", "NOT"), "Nott'm Forest"),
    ("premier-league", ("Brighton & Hove Albion",), "Brighton"),
    ("premier-league", ("Newcastle United FC",), "Newcastle"),
    ("premier-league", ("Leicester City FC", "Leicester City"), "Leicester"),
    ("premier-league", ("Wolverhampton Wanderers FC", "Wolverhampton"), "Wolves"),
    ("la-liga", ("Club Atlético de Madrid", "Atleti"), "Ath Madrid"),
    ("la-liga", ("RCD Espanyol de Barcelona",), "Espanol"),
    ("bundesliga", ("1. FC Köln",), "FC Koln"),
    ("bundesliga", ("Borussia Mönchengladbach",), "M'gladbach"),
    ("bundesliga", ("1. FSV Mainz 05",), "Mainz"),
    ("serie-a", ("FC Internazionale Milano", "Inter"), "Inter"),
    ("serie-a", ("AC Milan",), "Milan"),
    ("ligue-1", ("Paris Saint-Germain FC", "PSG"), "Paris SG"),
    ("ligue-1", ("LOSC Lille",), "Lille"),
])
def test_team_resolution(league, names, expected):
    known = {
        "premier-league": ["Man United", "Nott'm Forest", "Brighton", "Newcastle", "Leicester", "Wolves"],
        "la-liga": ["Ath Madrid", "Espanol"],
        "bundesliga": ["FC Koln", "M'gladbach", "Mainz"],
        "serie-a": ["Inter", "Milan"],
        "ligue-1": ["Paris SG", "Lille"],
    }
    assert TeamResolver(known).resolve(league, *names) == expected


def test_unknown_team_is_kept_and_not_fuzzed_onto_a_neighbour():
    resolver = TeamResolver({"ligue-1": ["Paris SG"]})
    assert resolver.resolve("ligue-1", "Paris FC", "Paris FC") == "Paris FC"
    assert resolver.resolve("ligue-1", "Paris FC") == "Paris FC"


# --- sink ------------------------------------------------------------------

def rows(db_path, where="Date >= '2025-08-01'"):
    conn = sqlite3.connect(db_path)
    out = conn.execute(
        f"SELECT Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, HS, Referee, source FROM matches WHERE {where} ORDER BY Date, HomeTeam"
    ).fetchall()
    conn.close()
    return out


def test_sink_writes_finished_only_with_db_team_names(db):
    sink = SqliteSink(str(db))
    result = sink.write([r.validate() for r in org_records()])
    assert (result.written, result.skipped_unfinished) == (3, 1)
    assert rows(db) == [
        ("2025-08-15", "Liverpool", "Bournemouth", 4, 2, "H", None, "Anthony Taylor", "football-data-org"),
        ("2025-08-16", "Aston Villa", "Newcastle", 0, 0, "D", None, None, "football-data-org"),
        ("2025-08-17", "Man United", "Arsenal", 0, 1, "A", None, "Simon Hooper", "football-data-org"),
    ]


def test_sink_is_idempotent_and_merges_sources(db):
    sink = SqliteSink(str(db))
    sink.write([r.validate() for r in org_records()])
    sink.write([r.validate() for r in org_records()])  # replay
    sink.write([r.validate() for r in co_uk_records()])  # second source, same matches
    got = rows(db)
    assert len(got) == 4  # 3 shared matches + Sunderland v West Ham
    liv = got[0]
    # co.uk filled shots; the referee name was overwritten by the later source, score kept.
    assert liv[:7] == ("2025-08-15", "Liverpool", "Bournemouth", 4, 2, "H", 19)
    # a later source without a value must not erase an existing one
    sink.write([r.validate() for r in org_records()])
    assert rows(db)[0][6] == 19


def test_sink_creates_table_in_empty_db(tmp_path):
    path = tmp_path / "fresh.sqlite3"
    SqliteSink(str(path)).write([r.validate() for r in co_uk_records()])
    assert len(rows(path)) == 3


def test_sink_migration_keeps_existing_rows(db):
    SqliteSink(str(db))
    SqliteSink(str(db))  # second migration is a no-op
    conn = sqlite3.connect(db)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(matches)")}
    assert {"season", "source", "source_match_id", "kickoff_utc", "updated_at"} <= cols
    assert conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == 7
