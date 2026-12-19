"""Daily ingestion scheduling: run times and which seasons to fetch."""
import shutil
from datetime import date, datetime, timezone
from pathlib import Path

from pipeline.scheduler import DailyIngest, next_run, seasons_between

REPO = Path(__file__).resolve().parent.parent


def test_next_run_today_or_tomorrow():
    now = datetime(2026, 12, 19, 3, 0, tzinfo=timezone.utc)
    assert next_run(now, "04:30") == datetime(2026, 12, 19, 4, 30, tzinfo=timezone.utc)
    later = datetime(2026, 12, 19, 4, 30, tzinfo=timezone.utc)
    assert next_run(later, "04:30") == datetime(2026, 12, 20, 4, 30, tzinfo=timezone.utc)


def test_seasons_between():
    assert seasons_between("2024-2025", "2026-2027") == ["2024-2025", "2025-2026", "2026-2027"]


def test_backfill_only_for_the_results_source_and_only_when_behind(tmp_path):
    db = tmp_path / "db.sqlite3"
    shutil.copy(REPO / "match_db.sqlite3", db)  # bundled data ends May 2025
    job = DailyIngest(["football-data-co-uk", "football-data-org"], ["premier-league"], db_path=str(db))
    today = date(2026, 12, 19)
    assert job._seasons_for("football-data-co-uk", today) == ["2024-2025", "2025-2026", "2026-2027"]
    assert job._seasons_for("football-data-org", today) == ["2026-2027"]
    # once caught up, only the current season is fetched
    assert job._seasons_for("football-data-co-uk", date(2025, 3, 1)) == ["2024-2025"]
