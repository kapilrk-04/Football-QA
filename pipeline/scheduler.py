"""Run the producers once a day (the server's ingestion job).

    python -m pipeline.scheduler            # run now, then every day at INGEST_AT_UTC
    python -m pipeline.scheduler --once     # one run, then exit (for cron or a manual refresh)

On each run it publishes the current season from every configured source to
Kafka; the consumer service writes it to SQLite. If the database is behind by
more than a season (e.g. a fresh server seeded with old data), the first run
also backfills every missing season.

Environment:
    INGEST_SOURCES    comma-separated, run in order (default
                      "football-data-co-uk,football-data-org"); football-data-org
                      is skipped with a warning when FOOTBALL_DATA_ORG_TOKEN is unset
    INGEST_LEAGUES    comma-separated league slugs (default: all five)
    INGEST_AT_UTC     daily run time, HH:MM (default 04:30)
    INGEST_ON_START   run immediately at startup too (default true)
"""
import argparse
import logging
import os
import signal
import sqlite3
import time
from datetime import date, datetime, timedelta, timezone
from typing import List, Optional, Sequence

from . import config
from .kafka_io import ensure_topics, make_producer
from .producer import MatchPublisher
from .sources import get_source

log = logging.getLogger("pipeline.scheduler")

BACKFILL_SOURCE = "football-data-co-uk"  # has every past season with full stats


def _env_list(name: str, default: Sequence[str]) -> List[str]:
    raw = os.getenv(name, "")
    return [x.strip() for x in raw.split(",") if x.strip()] or list(default)


def latest_match_date(db_path: str) -> Optional[date]:
    try:
        conn = sqlite3.connect(db_path)
        try:
            value = conn.execute("SELECT MAX(Date) FROM matches").fetchone()[0]
        finally:
            conn.close()
        return date.fromisoformat(value) if value else None
    except (sqlite3.Error, ValueError):
        return None


def seasons_between(first: str, last: str) -> List[str]:
    start, end = config.parse_season(first), config.parse_season(last)
    return [f"{y}-{y + 1}" for y in range(start, end + 1)]


def next_run(now: datetime, at_utc: str) -> datetime:
    hour, minute = (int(x) for x in at_utc.split(":"))
    candidate = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return candidate if candidate > now else candidate + timedelta(days=1)


class DailyIngest:
    def __init__(self, sources: Sequence[str], leagues: Sequence[str], db_path: str = config.DB_PATH):
        self.sources = list(sources)
        self.leagues = list(leagues)
        self.db_path = db_path
        self.publisher = MatchPublisher(make_producer())

    def _seasons_for(self, source: str, today: date) -> List[str]:
        current = config.current_season(today)
        if source != BACKFILL_SOURCE:
            return [current]
        latest = latest_match_date(self.db_path)
        if latest is None:
            return [current]
        # From the season of the newest stored result up to now (normally just one).
        return seasons_between(config.current_season(latest), current)

    def run_once(self, today: Optional[date] = None) -> None:
        today = today or datetime.now(timezone.utc).date()
        started = time.monotonic()
        for name in self.sources:
            if name == "football-data-org" and not config.load_secret("FOOTBALL_DATA_ORG_TOKEN"):
                log.warning("skipping football-data-org: FOOTBALL_DATA_ORG_TOKEN is not set (no fixtures will be loaded)")
                continue
            source = get_source(name)
            for season in self._seasons_for(name, today):
                counts = self.publisher.publish(source, self.leagues, season)
                log.info("%s %s: %s", name, season, counts)
        log.info("ingest run finished in %.0fs (delivery failures so far: %d)", time.monotonic() - started, self.publisher.failed)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--once", action="store_true", help="run once and exit")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    sources = _env_list("INGEST_SOURCES", ["football-data-co-uk", "football-data-org"])
    leagues = _env_list("INGEST_LEAGUES", config.LEAGUES)
    at_utc = os.getenv("INGEST_AT_UTC", "04:30")
    on_start = os.getenv("INGEST_ON_START", "true").lower() in ("1", "true", "yes")
    next_run(datetime.now(timezone.utc), at_utc)  # fail fast on a bad time format

    ensure_topics()
    job = DailyIngest(sources, leagues)
    if args.once:
        job.run_once()
        return

    stop = {"flag": False}

    def _stop(*_):
        stop["flag"] = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    if on_start:
        job.run_once()
    while not stop["flag"]:
        due = next_run(datetime.now(timezone.utc), at_utc)
        log.info("next ingest run at %s UTC", due.strftime("%Y-%m-%d %H:%M"))
        while not stop["flag"] and datetime.now(timezone.utc) < due:
            time.sleep(min(30, max(1, (due - datetime.now(timezone.utc)).total_seconds())))
        if not stop["flag"]:
            try:
                job.run_once()
            except Exception:  # keep the daily loop alive; the next run may succeed
                log.exception("ingest run failed")


if __name__ == "__main__":
    main()
