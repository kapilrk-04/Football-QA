"""Settings for the Kafka ingestion pipeline.

Everything can be overridden with environment variables so the same code runs
against a local docker-compose broker or a managed cluster.
"""
import json
import os
from datetime import date
from typing import Dict, Optional

from core.config import DB_PATH as CORE_DB_PATH

KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
MATCHES_TOPIC = os.getenv("FOOTBALL_MATCHES_TOPIC", "football.matches")
DLQ_TOPIC = os.getenv("FOOTBALL_DLQ_TOPIC", "football.matches.dlq")
TOPIC_PARTITIONS = int(os.getenv("FOOTBALL_TOPIC_PARTITIONS", "3"))
TOPIC_REPLICATION = int(os.getenv("FOOTBALL_TOPIC_REPLICATION", "1"))
CONSUMER_GROUP = os.getenv("FOOTBALL_CONSUMER_GROUP", "football-qa-sqlite-sink")
DB_PATH = os.getenv("FOOTQA_DB_PATH", CORE_DB_PATH)

HTTP_USER_AGENT = os.getenv("FOOTQA_USER_AGENT", "football-qa-ingest/0.1")
HTTP_TIMEOUT = float(os.getenv("FOOTQA_HTTP_TIMEOUT", "20"))

# Internal league slugs (the `league_name` values already in the SQLite DB).
LEAGUES = ("premier-league", "la-liga", "serie-a", "bundesliga", "ligue-1")


def current_season(today: Optional[date] = None) -> str:
    """European season label, e.g. '2026-2027'. Seasons roll over in July."""
    today = today or date.today()
    start = today.year if today.month >= 7 else today.year - 1
    return f"{start}-{start + 1}"


def parse_season(season: str) -> int:
    """'2025-2026', '2025/26', '2025' -> 2025 (the start year)."""
    return int(season.strip()[:4])


def load_secret(name: str, config_path: str = "config.json") -> Optional[str]:
    """Read a key from the environment, falling back to the repo's config.json."""
    value = os.getenv(name)
    if value:
        return value
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data: Dict[str, str] = json.load(f)
        return data.get(name)
    except (OSError, ValueError):
        return None
