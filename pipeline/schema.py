"""The normalized message every source publishes to the matches topic.

Stat keys deliberately reuse the column names of the existing `matches` table
(football-data.co.uk naming) so the sink can write them without a mapping layer.
"""
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

SCHEMA_VERSION = 1

STATUSES = ("SCHEDULED", "LIVE", "FINISHED", "POSTPONED", "CANCELLED")

# Column name -> SQL type, in the order of the original table.
STAT_COLUMNS: Dict[str, str] = {
    "FTHG": "INTEGER",
    "FTAG": "INTEGER",
    "FTR": "TEXT",
    "HTHG": "INTEGER",
    "HTAG": "INTEGER",
    "HTR": "TEXT",
    "Referee": "TEXT",
    "HS": "INTEGER",
    "AS": "INTEGER",
    "HST": "INTEGER",
    "AST": "INTEGER",
    "HF": "INTEGER",
    "AF": "INTEGER",
    "HC": "INTEGER",
    "AC": "INTEGER",
    "HY": "INTEGER",
    "AY": "INTEGER",
    "HR": "INTEGER",
    "AR": "INTEGER",
}


class InvalidRecord(ValueError):
    pass


def result_code(home_goals: Optional[int], away_goals: Optional[int]) -> Optional[str]:
    if home_goals is None or away_goals is None:
        return None
    if home_goals > away_goals:
        return "H"
    if home_goals < away_goals:
        return "A"
    return "D"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_utc(value: Optional[str]) -> Optional[str]:
    """Any ISO-8601 timestamp -> 'YYYY-MM-DDTHH:MM:SSZ' in UTC, so the DB can
    compare kick-off times as plain strings. Naive times are taken as UTC."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise InvalidRecord(f"bad kickoff_utc {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class MatchRecord:
    source: str
    source_match_id: str
    league: str
    season: str
    date: str  # YYYY-MM-DD
    status: str
    home_team: str
    away_team: str
    kickoff_utc: Optional[str] = None
    # Other names the source gives for the same team (short name, TLA...),
    # used by the sink to map onto the names already in the DB.
    home_team_alt: List[str] = field(default_factory=list)
    away_team_alt: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)
    fetched_at: str = field(default_factory=utc_now_iso)
    schema_version: int = SCHEMA_VERSION

    @property
    def key(self) -> str:
        return f"{self.source}:{self.source_match_id}"

    def validate(self) -> "MatchRecord":
        for name in ("source", "source_match_id", "league", "season", "date", "home_team", "away_team"):
            if not getattr(self, name):
                raise InvalidRecord(f"missing {name}")
        if self.status not in STATUSES:
            raise InvalidRecord(f"unknown status {self.status!r}")
        try:
            datetime.strptime(self.date, "%Y-%m-%d")
        except ValueError as exc:
            raise InvalidRecord(f"bad date {self.date!r}") from exc
        self.kickoff_utc = normalize_utc(self.kickoff_utc)
        unknown = set(self.stats) - set(STAT_COLUMNS)
        if unknown:
            raise InvalidRecord(f"unknown stat keys {sorted(unknown)}")
        if self.status == "FINISHED" and (self.stats.get("FTHG") is None or self.stats.get("FTAG") is None):
            raise InvalidRecord("finished match without a full-time score")
        if not self.stats.get("FTR"):
            ftr = result_code(self.stats.get("FTHG"), self.stats.get("FTAG"))
            if ftr and self.status == "FINISHED":
                self.stats["FTR"] = ftr
        if not self.stats.get("HTR"):
            htr = result_code(self.stats.get("HTHG"), self.stats.get("HTAG"))
            if htr:
                self.stats["HTR"] = htr
        return self

    def content_hash(self) -> str:
        """Identity of the payload without the fetch timestamp (for change detection)."""
        data = asdict(self)
        data.pop("fetched_at", None)
        return json.dumps(data, sort_keys=True, default=str)

    def to_json(self) -> bytes:
        return json.dumps(asdict(self), sort_keys=True, default=str).encode("utf-8")

    @classmethod
    def from_json(cls, raw: bytes) -> "MatchRecord":
        try:
            data = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise InvalidRecord(f"not JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise InvalidRecord("payload is not an object")
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise InvalidRecord(f"unsupported schema_version {version!r}")
        known = set(cls.__dataclass_fields__)
        try:
            record = cls(**{k: v for k, v in data.items() if k in known})
        except TypeError as exc:
            raise InvalidRecord(str(exc)) from exc
        return record.validate()
