"""Season boundaries.

A season normally runs from 1 July to 30 June. 2019-20 is the exception:
play stopped for COVID in March 2020 and the Premier League, La Liga and
Serie A finished their seasons in July and early August 2020, while 2020-21
began in late August (Ligue 1) or September. Those two seasons are split on
10 August 2020 instead.
"""
import re
from datetime import date, timedelta
from typing import Tuple, Union

SEASON_START_OVERRIDES = {2020: date(2020, 8, 10)}

_SEASON = re.compile(r"^(\d{4})(?:\s*[-/]\s*(\d{2}|\d{4}))?$")


def season_start(year: int) -> date:
    return SEASON_START_OVERRIDES.get(year, date(year, 7, 1))


def season_of(day: Union[date, str]) -> str:
    """The season a date belongs to, e.g. 2020-07-26 -> '2019-2020'."""
    if isinstance(day, str):
        day = date.fromisoformat(day[:10])
    start = day.year if day >= season_start(day.year) else day.year - 1
    return f"{start}-{start + 1}"


def parse_season_start(season: str) -> int:
    """'2023-2024' / '2023/24' / '2023' -> 2023. Raises ValueError otherwise."""
    m = _SEASON.match(season.strip())
    if not m:
        raise ValueError(f"bad season {season!r}")
    return int(m.group(1))


def season_bounds(season: str) -> Tuple[str, str]:
    """First and last date of a season, as ISO strings."""
    start = parse_season_start(season)
    end = season_start(start + 1) - timedelta(days=1)
    return season_start(start).isoformat(), end.isoformat()
