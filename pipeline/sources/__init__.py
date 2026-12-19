from typing import Any, Dict, Type

from .base import Source, SourceError
from .football_data_co_uk import FootballDataCoUkSource
from .football_data_org import FootballDataOrgSource
from .fotmob import FotMobSource

SOURCES: Dict[str, Type[Source]] = {
    cls.name: cls for cls in (FootballDataOrgSource, FootballDataCoUkSource, FotMobSource)
}


def get_source(name: str, **kwargs: Any) -> Source:
    try:
        cls = SOURCES[name]
    except KeyError:
        raise ValueError(f"unknown source {name!r}; choose from {sorted(SOURCES)}") from None
    return cls(**kwargs)


__all__ = ["SOURCES", "Source", "SourceError", "get_source"]
