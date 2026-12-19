import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, Mapping, Optional

import requests

from ..config import HTTP_TIMEOUT, HTTP_USER_AGENT
from ..schema import MatchRecord

log = logging.getLogger(__name__)


class SourceError(RuntimeError):
    pass


class Source(ABC):
    """A provider of football matches. Subclasses only fetch and normalize;
    publishing to Kafka is the producer's job."""

    name: str = ""
    # Internal league slug -> the provider's own league identifier.
    league_ids: Mapping[str, Any] = {}

    def __init__(self, session: Optional[requests.Session] = None) -> None:
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", HTTP_USER_AGENT)

    def supports(self, league: str) -> bool:
        return league in self.league_ids

    @abstractmethod
    def fetch(self, league: str, season: str) -> Iterator[MatchRecord]:
        """Yield every match the provider has for a league and season."""

    def _get(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        retries: int = 4,
    ) -> requests.Response:
        """GET with backoff on 429 and 5xx. Honors Retry-After style headers."""
        delay = 2.0
        for attempt in range(retries + 1):
            try:
                resp = self.session.get(url, params=params, headers=headers, timeout=HTTP_TIMEOUT)
            except requests.RequestException as exc:
                if attempt == retries:
                    raise SourceError(f"{self.name}: {url}: {exc}") from exc
                log.warning("%s: request failed (%s), retrying in %.0fs", self.name, exc, delay)
                time.sleep(delay)
                delay *= 2
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == retries:
                    break
                wait = _retry_after(resp) or delay
                log.warning("%s: HTTP %s, retrying in %.0fs", self.name, resp.status_code, wait)
                time.sleep(wait)
                delay *= 2
                continue
            if resp.status_code >= 400:
                raise SourceError(f"{self.name}: HTTP {resp.status_code} for {resp.url}: {resp.text[:200]}")
            return resp
        raise SourceError(f"{self.name}: HTTP {resp.status_code} for {resp.url} after {retries} retries")


def _retry_after(resp: requests.Response) -> Optional[float]:
    for header in ("Retry-After", "X-RequestCounter-Reset"):
        value = resp.headers.get(header)
        if value:
            try:
                return max(1.0, float(value))
            except ValueError:
                pass
    return None


def to_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None
